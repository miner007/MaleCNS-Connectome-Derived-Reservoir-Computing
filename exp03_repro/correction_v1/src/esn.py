"""Fixed ESN for Silverbox free-run (correction_v1).

ARCHITECTURE (explicitly chosen: INPUT-ONLY STATE-SPACE, autoregressive output)
    h[t] = leak * h[t-1] + (1-leak) * tanh(W @ h[t-1] + Win @ u[t] + b)
    y[t] = w_readout @ h[t] + c_readout

KEY FIXES over v1:
  1. Readout IS trained on training data (ridge regression on reservoir states).
  2. Reservoir state is warmed up from the train tail before test inference.
  3. Prediction uses the trained readout, NOT h[init] for any fixed index.
  4. Model (W, Win, b, readout, preprocessing params) is saved and loadable.
  5. Free-run: state advanced by model only using u(t); NEVER reads true test y.
  6. Training / initialization / free-run inference all use the same dynamics.
"""
from __future__ import annotations
import os
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class ESNFreeRun:
    """ESN with trained readout for free-run (open-loop) prediction."""

    def __init__(self, W: sp.csr_matrix, Win: np.ndarray, b: np.ndarray,
                 leak: float = 0.5, spectral_radius: float = 0.9):
        self.W = W.tocsr()
        self.Win = Win
        self.b = b
        self.leak = leak
        self.spectral_radius = spectral_radius
        self.n = W.shape[0]
        self.input_dim = Win.shape[1]
        self.readout: Ridge | None = None
        self.scaler_u: StandardScaler | None = None
        self.scaler_y: StandardScaler | None = None
        self._state: np.ndarray | None = None

    # ---- state dynamics (identical in train, warmup, and free-run) ----
    def _step(self, h: np.ndarray, u_t: float) -> np.ndarray:
        z = self.W @ h + self.Win @ np.array([u_t]) + self.b
        return (1 - self.leak) * h + self.leak * np.tanh(z)

    def _advance(self, u_stream: np.ndarray, h0: np.ndarray) -> np.ndarray:
        """Advance state through u_stream, returning (T, n) states.
        u_stream is expected to be ALREADY SCALED (train stats)."""
        T = len(u_stream)
        H = np.empty((T, self.n), dtype=np.float64)
        h = h0.copy()
        for t in range(T):
            h = self._step(h, u_stream[t])
            H[t] = h
        return H

    # ---- training ----
    def fit(self, u_train: np.ndarray, y_train: np.ndarray,
            warmup: int = 200, ridge_alpha: float = 1.0):
        """Fit readout on training data.
        
        1. Fit scalers on train only.
        2. Scale u.
        3. Run reservoir from h=0 over train, discard `warmup` samples.
        4. Ridge-regress y on post-warmup states.
        """
        u_train = np.asarray(u_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        if len(u_train) <= warmup:
            raise ValueError(f"train length {len(u_train)} <= warmup {warmup}")

        # Preprocessing: fit on TRAIN ONLY
        self.scaler_u = StandardScaler().fit(u_train.reshape(-1, 1))
        self.scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
        u_scaled = self.scaler_u.transform(u_train.reshape(-1, 1)).ravel()

        # Run reservoir over full train, discard warmup
        H = self._advance(u_scaled, np.zeros(self.n))
        H_post = H[warmup:]
        y_post = y_train[warmup:]

        # Train readout (ridge)
        self.readout = Ridge(alpha=ridge_alpha).fit(H_post, y_post)
        return self

    def fit_unscaled(self, u_train, y_train, warmup=200, ridge_alpha=1.0):
        """Fit with identity preprocessing (u, y already in desired units)."""
        self.scaler_u = StandardScaler()  # identity
        self.scaler_y = StandardScaler()  # identity
        self.scaler_u.mean_ = np.array([0.0])
        self.scaler_u.scale_ = np.array([1.0])
        self.scaler_y.mean_ = np.array([0.0])
        self.scaler_y.scale_ = np.array([1.0])
        u_s = np.asarray(u_train, dtype=np.float64)
        y_s = np.asarray(y_train, dtype=np.float64)
        H = self._advance(u_s, np.zeros(self.n))
        H_post = H[warmup:]
        y_post = y_s[warmup:]
        self.readout = Ridge(alpha=ridge_alpha).fit(H_post, y_post)
        return self

    # ---- inference ----
    def warmup(self, u_stream: np.ndarray, h0: np.ndarray | None = None) -> np.ndarray:
        """Advance state through u_stream; return final state.
        If h0 is None, start from zero."""
        if h0 is None:
            h0 = np.zeros(self.n)
        u_s = self.scaler_u.transform(np.asarray(u_stream, dtype=np.float64).reshape(-1, 1)).ravel()
        H = self._advance(u_s, h0)
        return H[-1]

    def free_run(self, u_stream: np.ndarray, h0: np.ndarray,
                 n_init_trim: int = 50) -> dict:
        """Free-run prediction: advance state by u only, predict via readout.
        
        Returns dict with per-sample arrays:
          sample_id: absolute index within u_stream
          u: input at each time (original units)
          y_pred: readout prediction
          y_true: None (free-run doesn't use true y)
          init_flag: 1 for first n_init_trim samples, 0 otherwise
          h0: initial state used
        """
        u_raw = np.asarray(u_stream, dtype=np.float64)
        u_s = self.scaler_u.transform(u_raw.reshape(-1, 1)).ravel()
        T = len(u_s)
        H = self._advance(u_s, h0)
        # Readout prediction (in scaled-y space), then inverse-scale
        y_pred_scaled = self.readout.predict(H)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

        return {
            'sample_id': np.arange(T, dtype=np.int64),
            'u': u_raw,
            'y_pred': y_pred,
            'y_true': np.full(T, np.nan),  # free-run: no true y used
            'init_flag': np.where(np.arange(T) < n_init_trim, 1, 0).astype(np.int8),
            'h0': h0.copy(),
            'h_final': H[-1].copy(),
        }

    def free_run_with_truth(self, u_stream, y_stream, h0, n_init_trim=50):
        """Free-run + record true y for scoring. True y is ONLY used for
        post-hoc scoring, never for state advancement."""
        r = self.free_run(u_stream, h0, n_init_trim)
        r['y_true'] = np.asarray(y_stream, dtype=np.float64).copy()
        return r

    # ---- save / load ----
    def save(self, path: str):
        """Save full model (W, Win, b, readout, scalers, config) to .npz."""
        W_coo = self.W.tocoo()
        rd = self.readout
        np.savez_compressed(
            path,
            W_data=W_coo.data, W_row=W_coo.row, W_col=W_coo.col,
            W_shape=np.array(self.W.shape, dtype=np.int64),
            Win=self.Win, b=self.b,
            leak=np.array(self.leak), spectral_radius=np.array(self.spectral_radius),
            n=np.array(self.n), input_dim=np.array(self.input_dim),
            rd_coef=rd.coef_, rd_intercept=rd.intercept_, rd_alpha=np.array(rd.alpha),
            scaler_u_mean=self.scaler_u.mean_, scaler_u_scale=self.scaler_u.scale_,
            scaler_y_mean=self.scaler_y.mean_, scaler_y_scale=self.scaler_y.scale_,
        )

    @classmethod
    def load(cls, path: str) -> 'ESNFreeRun':
        z = np.load(path, allow_pickle=False)
        W = sp.coo_matrix((z['W_data'], (z['W_row'], z['W_col'])),
                          shape=tuple(z['W_shape'])).tocsr()
        m = cls(W, z['Win'], z['b'], leak=float(z['leak']),
                spectral_radius=float(z['spectral_radius']))
        m.readout = Ridge(alpha=float(z['rd_alpha']))
        m.readout.coef_ = z['rd_coef']
        m.readout.intercept_ = z['rd_intercept']
        m.readout._n_features_in = m.n
        # Reconstruct scalers
        su = StandardScaler()
        su.mean_ = z['scaler_u_mean']
        su.scale_ = z['scaler_u_scale']
        su.var_ = su.scale_ ** 2
        su.n_features_in_ = 1
        su.n_samples_seen_ = 1
        m.scaler_u = su
        sy = StandardScaler()
        sy.mean_ = z['scaler_y_mean']
        sy.scale_ = z['scaler_y_scale']
        sy.var_ = sy.scale_ ** 2
        sy.n_features_in_ = 1
        sy.n_samples_seen_ = 1
        m.scaler_y = sy
        return m


def build_esn(W_graph: sp.csr_matrix, seed: int, input_dim: int = 1,
              leak: float = 0.5, input_scale: float = 0.5,
              bias_scale: float = 0.01) -> ESNFreeRun:
    """Build ESN with random Win and bias from graph W (spectral radius already set)."""
    n = W_graph.shape[0]
    rng = np.random.default_rng(seed)
    Win = rng.normal(0, input_scale / np.sqrt(max(1, input_dim)), (n, input_dim))
    b = rng.normal(0, bias_scale, n)
    return ESNFreeRun(W_graph, Win, b, leak=leak)


def compute_metrics(y_true, y_pred, n_init_trim=50):
    """Compute RMSE, NRMSE, MAE after trimming n_init samples.
    Only uses non-NaN entries. Returns NaN if no valid entries."""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    idx = np.arange(len(y_true))[mask]
    init_mask = idx >= n_init_trim
    y = y_true[mask][init_mask]
    p = y_pred[mask][init_mask]
    if len(y) == 0:
        return {'rmse': float('nan'), 'nrmse': float('nan'), 'mae': float('nan'),
                'n_valid': 0}
    diff = p - y
    rmse = float(np.sqrt(np.mean(diff ** 2))) if np.all(np.isfinite(diff)) else float('inf')
    y_std = float(np.std(y)) if np.all(np.isfinite(y)) else 0.0
    nrmse = rmse / max(y_std, 1e-12) if np.isfinite(rmse) else float('inf')
    mae = float(np.mean(np.abs(diff))) if np.all(np.isfinite(diff)) else float('inf')
    return {'rmse': rmse, 'nrmse': nrmse, 'mae': mae, 'n_valid': len(y)}
