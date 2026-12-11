"""ESN for Silverbox free-run (correction_v2).

FIX over correction_v1:
  The readout is trained on RAW y (mV) — see fit(): Ridge.fit(H_post, y_post)
  where y_post is the original y_train values, NOT scaled.
  
  correction_v1's free_run() incorrectly applied scaler_y.inverse_transform()
  to the readout output, treating raw-mV predictions as if they were in
  scaled-y space. This double-inverse inflated predictions by ~50× for
  Silverbox (where y std ≈ 54 mV).

  correction_v2: free_run() outputs readout.predict(H) directly.
  No scaler_y.inverse_transform. The readout coefficients are UNCHANGED.
  No retraining. No hyperparameter changes.
"""
from __future__ import annotations
import os
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class ESNFreeRun:
    """ESN with trained readout for free-run (open-loop) prediction.
    
    TRAINING:
      u_scaled = scaler_u(u_train)       # StandardScaler, fit on train
      H = advance(u_scaled, h0=0)        # reservoir states
      readout = Ridge.fit(H[warmup:], y_train[warmup:])  # RAW y (mV)
    
    INFERENCE (correction_v2):
      u_scaled = scaler_u(u_stream)
      H = advance(u_scaled, h0)
      y_pred = readout.predict(H)         # RAW mV. NO inverse_transform.
    """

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

    # ---- state dynamics (identical in train, warmup, and free-run) ----
    def _step(self, h: np.ndarray, u_t: float) -> np.ndarray:
        z = self.W @ h + self.Win @ np.array([u_t]) + self.b
        return (1 - self.leak) * h + self.leak * np.tanh(z)

    def _advance(self, u_stream: np.ndarray, h0: np.ndarray) -> np.ndarray:
        T = len(u_stream)
        H = np.empty((T, self.n), dtype=np.float64)
        h = h0.copy()
        for t in range(T):
            h = self._step(h, u_stream[t])
            H[t] = h
        return H

    # ---- training (UNCHANGED from correction_v1) ----
    def fit(self, u_train: np.ndarray, y_train: np.ndarray,
            warmup: int = 200, ridge_alpha: float = 1.0):
        """Fit readout on training data.
        
        1. Fit scaler_u on train (for input scaling).
        2. Fit scaler_y on train (SAVED for reference; NOT used in inference).
        3. Scale u.
        4. Run reservoir from h=0 over train, discard `warmup` samples.
        5. Ridge-regress RAW y on post-warmup states.
        
        The readout learns: y_raw = w @ h + c
        """
        u_train = np.asarray(u_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        if len(u_train) <= warmup:
            raise ValueError(f"train length {len(u_train)} <= warmup {warmup}")

        self.scaler_u = StandardScaler().fit(u_train.reshape(-1, 1))
        self.scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
        u_scaled = self.scaler_u.transform(u_train.reshape(-1, 1)).ravel()

        H = self._advance(u_scaled, np.zeros(self.n))
        H_post = H[warmup:]
        y_post = y_train[warmup:]  # RAW y, NOT scaled

        self.readout = Ridge(alpha=ridge_alpha).fit(H_post, y_post)
        return self

    def fit_unscaled(self, u_train, y_train, warmup=200, ridge_alpha=1.0):
        self.scaler_u = StandardScaler()
        self.scaler_u.mean_ = np.array([0.0])
        self.scaler_u.scale_ = np.array([1.0])
        self.scaler_u.var_ = np.array([1.0])
        self.scaler_u.n_features_in_ = 1
        self.scaler_u.n_samples_seen_ = 1
        self.scaler_y = StandardScaler()
        self.scaler_y.mean_ = np.array([0.0])
        self.scaler_y.scale_ = np.array([1.0])
        self.scaler_y.var_ = np.array([1.0])
        self.scaler_y.n_features_in_ = 1
        self.scaler_y.n_samples_seen_ = 1
        u_s = np.asarray(u_train, dtype=np.float64)
        y_s = np.asarray(y_train, dtype=np.float64)
        H = self._advance(u_s, np.zeros(self.n))
        H_post = H[warmup:]
        y_post = y_s[warmup:]
        self.readout = Ridge(alpha=ridge_alpha).fit(H_post, y_post)
        return self

    # ---- inference (correction_v2: NO inverse_transform) ----
    def warmup(self, u_stream: np.ndarray, h0: np.ndarray | None = None) -> np.ndarray:
        if h0 is None:
            h0 = np.zeros(self.n)
        u_s = self.scaler_u.transform(
            np.asarray(u_stream, dtype=np.float64).reshape(-1, 1)).ravel()
        H = self._advance(u_s, h0)
        return H[-1]

    def free_run(self, u_stream: np.ndarray, h0: np.ndarray,
                 n_init_trim: int = 50) -> dict:
        """Free-run prediction.
        
        correction_v2: y_pred = readout.predict(H) directly.
        The readout was trained on raw y (mV), so its output IS in mV.
        NO scaler_y.inverse_transform.
        """
        u_raw = np.asarray(u_stream, dtype=np.float64)
        u_s = self.scaler_u.transform(u_raw.reshape(-1, 1)).ravel()
        T = len(u_s)
        H = self._advance(u_s, h0)
        # DIRECT readout prediction — raw mV, no inverse transform
        y_pred = self.readout.predict(H)

        return {
            'sample_id': np.arange(T, dtype=np.int64),
            'u': u_raw,
            'y_pred': y_pred,
            'y_true': np.full(T, np.nan),
            'init_flag': np.where(np.arange(T) < n_init_trim, 1, 0).astype(np.int8),
            'h0': h0.copy(),
            'h_final': H[-1].copy(),
        }

    def free_run_with_truth(self, u_stream, y_stream, h0, n_init_trim=50):
        r = self.free_run(u_stream, h0, n_init_trim)
        r['y_true'] = np.asarray(y_stream, dtype=np.float64).copy()
        return r

    # ---- save / load (UNCHANGED format) ----
    def save(self, path: str):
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
        su = StandardScaler()
        su.mean_ = z['scaler_u_mean']; su.scale_ = z['scaler_u_scale']
        su.var_ = su.scale_ ** 2; su.n_features_in_ = 1; su.n_samples_seen_ = 1
        m.scaler_u = su
        sy = StandardScaler()
        sy.mean_ = z['scaler_y_mean']; sy.scale_ = z['scaler_y_scale']
        sy.var_ = sy.scale_ ** 2; sy.n_features_in_ = 1; sy.n_samples_seen_ = 1
        m.scaler_y = sy
        return m


def build_esn(W_graph, seed, input_dim=1, leak=0.5, input_scale=0.5,
              bias_scale=0.01) -> ESNFreeRun:
    n = W_graph.shape[0]
    rng = np.random.default_rng(seed)
    Win = rng.normal(0, input_scale / np.sqrt(max(1, input_dim)), (n, input_dim))
    b = rng.normal(0, bias_scale, n)
    return ESNFreeRun(W_graph, Win, b, leak=leak)


def compute_metrics(y_true, y_pred, n_init_trim=50):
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
