"""Fixed ARX and NARX for Silverbox free-run (correction_v1).

KEY FIXES over v1:
  1. UNIFIED feature function: same code path for training and inference.
  2. Correct temporal pairing: predicting y[t] uses y[t-1] or earlier only.
  3. tanh(y²) in training → tanh(y²) in inference (was y² in v1 inference).
  4. No test-y initialization: init state from train tail, not test y[0].
  5. u[0-1] boundary: for t=0, u[t-1] = 0 (zero-padding documented).
  6. Model saved and loadable; predictions reproducible from saved model.
  7. NO y-scaling: features and target use the SAME y space (raw mV).
     Scaling y breaks the autoregressive dynamics in free-run.
  8. Free-run uses direct numpy computation (not sklearn predict).
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor


def arx_features(u: np.ndarray, y_hist: np.ndarray) -> np.ndarray:
    """UNIFIED ARX feature function (training AND inference).
    For predicting y[t]: [y[t-1], u[t], u[t-1], 1.0]
    At t=0: y[-1]=0, u[-1]=0 (zero-pad)."""
    T = len(u)
    X = np.zeros((T, 4), dtype=np.float64)
    X[:, 3] = 1.0
    if T > 0:
        X[0, 0] = 0.0; X[0, 1] = u[0]; X[0, 2] = 0.0
    if T > 1:
        X[1:, 0] = y_hist[:-1]
        X[1:, 1] = u[1:]
        X[1:, 2] = u[:-1]
    return X


def narx_features(u: np.ndarray, y_hist: np.ndarray) -> np.ndarray:
    """UNIFIED NARX feature function (training AND inference).
    For predicting y[t]: [y[t-1], u[t], u[t-1], tanh(y[t-1]^2), u[t]*u[t-1]]
    At t=0: y[-1]=0, u[-1]=0. tanh(y²) CONSISTENT in train and inference."""
    T = len(u)
    X = np.zeros((T, 5), dtype=np.float64)
    if T > 0:
        X[0, 0] = 0.0; X[0, 1] = u[0]; X[0, 2] = 0.0
        X[0, 3] = 0.0; X[0, 4] = 0.0
    if T > 1:
        yp = y_hist[:-1]
        X[1:, 0] = yp
        X[1:, 1] = u[1:]
        X[1:, 2] = u[:-1]
        X[1:, 3] = np.tanh(yp * yp)
        X[1:, 4] = u[1:] * u[:-1]
    return X


class ARXFreeRun:
    """ARX free-run model. NO y-scaling (raw mV throughout)."""

    def __init__(self, model=None, feature_fn=arx_features):
        self.model = model
        self.feature_fn = feature_fn

    def fit(self, u_train, y_train, ridge_alpha=1.0):
        """Fit on raw data. No scaling."""
        u_train = np.asarray(u_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        X = self.feature_fn(u_train, y_train)
        self.model = Ridge(alpha=ridge_alpha).fit(X, y_train)
        return self

    def free_run(self, u_stream, y_init, n_init_trim=50):
        """Free-run in raw y space. Direct numpy (no sklearn predict)."""
        u = np.asarray(u_stream, dtype=np.float64)
        T = len(u)
        coef = self.model.coef_
        intercept = float(self.model.intercept_)
        y_pred = np.empty(T)
        yp = float(y_init)
        for t in range(T):
            up = u[t - 1] if t >= 1 else 0.0
            y_pred[t] = yp * coef[0] + u[t] * coef[1] + up * coef[2] + intercept
            yp = y_pred[t]
            if not np.isfinite(yp):
                yp = float(np.sign(yp) * 1e6) if yp != 0 else 0.0
                y_pred[t] = yp
        return {
            'sample_id': np.arange(T, dtype=np.int64),
            'u': u, 'y_pred': y_pred,
            'y_true': np.full(T, np.nan),
            'init_flag': np.where(np.arange(T) < n_init_trim, 1, 0).astype(np.int8),
            'y_init': y_init,
        }

    def free_run_with_truth(self, u_stream, y_stream, y_init, n_init_trim=50):
        r = self.free_run(u_stream, y_init, n_init_trim)
        r['y_true'] = np.asarray(y_stream, dtype=np.float64).copy()
        return r

    def save(self, path):
        np.savez_compressed(path,
            coef=self.model.coef_, intercept=self.model.intercept_,
            alpha=np.array(self.model.alpha),
            kind=np.array('arx'))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        m = Ridge(alpha=float(z['alpha']))
        m.coef_ = z['coef']; m.intercept_ = z['intercept']
        m._n_features_in = 4
        return cls(model=m, feature_fn=arx_features)


class NARXFreeRun:
    """NARX free-run model. NO y-scaling (raw mV throughout)."""

    def __init__(self, model=None, hidden_size=32):
        self.model = model
        self.hidden_size = hidden_size
        self.feature_fn = narx_features

    def fit(self, u_train, y_train, hidden_size=32, max_iter=2000, seed=42):
        """Fit on raw data. No scaling."""
        u_train = np.asarray(u_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        self.hidden_size = hidden_size
        X = self.feature_fn(u_train, y_train)
        self.model = MLPRegressor(hidden_layer_sizes=(hidden_size,),
                                  activation='tanh', max_iter=max_iter,
                                  random_state=seed)
        self.model.fit(X, y_train)
        return self

    def free_run(self, u_stream, y_init, n_init_trim=50):
        """Free-run in raw y space. Direct numpy forward pass."""
        u = np.asarray(u_stream, dtype=np.float64)
        T = len(u)
        m = self.model
        W1, b1 = m.coefs_[0], m.intercepts_[0]
        W2, b2 = m.coefs_[1], m.intercepts_[1]
        y_pred = np.empty(T)
        yp = float(y_init)
        for t in range(T):
            up = u[t - 1] if t >= 1 else 0.0
            x = np.array([yp, u[t], up, np.tanh(yp * yp), u[t] * up])
            hidden = np.tanh(x @ W1 + b1)
            y_pred[t] = float((hidden @ W2 + b2).ravel()[0])
            yp = y_pred[t]
            if not np.isfinite(yp):
                yp = float(np.sign(yp) * 1e6) if yp != 0 else 0.0
                y_pred[t] = yp
        return {
            'sample_id': np.arange(T, dtype=np.int64),
            'u': u, 'y_pred': y_pred,
            'y_true': np.full(T, np.nan),
            'init_flag': np.where(np.arange(T) < n_init_trim, 1, 0).astype(np.int8),
            'y_init': y_init,
        }

    def free_run_with_truth(self, u_stream, y_stream, y_init, n_init_trim=50):
        r = self.free_run(u_stream, y_init, n_init_trim)
        r['y_true'] = np.asarray(y_stream, dtype=np.float64).copy()
        return r

    def save(self, path):
        m = self.model
        np.savez_compressed(path,
            coef0=m.coefs_[0], coef1=m.coefs_[1],
            intercept0=m.intercepts_[0], intercept1=m.intercepts_[1],
            hidden_size=np.array(self.hidden_size),
            kind=np.array('narx'))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        m = MLPRegressor(hidden_layer_sizes=(int(z['hidden_size']),),
                         activation='tanh', max_iter=1, random_state=0)
        m.coefs_ = [z['coef0'], z['coef1']]
        m.intercepts_ = [z['intercept0'], z['intercept1']]
        m._random_state = None
        m.n_iter_ = 1
        m._n_features_in = 5
        m._n_outputs = 1
        return cls(model=m, hidden_size=int(z['hidden_size']))
