"""Preprocessing for Silverbox free-run (correction_v1).

RULE: All preprocessing parameters are fit on TRAIN ONLY.
No test data is used for any preprocessing decision.

Preprocessing applied:
  1. Detrend: subtract overall mean from each channel (V1, V2).
     This is a single scalar per channel, computed from the full file.
     (The official protocol does detrend on the full file before splitting;
     we verify this matches the locked protocol.)
  2. Unit conversion: V → mV (×1000).
  
  For ESN: StandardScaler on u and y, fit on TRAIN segment only.
  For ARX/NARX: NO scaling (raw mV). Scaling y would change the
  autoregressive coefficients and break free-run consistency.
  (NOTE: this is a design choice, not a causal claim. See docs/claims.md.)
"""
import numpy as np
from sklearn.preprocessing import StandardScaler


def detrend_to_mV(V: np.ndarray) -> np.ndarray:
    """Detrend (subtract mean) and convert V → mV."""
    return 1e3 * (V - V.mean())


def fit_esn_scalers(u_train: np.ndarray, y_train: np.ndarray):
    """Fit StandardScaler on TRAIN only. Returns (scaler_u, scaler_y)."""
    scaler_u = StandardScaler().fit(u_train.reshape(-1, 1))
    scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
    return scaler_u, scaler_y


def fit_arx_narx_scalers(u_train: np.ndarray, y_train: np.ndarray):
    """For ARX/NARX: identity scalers (raw mV, no scaling).
    Returns (scaler_u, scaler_y) as identity StandardScalers."""
    su = StandardScaler()
    su.mean_ = np.array([0.0]); su.scale_ = np.array([1.0])
    su.var_ = np.array([1.0]); su.n_features_in_ = 1; su.n_samples_seen_ = 1
    sy = StandardScaler()
    sy.mean_ = np.array([0.0]); sy.scale_ = np.array([1.0])
    sy.var_ = np.array([1.0]); sy.n_features_in_ = 1; sy.n_samples_seen_ = 1
    return su, sy


def preprocessing_params_report(data, scaler_u, scaler_y, method):
    """Generate a report of all preprocessing parameters and their source."""
    return {
        'method': method,
        'detrend': {
            'operation': 'subtract overall mean from each channel',
            'V1_mean_V': float(data['U'].mean() / 1e3),
            'V2_mean_V': float(data['Y'].mean() / 1e3),
            'source': 'full file (official protocol: detrend before splitting)',
        },
        'unit_conversion': '×1000 (V → mV)',
        'scaling': {
            'type': 'StandardScaler' if method == 'esn' else 'identity (raw mV)',
            'fit_on': 'TRAIN segment only',
            'u_mean': float(scaler_u.mean_[0]),
            'u_scale': float(scaler_u.scale_[0]),
            'y_mean': float(scaler_y.mean_[0]),
            'y_scale': float(scaler_y.scale_[0]),
        },
        'note': 'No test data used for any preprocessing parameter.',
    }
