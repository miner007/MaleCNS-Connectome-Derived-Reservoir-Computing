"""Scorer for Silverbox free-run metrics.

Metrics are computed ONLY from the per-sample arrays (sample_id, u, y_true,
y_pred, init_flag). No other data source is used.

Official metric definitions (from lsdsvf-silverbox sb_error_metrics):
  - RMSE  = sqrt(mean((y_pred - y_true)²)) after trimming n_init samples
  - NRMSE = RMSE / std(y_true) after trimming
  - MAE   = mean(|y_pred - y_true|) after trimming

n_init = 50 (first 50 samples of each test segment are trimmed from metrics).
"""
import numpy as np


def compute_metrics(y_true, y_pred, n_init_trim=50):
    """Compute RMSE, NRMSE, MAE after trimming n_init samples.
    
    Only uses non-NaN entries. Returns NaN if no valid entries.
    All metrics are computed from the per-sample arrays only.
    """
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    idx = np.arange(len(y_true))[mask]
    init_mask = idx >= n_init_trim
    y = y_true[mask][init_mask]
    p = y_pred[mask][init_mask]
    if len(y) == 0:
        return {'rmse': float('nan'), 'nrmse': float('nan'), 'mae': float('nan'),
                'n_valid': 0, 'n_trimmed': int(n_init_trim)}
    diff = p - y
    rmse = float(np.sqrt(np.mean(diff ** 2))) if np.all(np.isfinite(diff)) else float('inf')
    y_std = float(np.std(y)) if np.all(np.isfinite(y)) else 0.0
    nrmse = rmse / max(y_std, 1e-12) if np.isfinite(rmse) else float('inf')
    mae = float(np.mean(np.abs(diff))) if np.all(np.isfinite(diff)) else float('inf')
    return {'rmse': rmse, 'nrmse': nrmse, 'mae': mae,
            'n_valid': len(y), 'n_trimmed': int(n_init_trim)}


def zero_predictor_baseline(y_true, n_init_trim=50):
    """Zero-predictor baseline: predict 0 for all samples.
    Used as a diagnostic reference (NOT a tuning target)."""
    y_pred = np.zeros_like(y_true)
    return compute_metrics(y_true, y_pred, n_init_trim)
