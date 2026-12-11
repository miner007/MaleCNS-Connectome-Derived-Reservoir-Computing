"""Feature engineering for ARX and NARX — UNIFIED train/inference code path.

TIME-INDEX AUDIT (proves no y[t] in input when predicting y[t]):
  For predicting y[t], the feature vector uses ONLY:
    - y[t-1]  (one step in the PAST)
    - u[t]    (current input — allowed, this is the exogenous input)
    - u[t-1]  (one step in the PAST)
    - tanh(y[t-1]^2)  (function of y[t-1] only)
    - u[t] * u[t-1]   (product of inputs only)
  
  y[t] NEVER appears in the feature vector. The target is y[t].
  At t=0: y[-1] and u[-1] are zero-padded (documented convention).

The SAME function is called during training (with y_hist = y_train) and
during free-run inference (with y_hist = [y_init, yhat[t-1], ...]).
"""
import numpy as np


def arx_features(u: np.ndarray, y_hist: np.ndarray) -> np.ndarray:
    """ARX feature matrix. Shape: (T, 4).
    
    Column 0: y[t-1]  (past output)
    Column 1: u[t]    (current input)
    Column 2: u[t-1]  (past input)
    Column 3: 1.0     (bias)
    
    For predicting y[t], row t uses y_hist[t-1], u[t], u[t-1].
    y[t] is NOT in the features.
    """
    T = len(u)
    X = np.zeros((T, 4), dtype=np.float64)
    X[:, 3] = 1.0
    if T > 0:
        X[0, 0] = 0.0   # y[-1] = 0 (zero-pad)
        X[0, 1] = u[0]  # u[0]
        X[0, 2] = 0.0   # u[-1] = 0 (zero-pad)
    if T > 1:
        X[1:, 0] = y_hist[:-1]  # y[t-1] for t=1..T-1
        X[1:, 1] = u[1:]        # u[t]   for t=1..T-1
        X[1:, 2] = u[:-1]       # u[t-1] for t=1..T-1
    return X


def narx_features(u: np.ndarray, y_hist: np.ndarray) -> np.ndarray:
    """NARX feature matrix. Shape: (T, 5).
    
    Column 0: y[t-1]              (past output)
    Column 1: u[t]                (current input)
    Column 2: u[t-1]              (past input)
    Column 3: tanh(y[t-1]^2)     (nonlinear transform of past output)
    Column 4: u[t] * u[t-1]      (input interaction)
    
    For predicting y[t], row t uses y_hist[t-1], u[t], u[t-1].
    tanh(y²) is CONSISTENT in training and inference.
    y[t] is NOT in the features.
    """
    T = len(u)
    X = np.zeros((T, 5), dtype=np.float64)
    if T > 0:
        X[0, 0] = 0.0   # y[-1]
        X[0, 1] = u[0]  # u[0]
        X[0, 2] = 0.0   # u[-1]
        X[0, 3] = 0.0   # tanh(0²) = 0
        X[0, 4] = 0.0   # u[0]*0 = 0
    if T > 1:
        yp = y_hist[:-1]
        X[1:, 0] = yp
        X[1:, 1] = u[1:]
        X[1:, 2] = u[:-1]
        X[1:, 3] = np.tanh(yp * yp)
        X[1:, 4] = u[1:] * u[:-1]
    return X
