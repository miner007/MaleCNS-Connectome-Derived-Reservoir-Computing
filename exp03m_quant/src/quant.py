"""Exp03m quantizer: fixed-range train-only per-channel quantize/dequantize.

q_j(x) = round( (clip(x, a_j, b_j) - a_j) / (b_j - a_j) * (2^b - 1) )
x_hat_j = a_j + q_j(x) * (b_j - a_j) / (2^b - 1)

- Ranges [a_j, b_j] come from TRAIN data only (calibration).
- Constant channels (a_j == b_j): q is undefined; we hold the constant (x_hat = a_j)
  and mark the channel `constant` (no quantization noise possible).
- Clipping/saturation is reported per channel and per bit condition.
- Bit-packed payload bytes are computed from the actual q values (ceil(n*b/8) per
  channel over the full evaluation window) with explicit accounting of what is /
  is not included. This is a THEORETICAL payload number: no physical link was
  exercised. It is NOT an int8/int4 model deployment claim (model math stays FP64).
"""
import numpy as np

UNITS = {'U': 'V', 'Y': 'V'}


def calibrate(X_train, channels):
    """Train-only per-channel range calibration.

    X_train: (n_train, n_ch) float64 array of RAW channel values (before feature
    construction), row i = raw samples at time t_i.
    channels: list of channel keys, e.g. ['U', 'Y'].
    Returns dict with a, b (per-channel range), const mask, channels.
    """
    a = np.full(len(channels), np.nan)
    b = np.full(len(channels), np.nan)
    const = np.zeros(len(channels), bool)
    for j, c in enumerate(channels):
        col = X_train[:, j]
        lo, hi = float(col.min()), float(col.max())
        if hi - lo < 1e-12 * max(1.0, abs(lo), abs(hi)):
            const[j] = True
            a[j] = b[j] = lo
        else:
            a[j] = lo
            b[j] = hi
    return {'a': a, 'b': b, 'const': const, 'channels': list(channels)}


def quantize(X, calib, bits):
    """Quantize X (n, n_ch) using calib ranges and `bits` bits.

    Returns (X_hat, q, clip_frac_per_channel):
      X_hat: (n, n_ch) float64 reconstructed values
      q: (n, n_ch) int32 integer codes (constant channels: 0)
      clip_frac: (n_ch,) fraction of samples clipped at a_j or b_j
    """
    a, b, const = calib['a'], calib['b'], calib['const']
    n_ch = len(a)
    X_hat = np.empty_like(X)
    q = np.zeros(X.shape, dtype=np.int32)
    levels = (1 << bits) - 1
    clip = np.zeros(n_ch)
    for j in range(n_ch):
        if const[j]:
            X_hat[:, j] = a[j]
            continue
        x = X[:, j]
        xc = np.clip(x, a[j], b[j])
        clip[j] = float(np.mean((x < a[j]) | (x > b[j])))
        qq = np.round((xc - a[j]) / (b[j] - a[j]) * levels).astype(np.int32)
        qq = np.clip(qq, 0, levels)
        q[:, j] = qq
        X_hat[:, j] = a[j] + qq * (b[j] - a[j]) / levels
    return X_hat, q, clip


def unquantize(X):
    """The unquantized reference condition: identity (no clipping)."""
    return X.copy(), np.zeros(X.shape, dtype=np.int32), np.zeros(X.shape[1])


def bit_pack_bytes(q, bits):
    """True minimal packed byte count per channel for the WHOLE array.

    ceil(n * bits / 8) per channel — the packed codes only.
    Timestamps, masks, packet headers NOT included (this dataset has uniform
    sampling, no gaps, no packet framing; the numbers are a theoretical payload
    lower bound, not a measured communication cost).
    Returns (total_bytes, per_channel_bytes).
    """
    n, n_ch = q.shape
    total = 0
    per_ch = np.zeros(n_ch, dtype=np.int64)
    for j in range(n_ch):
        b = int(np.ceil(n * bits / 8.0))
        per_ch[j] = b
        total += b
    return int(total), per_ch
