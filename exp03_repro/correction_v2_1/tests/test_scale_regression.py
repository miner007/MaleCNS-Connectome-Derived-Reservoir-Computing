#!/usr/bin/env python3
"""Target scale regression test (correction_v2).

Uses a synthetic target with NON-ZERO mean and NON-UNIT standard deviation.
The old (correction_v1) free_run MUST FAIL this test.
The fixed (correction_v2) free_run MUST PASS.

The reference answer uses direct arithmetic (mean, std) — NOT
scaler_y.inverse_transform — so the test does not reuse the logic
under test.
"""
import os, sys, json
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from src.graph import GraphData, normalize_graph
from src.esn import ESNFreeRun, build_esn, compute_metrics

PASS = []
FAIL = []

def check(name, condition, detail=""):
    if condition:
        PASS.append(name)
        print(f"  PASS: {name} {detail}")
    else:
        FAIL.append(name)
        print(f"  FAIL: {name} {detail}")


# ============================================================
# Synthetic data: non-zero mean, non-unit std
# ============================================================
print("=" * 60)
print("Scale regression test: non-zero mean, non-unit std target")
print("=" * 60)

rng = np.random.default_rng(42)
T = 3000
u = rng.uniform(-1, 1, T)
# Learnable dynamics with non-zero mean, non-unit std:
# y[t] = 5.0 + 0.5*y[t-1] + 0.3*u[t]  →  steady-state mean ≈ 5, std depends on u
y = np.zeros(T)
y[0] = 5.0
for t in range(1, T):
    y[t] = 5.0 + 0.5 * (y[t-1] - 5.0) + 0.3 * u[t]
print(f"Target: mean={y.mean():.3f}, std={y.std():.3f} (non-zero, non-unit, learnable)")

# Small ESN
W = sp.random(64, 64, density=0.08, random_state=99)
G = GraphData(list(range(64)), sp.csr_matrix(W), {})
Wn = normalize_graph(G, target_radius=0.9, log_compress=False).W.tocsr()

tr_end = 2500
u_tr, y_tr = u[:tr_end], y[:tr_end]
u_te, y_te = u[tr_end:], y[tr_end:]

# Train ESN (readout on RAW y)
esn = build_esn(Wn, seed=7, input_dim=1, leak=0.5, input_scale=0.5, bias_scale=0.01)
esn.fit(u_tr, y_tr, warmup=200, ridge_alpha=1.0)
h0 = esn.warmup(u_tr[-200:])

# ============================================================
# Test 1: correction_v2 free_run (direct readout, no inverse)
# ============================================================
print("\n--- correction_v2 (fixed) ---")
r_v2 = esn.free_run(u_te, h0, n_init_trim=50)
y_pred_v2 = r_v2['y_pred']
m_v2 = compute_metrics(y_te, y_pred_v2, n_init_trim=50)
print(f"  y_pred: mean={y_pred_v2.mean():.3f}, std={y_pred_v2.std():.3f}, "
      f"max|y|={np.max(np.abs(y_pred_v2)):.3f}")
print(f"  y_true: mean={y_te.mean():.3f}, std={y_te.std():.3f}")
print(f"  RMSE={m_v2['rmse']:.4f}")

# Reference: direct arithmetic (NOT inverse_transform)
# y_pred should be approximately in the same scale as y_true
# mean within 2*std of y_true mean, std within [0.1, 10]*std of y_true
ref_mean = float(y_te.mean())
ref_std = float(y_te.std())
pred_mean = float(np.mean(y_pred_v2[50:]))
pred_std = float(np.std(y_pred_v2[50:]))

check("T1a v2 pred mean near true mean",
      abs(pred_mean - ref_mean) < 2 * ref_std,
      f"(pred={pred_mean:.2f}, true={ref_mean:.2f}, 2σ={2*ref_std:.2f})")
check("T1b v2 pred std in [0.1, 10]× true std",
      0.1 * ref_std < pred_std < 10 * ref_std,
      f"(pred={pred_std:.2f}, true={ref_std:.2f})")
check("T1c v2 RMSE finite and < 2× true std",
      np.isfinite(m_v2['rmse']) and m_v2['rmse'] < 2 * ref_std,
      f"(RMSE={m_v2['rmse']:.3f}, 2σ={2*ref_std:.2f})")

# ============================================================
# Test 2: old correction_v1 free_run (with inverse_transform)
# Simulate the v1 bug: apply scaler_y.inverse_transform to readout output
# ============================================================
print("\n--- correction_v1 (old, with inverse_transform) ---")
# Reproduce v1 free_run: y_pred = scaler_y.inverse_transform(readout.predict(H))
u_s = esn.scaler_u.transform(u_te.reshape(-1, 1)).ravel()
H = esn._advance(u_s, h0)
y_pred_v1 = esn.scaler_y.inverse_transform(
    esn.readout.predict(H).reshape(-1, 1)).ravel()
m_v1 = compute_metrics(y_te, y_pred_v1, n_init_trim=50)
print(f"  y_pred: mean={y_pred_v1.mean():.3f}, std={y_pred_v1.std():.3f}, "
      f"max|y|={np.max(np.abs(y_pred_v1)):.3f}")
print(f"  RMSE={m_v1['rmse']:.4f}")

v1_pred_mean = float(np.mean(y_pred_v1[50:]))
v1_pred_std = float(np.std(y_pred_v1[50:]))

# The v1 prediction should be WRONG scale (this is the bug)
# For mean=5, std=3 target with scaler mean≈5, scale≈3:
# v1 output ≈ 5 + 3*(5 + 3*noise) ≈ 20+ (wrong)
check("T2a v1 pred mean NOT near true mean (bug confirmed)",
      abs(v1_pred_mean - ref_mean) >= 2 * ref_std,
      f"(pred={v1_pred_mean:.2f}, true={ref_mean:.2f}, 2σ={2*ref_std:.2f})")
check("T2b v1 RMSE > v2 RMSE (bug makes it worse)",
      m_v1['rmse'] > m_v2['rmse'],
      f"(v1={m_v1['rmse']:.3f}, v2={m_v2['rmse']:.3f})")

# ============================================================
# Test 3: Save/load round-trip with correction_v2
# ============================================================
print("\n--- Save/load round-trip ---")
import tempfile
tmpdir = tempfile.mkdtemp()
path = os.path.join(tmpdir, "test_esn.npz")
esn.save(path)
esn2 = ESNFreeRun.load(path)
r_orig = esn.free_run(u_te[:200], h0)
r_load = esn2.free_run(u_te[:200], h0)
diff = np.max(np.abs(r_orig['y_pred'] - r_load['y_pred']))
check("T3 save/load → identical predictions",
      diff < 1e-10, f"max diff={diff:.2e}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
print(f"RESULTS: {len(PASS)} PASS, {len(FAIL)} FAIL")
if FAIL:
    print(f"FAILED: {FAIL}")
print("=" * 60)

result = {
    'target': {'mean': float(y.mean()), 'std': float(y.std()),
               'note': 'non-zero mean, non-unit std'},
    'v2_fixed': {
        'pred_mean': pred_mean, 'pred_std': pred_std,
        'rmse': m_v2['rmse'], 'nrmse': m_v2['nrmse'],
    },
    'v1_old': {
        'pred_mean': v1_pred_mean, 'pred_std': v1_pred_std,
        'rmse': m_v1['rmse'], 'nrmse': m_v1['nrmse'],
    },
    'pass': PASS, 'fail': FAIL,
    'all_pass': len(FAIL) == 0,
}
out = os.path.join(HERE, 'results', 'scale_regression.json')
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(result, open(out, 'w'), indent=2)
print(f"Written: {out}")
sys.exit(0 if result['all_pass'] else 1)
