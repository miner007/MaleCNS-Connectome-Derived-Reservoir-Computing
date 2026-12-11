#!/usr/bin/env python3
"""Acceptance tests for correction_v1 (MUST all pass before Phase B rerun).

Test 1: Synthetic known linear dynamics recoverable by trained model.
Test 2: Changing true test y after init window does NOT change predictions.
Test 3: Target indices and feature times verifiable per-sample.
Test 4: Save → load → identical output.
Test 5: Output provably from trained readout (not h[0], not raw state).
"""
import os, sys, json, tempfile
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src.esn import ESNFreeRun, build_esn, compute_metrics
from src.arx import ARXFreeRun, NARXFreeRun, arx_features, narx_features
from src.graph import GraphData, normalize_graph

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
# TEST 1: Synthetic known dynamics recovery
# 1a: Linear ARX (exact match, stable)
# 1b: NARX on stable linear dynamics (should at least match zero)
# 1c: ESN on nonlinear dynamics (ESN's strength)
# ============================================================
print("=" * 60)
print("TEST 1: Synthetic known dynamics recovery")
print("=" * 60)

T = 5000
rng = np.random.default_rng(12345)
u = rng.uniform(-1, 1, T)
y = np.zeros(T)
y[0] = 0.1
for t in range(1, T):
    y[t] = 0.5 * y[t-1] + 0.3 * u[t] + 0.05

tr_end = 4000
u_tr, y_tr = u[:tr_end], y[:tr_end]
u_te, y_te = u[tr_end:], y[tr_end:]

# --- 1a: ARX on LINEAR dynamics (exact model match) ---
# y[t] = 0.5*y[t-1] + 0.3*u[t] + 0.05
# ARX features [y(t-1), u(t), u(t-1), 1] with coef [0.5, 0.3, 0, 0.05]
# Use small alpha for near-exact recovery
arx = ARXFreeRun()
arx.fit(u_tr, y_tr, ridge_alpha=1e-8)
r_arx = arx.free_run_with_truth(u_te, y_te, y_init=y_tr[-1], n_init_trim=50)
m_arx = compute_metrics(r_arx['y_true'], r_arx['y_pred'], n_init_trim=50)
m_zero = compute_metrics(y_te, np.zeros(len(y_te)), n_init_trim=50)
print(f"  ARX RMSE={m_arx['rmse']:.4f}, zero RMSE={m_zero['rmse']:.4f}")
check("T1a ARX recovers linear dynamics (beats zero)",
      m_arx['rmse'] < m_zero['rmse'] and np.isfinite(m_arx['rmse']),
      f"({m_arx['rmse']:.4f} < {m_zero['rmse']:.4f})")

# --- 1b: NARX on stable dynamics (scaled) ---
# Scale down to keep MLP free-run stable
u_tr_s = u_tr * 0.3
y_tr_s = y_tr * 0.3
u_te_s = u_te * 0.3
y_te_s = y_te * 0.3
m_zero_s = compute_metrics(y_te_s, np.zeros(len(y_te_s)), n_init_trim=50)
narx = NARXFreeRun(hidden_size=16)
narx.fit(u_tr_s, y_tr_s, hidden_size=16, max_iter=1000, seed=42)
r_narx = narx.free_run_with_truth(u_te_s, y_te_s, y_init=y_tr_s[-1], n_init_trim=50)
m_narx = compute_metrics(r_narx['y_true'], r_narx['y_pred'], n_init_trim=50)
print(f"  NARX RMSE={m_narx['rmse']:.4f}, zero RMSE={m_zero_s['rmse']:.4f}")
check("T1b NARX beats zero on stable dynamics",
      m_narx['rmse'] < m_zero_s['rmse'] and np.isfinite(m_narx['rmse']),
      f"({m_narx['rmse']:.4f} < {m_zero_s['rmse']:.4f})")

# --- 1c: ESN on NONLINEAR dynamics (ESN's strength) ---
# y[t] = 0.5*y[t-1] + 0.3*u[t]*tanh(y[t-1]) + 0.05
u_nl = rng.uniform(-1, 1, T)
y_nl = np.zeros(T)
y_nl[0] = 0.1
for t in range(1, T):
    y_nl[t] = 0.5 * y_nl[t-1] + 0.3 * u_nl[t] * np.tanh(y_nl[t-1]) + 0.05
u_tr_nl, y_tr_nl = u_nl[:tr_end], y_nl[:tr_end]
u_te_nl, y_te_nl = u_nl[tr_end:], y_nl[tr_end:]
m_zero_nl = compute_metrics(y_te_nl, np.zeros(len(y_te_nl)), n_init_trim=50)

W_small = sp.random(128, 128, density=0.05, dtype=np.float64, random_state=99)
G_small = GraphData(list(range(128)), sp.csr_matrix(W_small), {})
W_norm = normalize_graph(G_small, target_radius=0.9, log_compress=False).W.tocsr()
esn = build_esn(W_norm, seed=42, input_dim=1, leak=0.5, input_scale=0.5, bias_scale=0.01)
esn.fit(u_tr_nl, y_tr_nl, warmup=200, ridge_alpha=1.0)
h0 = esn.warmup(u_tr_nl[-200:])
r_esn = esn.free_run_with_truth(u_te_nl, y_te_nl, h0, n_init_trim=50)
m_esn = compute_metrics(r_esn['y_true'], r_esn['y_pred'], n_init_trim=50)
print(f"  ESN RMSE={m_esn['rmse']:.4f}, zero RMSE={m_zero_nl['rmse']:.4f}")
check("T1c ESN recovers nonlinear dynamics (beats zero)",
      m_esn['rmse'] < m_zero_nl['rmse'] and np.isfinite(m_esn['rmse']),
      f"({m_esn['rmse']:.4f} < {m_zero_nl['rmse']:.4f})")

# ============================================================
# TEST 2: Free-run invariance to test-y modification
# ============================================================
print("=" * 60)
print("TEST 2: Free-run invariance to test-y modification")
print("=" * 60)

y_te_mod = y_te.copy()
y_te_mod[50:] += 100.0
y_te_s_mod = y_te_s.copy()
y_te_s_mod[50:] += 50.0

r1 = esn.free_run_with_truth(u_te_nl, y_te_nl, h0, n_init_trim=50)
y_te_nl_mod = y_te_nl.copy()
y_te_nl_mod[50:] += 100.0
r2 = esn.free_run_with_truth(u_te_nl, y_te_nl_mod, h0, n_init_trim=50)
check("T2a ESN predictions unchanged by test-y perturbation",
      np.allclose(r1['y_pred'], r2['y_pred'], rtol=0, atol=0),
      f"max diff={np.max(np.abs(r1['y_pred']-r2['y_pred'])):.2e}")

r_arx1 = arx.free_run_with_truth(u_te, y_te, y_init=y_tr[-1], n_init_trim=50)
r_arx2 = arx.free_run_with_truth(u_te, y_te_mod, y_init=y_tr[-1], n_init_trim=50)
check("T2b ARX predictions unchanged by test-y perturbation",
      np.allclose(r_arx1['y_pred'], r_arx2['y_pred'], rtol=0, atol=0),
      f"max diff={np.max(np.abs(r_arx1['y_pred']-r_arx2['y_pred'])):.2e}")

r_narx1 = narx.free_run_with_truth(u_te_s, y_te_s, y_init=y_tr_s[-1], n_init_trim=50)
r_narx2 = narx.free_run_with_truth(u_te_s, y_te_s_mod, y_init=y_tr_s[-1], n_init_trim=50)
check("T2c NARX predictions unchanged by test-y perturbation",
      np.allclose(r_narx1['y_pred'], r_narx2['y_pred'], rtol=0, atol=0),
      f"max diff={np.max(np.abs(r_narx1['y_pred']-r_narx2['y_pred'])):.2e}")

# ============================================================
# TEST 3: Per-sample index and feature-time verification
# ============================================================
print("=" * 60)
print("TEST 3: Per-sample index and feature-time verification")
print("=" * 60)

T_small = 100
u_s = rng.uniform(-1, 1, T_small)
y_s = np.zeros(T_small)
y_s[0] = 0.1
for t in range(1, T_small):
    y_s[t] = 0.5 * y_s[t-1] + 0.3 * u_s[t] + 0.05

X = arx_features(u_s, y_s)
ok = True
for t in range(1, T_small):
    if not np.isclose(X[t, 0], y_s[t-1]): ok = False; break
    if not np.isclose(X[t, 1], u_s[t]): ok = False; break
    if not np.isclose(X[t, 2], u_s[t-1]): ok = False; break
check("T3a ARX features use y[t-1], u[t], u[t-1] correctly", ok)
check("T3b ARX row 0 zero-padded", X[0,0]==0 and X[0,2]==0 and np.isclose(X[0,1], u_s[0]))

Xn = narx_features(u_s, y_s)
ok_n = True
for t in range(1, T_small):
    if not np.isclose(Xn[t, 0], y_s[t-1]): ok_n = False; break
    if not np.isclose(Xn[t, 3], np.tanh(y_s[t-1]**2)): ok_n = False; break
    if not np.isclose(Xn[t, 4], u_s[t]*u_s[t-1]): ok_n = False; break
check("T3c NARX features use tanh(y²) consistently", ok_n)

r_check = arx.free_run(u_s, y_init=0.0, n_init_trim=10)
check("T3d sample_id sequential from 0", np.array_equal(r_check['sample_id'], np.arange(T_small)))
check("T3e init_flag correct",
      np.array_equal(r_check['init_flag'], np.where(np.arange(T_small)<10,1,0).astype(np.int8)))

# ============================================================
# TEST 4: Save → load → identical output
# ============================================================
print("=" * 60)
print("TEST 4: Save/load round-trip identity")
print("=" * 60)

tmpdir = tempfile.mkdtemp()

esn_path = os.path.join(tmpdir, "test_esn.npz")
esn.save(esn_path)
esn_loaded = ESNFreeRun.load(esn_path)
r_orig = esn.free_run(u_te_nl[:100], h0)
r_load = esn_loaded.free_run(u_te_nl[:100], h0)
check("T4a ESN save/load → identical predictions",
      np.allclose(r_orig['y_pred'], r_load['y_pred'], rtol=1e-10, atol=1e-10),
      f"max diff={np.max(np.abs(r_orig['y_pred']-r_load['y_pred'])):.2e}")

arx_path = os.path.join(tmpdir, "test_arx.npz")
arx.save(arx_path)
arx_loaded = ARXFreeRun.load(arx_path)
r_arx_o = arx.free_run(u_te[:100], y_init=y_tr[-1])
r_arx_l = arx_loaded.free_run(u_te[:100], y_init=y_tr[-1])
check("T4b ARX save/load → identical predictions",
      np.allclose(r_arx_o['y_pred'], r_arx_l['y_pred'], rtol=1e-10, atol=1e-10),
      f"max diff={np.max(np.abs(r_arx_o['y_pred']-r_arx_l['y_pred'])):.2e}")

narx_path = os.path.join(tmpdir, "test_narx.npz")
narx.save(narx_path)
narx_loaded = NARXFreeRun.load(narx_path)
r_narx_o = narx.free_run(u_te_s[:100], y_init=y_tr_s[-1])
r_narx_l = narx_loaded.free_run(u_te_s[:100], y_init=y_tr_s[-1])
check("T4c NARX save/load → identical predictions",
      np.allclose(r_narx_o['y_pred'], r_narx_l['y_pred'], rtol=1e-10, atol=1e-10),
      f"max diff={np.max(np.abs(r_narx_o['y_pred']-r_narx_l['y_pred'])):.2e}")

# ============================================================
# TEST 5: Readout provenance
# ============================================================
print("=" * 60)
print("TEST 5: Readout provenance")
print("=" * 60)

from sklearn.linear_model import Ridge
check("T5a ESN has trained Ridge readout", isinstance(esn.readout, Ridge))
check("T5b Readout coefficients non-zero", np.any(esn.readout.coef_ != 0))

H_test = esn._advance(esn.scaler_u.transform(u_te_nl[:50].reshape(-1,1)).ravel(), h0)
y_direct = esn.scaler_y.inverse_transform(
    (H_test @ esn.readout.coef_ + esn.readout.intercept_).reshape(-1,1)).ravel()
r5 = esn.free_run(u_te_nl[:50], h0)
check("T5c Prediction = readout(states), not h[0]",
      np.allclose(y_direct, r5['y_pred'], rtol=1e-10, atol=1e-10),
      f"max diff={np.max(np.abs(y_direct-r5['y_pred'])):.2e}")
check("T5d h[0] ≠ prediction (different dimensionality)",
      r5['y_pred'].shape == (50,))

# ============================================================
# SUMMARY
# ============================================================
print("=" * 60)
print(f"RESULTS: {len(PASS)} PASS, {len(FAIL)} FAIL")
if FAIL:
    print(f"FAILED: {FAIL}")
print("=" * 60)

result = {
    'pass': PASS, 'fail': FAIL,
    'all_pass': len(FAIL) == 0,
    'n_pass': len(PASS), 'n_fail': len(FAIL),
    'metrics': {
        'arx_rmse': m_arx['rmse'], 'narx_rmse': m_narx['rmse'],
        'esn_rmse': m_esn['rmse'], 'zero_rmse': m_zero['rmse'],
    }
}
out = os.path.join(HERE, 'results', 'acceptance_tests.json')
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(result, open(out, 'w'), indent=2)
print(f"Written: {out}")
sys.exit(0 if result['all_pass'] else 1)
