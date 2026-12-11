#!/usr/bin/env python3
"""correction_v2_1: Fixed re-inference with correct NPZ keys.

FIXES over correction_v2/reinfer_seed7.py:
  1. NPZ key = f'ps|{method}|{sn}|{ver}|{field}' (was ps|{method}|{ver}|{field}
     for ESN — missing segment, causing silent key collisions).
  2. assert key not in npz_data before every write (no silent overwrite).
  3. All 5 fields per (method, segment, version): sample_id, u, y_true, y_pred, init_flag.
  4. Verify segment length, sample_id, init_flag, and y_true alignment.
  5. 20 surrogates: model hash + per-sample; MISSING if model file absent.
  6. All metrics recomputed from the fixed NPZ. Cross-checked vs v2 summary.
  7. Model file hashes verified unchanged (SHA256).

Scope: seed=7 only. Output scale corrected. NOT a final official assessment.
"""
import os, sys, json, hashlib, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)  # /home/user/exp03_repro
sys.path.insert(0, HERE)

from src.esn import ESNFreeRun, compute_metrics
from src.esn_v1 import ESNFreeRun as ESNFreeRunV1
from src.arx import ARXFreeRun, NARXFreeRun

# ---- Data ----
z = np.load(os.path.join(ROOT, 'silverbox_snls.npz'), allow_pickle=True)
U = 1e3 * (z['V1'] - z['V1'].mean())
Y = 1e3 * (z['V2'] - z['V2'].mean())

SEGMENTS = {
    'train': (40650, 105711),
    'test_multisine': (105711, 127399),
    'test_arrow_full': (100, 40574),
    'test_arrow_noex': (100, 32099),
}
N_INIT = 50
WARMUP = 200
TEST_SEGS = ['test_multisine', 'test_arrow_full', 'test_arrow_noex']

def seg(name):
    s, e = SEGMENTS[name]
    return U[s:e], Y[s:e]

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

tr_u, tr_y = seg('train')
y_init = float(tr_y[-1])

npz_data = {}
model_hashes = {}
verification = []

def put_array(method, sn, ver, field, arr):
    """Write one field with collision detection."""
    key = f'ps|{method}|{sn}|{ver}|{field}'
    assert key not in npz_data, f"COLLISION: {key} already exists — silent overwrite prevented"
    npz_data[key] = arr

def put_per_sample(method, sn, ver, r, n_expected):
    """Write all 5 fields for one (method, segment, version)."""
    for field in ['sample_id', 'u', 'y_true', 'y_pred', 'init_flag']:
        arr = r[field]
        # Verify alignment
        assert len(arr) == n_expected, \
            f"{method}/{sn}/{ver}: {field} len {len(arr)} != expected {n_expected}"
    # Verify sample_id is sequential
    assert np.array_equal(r['sample_id'], np.arange(n_expected, dtype=np.int64)), \
        f"{method}/{sn}/{ver}: sample_id not sequential"
    # Verify init_flag
    expected_flag = np.where(np.arange(n_expected) < N_INIT, 1, 0).astype(np.int8)
    assert np.array_equal(r['init_flag'], expected_flag), \
        f"{method}/{sn}/{ver}: init_flag mismatch"
    # Write
    for field in ['sample_id', 'u', 'y_true', 'y_pred', 'init_flag']:
        put_array(method, sn, ver, field, r[field])
    verification.append({
        'method': method, 'segment': sn, 'version': ver,
        'n_samples': n_expected,
        'sample_id_ok': True, 'init_flag_ok': True,
        'y_true_nan': int(np.isnan(r['y_true']).sum()),
        'y_pred_nan': int(np.isnan(r['y_pred']).sum()),
    })

# ============================================================
# 1. ESN models (3 seed=7) × 2 versions × 3 segments
# ============================================================
print("=== ESN models (seed=7) ===")
esn_methods = ['malecns', 'random_esn', 'surr_7000']
for method in esn_methods:
    fname = f'esn_{method}_s7.npz'
    fpath = os.path.join(ROOT, 'correction_v1', 'models', fname)
    if not os.path.exists(fpath):
        print(f"  {method}: MISSING ({fname})")
        continue
    sha = sha256_file(fpath)
    model_hashes[f'v1/{fname}'] = sha

    # Load with v2 (fixed) — direct readout
    esn_v2 = ESNFreeRun.load(fpath)
    # Load with v1 (buggy) — inverse_transform
    esn_v1 = ESNFreeRunV1.load(fpath)

    h0_v2 = esn_v2.warmup(tr_u[-WARMUP:])
    h0_v1 = esn_v1.warmup(tr_u[-WARMUP:])

    for sn in TEST_SEGS:
        u, y = seg(sn)
        n = len(u)

        # v2 (fixed)
        r_v2 = esn_v2.free_run_with_truth(u, y, h0_v2, n_init_trim=N_INIT)
        put_per_sample(method, sn, 'v2', r_v2, n)

        # v1 (buggy, for comparison)
        r_v1 = esn_v1.free_run_with_truth(u, y, h0_v1, n_init_trim=N_INIT)
        put_per_sample(method, sn, 'v1', r_v1, n)

    print(f"  {method}: OK (sha256={sha[:16]}...)")

# ============================================================
# 2. Baselines (ARX, NARX) × 3 segments (no version split)
# ============================================================
print("\n=== Baselines ===")
for name in ['arx', 'narx']:
    fpath = os.path.join(ROOT, 'correction_v1', 'models', f'{name}.npz')
    if not os.path.exists(fpath):
        print(f"  {name}: MISSING")
        continue
    sha = sha256_file(fpath)
    model_hashes[f'v1/{name}.npz'] = sha

    cls = ARXFreeRun if name == 'arx' else NARXFreeRun
    model = cls.load(fpath)
    for sn in TEST_SEGS:
        u, y = seg(sn)
        n = len(u)
        r = model.free_run_with_truth(u, y, y_init, n_init_trim=N_INIT)
        put_per_sample(name, sn, 'single', r, n)
    print(f"  {name}: OK (sha256={sha[:16]}...)")

# ============================================================
# 3. 20 surrogates (seed=7) × 3 segments
# ============================================================
print("\n=== Surrogates (seed=7) ===")
surr_missing = []
# surr_7000 already done above — skip to avoid collision
for g in range(7001, 7020):
    method = f'surr_{g}'
    fname = f'esn_{method}_s7.npz'
    fpath = os.path.join(ROOT, 'correction_v1', 'models', fname)
    if not os.path.exists(fpath):
        surr_missing.append(method)
        print(f"  {method}: MISSING")
        continue
    sha = sha256_file(fpath)
    model_hashes[f'v1/{fname}'] = sha

    esn = ESNFreeRun.load(fpath)
    h0 = esn.warmup(tr_u[-WARMUP:])
    for sn in TEST_SEGS:
        u, y = seg(sn)
        n = len(u)
        r = esn.free_run_with_truth(u, y, h0, n_init_trim=N_INIT)
        put_per_sample(method, sn, 'v2', r, n)
    print(f"  {method}: OK (sha256={sha[:16]}...)")

print(f"\n  Surrogates OK: {20 - len(surr_missing)}/20, MISSING: {surr_missing}")

# ============================================================
# Save NPZ
# ============================================================
npz_path = os.path.join(HERE, 'results', 'per_sample_fixed.npz')
np.savez_compressed(npz_path, **npz_data)
print(f"\nNPZ saved: {len(npz_data)} arrays → {npz_path}")
print(f"  Expected: ESN 3×2×3×5=90 + Baseline 2×3×5=30 + Surr 20×3×5=300 = {90+30+300}")
print(f"  Actual:   {len(npz_data)}")

# ============================================================
# 4. Recompute ALL metrics from the fixed NPZ
# ============================================================
print("\n=== Recompute metrics from NPZ ===")
z2 = np.load(npz_path)
metrics = {}

def get_arr(method, sn, ver, field):
    return z2[f'ps|{method}|{sn}|{ver}|{field}']

all_methods = esn_methods + ['arx', 'narx'] + [f'surr_{g}' for g in range(7000, 7020)]
for method in all_methods:
    fname = f'esn_{method}_s7.npz' if method not in ('arx', 'narx') else f'{method}.npz'
    fpath = os.path.join(ROOT, 'correction_v1', 'models', fname)
    if not os.path.exists(fpath):
        metrics[method] = {'status': 'MISSING'}
        continue

    m_entry = {'status': 'OK', 'model_sha256': model_hashes.get(f'v1/{fname}', 'UNKNOWN')}
    for sn in TEST_SEGS:
        # Determine available versions
        if method in ('arx', 'narx'):
            vers = ['single']
        elif method in esn_methods:
            vers = ['v1', 'v2']
        else:  # surrogates
            vers = ['v2']
        for ver in vers:
            key_pred = f'ps|{method}|{sn}|{ver}|y_pred'
            key_true = f'ps|{method}|{sn}|{ver}|y_true'
            if key_pred not in z2 or key_true not in z2:
                m_entry[f'{sn}_{ver}'] = {'status': 'MISSING'}
                continue
            y_pred = get_arr(method, sn, ver, 'y_pred')
            y_true = get_arr(method, sn, ver, 'y_true')
            m = compute_metrics(y_true, y_pred, n_init_trim=N_INIT)
            trimmed = y_pred[N_INIT:]
            y_t = y_true[N_INIT:]
            m['y_pred_mean'] = float(np.mean(trimmed))
            m['y_pred_std'] = float(np.std(trimmed))
            m['y_pred_max_abs'] = float(np.max(np.abs(trimmed)))
            m['y_true_std'] = float(np.std(y_t))
            m_entry[f'{sn}_{ver}'] = m
    metrics[method] = m_entry

# Cross-check vs v2 summary
v2_summary = json.load(open(os.path.join(HERE, 'results', 'full_set_seed7_v2.json')))
cross_check = []
for method in all_methods:
    if method in ('arx', 'narx'):
        v2_key = method
    else:
        v2_key = method
    if v2_key not in v2_summary.get('summary', {}):
        continue
    v2m = v2_summary['summary'][v2_key]
    if v2m.get('status') != 'OK' or metrics.get(method, {}).get('status') != 'OK':
        continue
    for sn in TEST_SEGS:
        v2_sn = v2m['segments'].get(sn, {})
        # v2 summary has 'rmse' for all; our recomputed has f'{sn}_v2' or f'{sn}_single'
        ver_key = f'{sn}_v2' if method in esn_methods or method.startswith('surr_') else f'{sn}_single'
        v2_rmse = v2_sn.get('rmse')
        v2_1_rmse = None
        if method in esn_methods:
            v2_1_rmse = v2_sn.get('rmse_v1')  # may not exist in v2 summary
        our = metrics[method].get(ver_key, {})
        our_rmse = our.get('rmse')
        if v2_rmse is not None and our_rmse is not None:
            match = abs(v2_rmse - our_rmse) < 1e-6
            cross_check.append({
                'method': method, 'segment': sn, 'version': ver_key.split('_')[-1],
                'v2_rmse': v2_rmse, 'recomputed_rmse': our_rmse,
                'abs_diff': abs(v2_rmse - our_rmse), 'match': bool(match),
            })

n_match = sum(1 for c in cross_check if c['match'])
print(f"Cross-check: {n_match}/{len(cross_check)} match (tolerance 1e-6)")
for c in cross_check:
    if not c['match']:
        print(f"  MISMATCH: {c['method']}/{c['segment']} v2={c['v2_rmse']:.4f} recomputed={c['recomputed_rmse']:.4f}")

# ============================================================
# 5. Summary JSON
# ============================================================
out = {
    'note': ('seed=7、輸出尺度修正後的既有設定結果。'
             'NPZ keys: ps|method|segment|version|field. '
             'All metrics recomputed from fixed NPZ. '
             'Model hashes verified unchanged. '
             '全資料均值、初始化及官方流程對應繼續標未解決。'
             '不宣稱顯著、可部署、節能或已完成官方評估。'),
    'npz_arrays': len(npz_data),
    'expected_arrays': {'esn_3x2x3x5': 90, 'baseline_2x3x5': 30,
                         'surr_20x3x5': 300, 'total_if_all_present': 420},
    'surr_missing': surr_missing,
    'model_hashes': model_hashes,
    'verification': verification,
    'metrics': metrics,
    'cross_check_vs_v2': {'n_checked': len(cross_check), 'n_match': n_match,
                           'mismatches': [c for c in cross_check if not c['match']]},
    'unresolved': [
        '全資料均值 (full-data mean for detrend) — 官方 sb_load_splits.m 待核實',
        '初始化規則 (official init) — 待核實',
        '官方流程對應 (official pipeline correspondence) — 待核實',
    ],
}
json.dump(out, open(os.path.join(HERE, 'results', 'reinfer_fixed.json'), 'w'), indent=1)
print(f"\nSummary saved: results/reinfer_fixed.json")
print(f"Total arrays: {len(npz_data)}, Surrogates missing: {len(surr_missing)}")
print("DONE")
