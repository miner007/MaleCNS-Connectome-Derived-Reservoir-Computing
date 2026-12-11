#!/usr/bin/env python3
"""Re-infer saved seed=7 models on all 3 test segments (correction_v2).

Uses SAVED models (no retraining). Compares correction_v1 (buggy
inverse_transform) vs correction_v2 (direct readout output).
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from src.esn import ESNFreeRun, compute_metrics
from src.arx import ARXFreeRun, NARXFreeRun
from src.graph import load_npz_graph, normalize_graph, GraphData
import scipy.sparse as sp

# Load data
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

def seg(name):
    s, e = SEGMENTS[name]
    return U[s:e], Y[s:e]

tr_u, tr_y = seg('train')
y_init = float(tr_y[-1])
test_segs = ['test_multisine', 'test_arrow_full', 'test_arrow_noex']

results = {}

# ---- Load saved seed=7 ESN models ----
for method in ['malecns', 'random_esn', 'surr_7000']:
    fname = f'esn_{method}_s7.npz'
    fpath = os.path.join(ROOT, 'correction_v1', 'models', fname)
    if not os.path.exists(fpath):
        print(f"  {method}: MISSING ({fname})")
        results[method] = {'status': 'MISSING'}
        continue

    esn = ESNFreeRun.load(fpath)
    h0 = esn.warmup(tr_u[-WARMUP:])

    out = {}
    for sn in test_segs:
        u, y = seg(sn)
        # v2 (fixed): direct readout
        r_v2 = esn.free_run_with_truth(u, y, h0, n_init_trim=N_INIT)
        m_v2 = compute_metrics(r_v2['y_true'], r_v2['y_pred'], n_init_trim=N_INIT)

        # v1 (buggy): replicate inverse_transform
        u_s = esn.scaler_u.transform(u.reshape(-1, 1)).ravel()
        H = esn._advance(u_s, h0)
        y_pred_v1 = esn.scaler_y.inverse_transform(
            esn.readout.predict(H).reshape(-1, 1)).ravel()
        m_v1 = compute_metrics(y, y_pred_v1, n_init_trim=N_INIT)

        out[sn] = {
            'v1': {'rmse': m_v1['rmse'], 'nrmse': m_v1['nrmse'],
                    'y_pred_mean': float(np.mean(y_pred_v1[N_INIT:])),
                    'y_pred_std': float(np.std(y_pred_v1[N_INIT:])),
                    'y_pred_max_abs': float(np.max(np.abs(y_pred_v1[N_INIT:]))),
                    'y_pred': y_pred_v1,
                    'y_true': y,
                    'u': u,
                    'sample_id': np.arange(len(u), dtype=np.int64),
                    'init_flag': np.where(np.arange(len(u)) < N_INIT, 1, 0).astype(np.int8)},
            'v2': {'rmse': m_v2['rmse'], 'nrmse': m_v2['nrmse'],
                    'y_pred_mean': float(np.mean(r_v2['y_pred'][N_INIT:])),
                    'y_pred_std': float(np.std(r_v2['y_pred'][N_INIT:])),
                    'y_pred_max_abs': float(np.max(np.abs(r_v2['y_pred'][N_INIT:]))),
                    'y_pred': r_v2['y_pred'],
                    'y_true': r_v2['y_true'],
                    'u': r_v2['u'],
                    'sample_id': r_v2['sample_id'],
                    'init_flag': r_v2['init_flag']},
        }
    results[method] = {'status': 'OK', 'segments': out}
    print(f"  {method}:")
    for sn in test_segs:
        d = out[sn]
        print(f"    {sn}: v1 RMSE={d['v1']['rmse']:.1f} v2 RMSE={d['v2']['rmse']:.1f} "
              f"v1 std={d['v1']['y_pred_std']:.1f} v2 std={d['v2']['y_pred_std']:.1f}")

# ---- ARX / NARX (unchanged, no scaler bug) ----
for name, loader, init_key in [
    ('arx', ARXFreeRun.load, 'y_init'),
    ('narx', NARXFreeRun.load, 'y_init'),
]:
    fpath = os.path.join(ROOT, 'correction_v1', 'models', f'{name}.npz')
    if not os.path.exists(fpath):
        results[name] = {'status': 'MISSING'}
        continue
    model = loader(fpath)
    out = {}
    for sn in test_segs:
        u, y = seg(sn)
        r = model.free_run_with_truth(u, y, y_init, n_init_trim=N_INIT)
        m = compute_metrics(r['y_true'], r['y_pred'], n_init_trim=N_INIT)
        out[sn] = {
            'rmse': m['rmse'], 'nrmse': m['nrmse'],
            'y_pred_mean': float(np.mean(r['y_pred'][N_INIT:])),
            'y_pred_std': float(np.std(r['y_pred'][N_INIT:])),
            'y_pred_max_abs': float(np.max(np.abs(r['y_pred'][N_INIT:]))),
            'y_pred': r['y_pred'], 'y_true': r['y_true'],
            'u': r['u'], 'sample_id': r['sample_id'],
            'init_flag': r['init_flag'],
        }
    results[name] = {'status': 'OK', 'segments': out}
    print(f"  {name}:")
    for sn in test_segs:
        d = out[sn]
        print(f"    {sn}: RMSE={d['rmse']:.1f} std={d['y_pred_std']:.1f} max|y|={d['y_pred_max_abs']:.1f}")

# ---- Save per-sample (exclude large arrays from JSON) ----
npz_data = {}
for method, mdata in results.items():
    if mdata.get('status') != 'OK':
        continue
    for sn, seg_data in mdata['segments'].items():
        for ver in ['v1', 'v2']:
            if ver in seg_data:
                d = seg_data[ver]
                prefix = f'ps|{method}|{ver}|'
            else:
                d = seg_data
                prefix = f'ps|{method}|{sn}|'
            npz_data[f'{prefix}sample_id'] = d['sample_id']
            npz_data[f'{prefix}u'] = d['u']
            npz_data[f'{prefix}y_true'] = d['y_true']
            npz_data[f'{prefix}y_pred'] = d['y_pred']
            npz_data[f'{prefix}init_flag'] = d['init_flag']

np.savez_compressed(os.path.join(HERE, 'results', 'per_sample_seed7.npz'), **npz_data)
print(f"\nPer-sample saved: {len(npz_data)} arrays")

# ---- JSON summary (without large arrays) ----
json_out = {}
for method, mdata in results.items():
    if mdata.get('status') != 'OK':
        json_out[method] = {'status': mdata['status']}
        continue
    json_out[method] = {}
    for sn, seg_data in mdata['segments'].items():
        for ver in ['v1', 'v2']:
            if ver in seg_data:
                d = seg_data[ver]
                json_out[method][f'{sn}_{ver}'] = {k: v for k, v in d.items()
                    if k not in ('y_pred', 'y_true', 'u', 'sample_id', 'init_flag')}
            elif ver not in seg_data and 'rmse' in seg_data:
                d = seg_data
                json_out[method][f'{sn}'] = {k: v for k, v in d.items()
                    if k not in ('y_pred', 'y_true', 'u', 'sample_id', 'init_flag')}

json_out['_note'] = ('输出尺度修正後的既有設定結果。'
    'v1 = correction_v1 (scaler_y.inverse_transform bug). '
    'v2 = correction_v2 (direct readout output). '
    'ARX/NARX unchanged (no scaler bug). '
    'Loader still uses full-data mean; official split + init pending verification. '
    'NOT a final official assessment.')
json.dump(json_out, open(os.path.join(HERE, 'results', 'seed7_reinfer.json'), 'w'), indent=1)
print(f"Summary saved: results/seed7_reinfer.json")
