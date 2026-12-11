#!/usr/bin/env python3
"""Phase B CORRECTION_v1: Silverbox OFFICIAL free-run (fixed implementation).

FIXES over v1 (INVALID_IMPLEMENTATION):
  1. ESN: readout IS trained on train data; state warmed from train tail;
     prediction from trained readout (NOT h[init]); model saved.
  2. ARX/NARX: unified feature function; tanh(y²) consistent; no test-y init;
     no y-scaling (raw mV); direct numpy free-run.
  3. Data: SHA256 verified; segments from locked protocol; train-only preprocessing.
  4. Per-sample output: sample_id, u, y_true, y_pred, init_flag.
  5. Metrics computed ONLY from per-sample arrays.
  6. Cost: measured or NOT_MEASURED.

DESIGN (same as locked protocol):
  - 20 surrogate graphs × 5 shared init seeds
  - MaleCNS2048, random ESN, 20 surrogates, ARX, NARX
  - 3 test segments: test_multisine, test_arrow_full, test_arrow_noex
  - n_init trim = 50
"""
import os, sys, json, time, hashlib
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.sparse as sp
from src.esn import ESNFreeRun, build_esn, compute_metrics
from src.arx import ARXFreeRun, NARXFreeRun
from src.graph import load_npz_graph, normalize_graph, GraphData
import src.surrogates_exp03m as SUR
from scripts.load_silverbox import load_silverbox, seg, seg_indices, FS_HZ, N_INIT

SEEDS = [7, 21, 42, 99, 123]
SRR_SEEDS = list(range(7000, 7020))

def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()

def main():
    t_start = time.perf_counter()
    print(f"Phase B correction_v1 starting: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

    # ---- Load + verify data ----
    data = load_silverbox()
    U, Y, N = data['U'], data['Y'], data['N']
    print(f"Data: {N} samples, SHA256 {data['data_sha256'][:16]}... {data['sha_status']}", flush=True)
    print(f"Segments: {data['segments']}", flush=True)

    # ---- Load MaleCNS graph ----
    G = load_npz_graph(os.path.join(ROOT, 'malecns_top2048.npz'))
    Wraw = normalize_graph(G, target_radius=0.9, log_compress=True).W.tocsr().astype(np.float64)
    COMM = json.loads(np.load(os.path.join(ROOT, 'malecns_top2048.npz'), allow_pickle=True)['metadata'].item())['community_labels']
    print(f"MaleCNS: {Wraw.shape[0]} nodes, {Wraw.nnz} edges", flush=True)

    # ---- Generate surrogates ----
    t0 = time.perf_counter()
    surr, audits = [], []
    for s in SRR_SEEDS:
        C, acc = SUR.community_degree_swap_control(Wraw, COMM, seed=s, swap_factor=10.0, strength_match=True)
        CC = C.W if hasattr(C, 'W') else C
        CC = sp.csr_matrix(CC).astype(np.float64)
        Cn = normalize_graph(GraphData(list(range(CC.shape[0])), CC, {}), target_radius=0.9, log_compress=False).W.tocsr().astype(np.float64)
        a = SUR.structural_audit(Wraw, C, COMM)
        surr.append(Cn)
        audits.append({'surr_seed': s, 'swaps_accepted': int(acc), **a})
    surr_gen_s = time.perf_counter() - t0
    print(f"Surrogates: {len(surr)} in {surr_gen_s:.0f}s", flush=True)
    json.dump(audits, open(os.path.join(HERE, 'results', 'surr_audits.json'), 'w'), indent=1)

    # ---- Precompute train/test arrays ----
    tr_u, tr_y = seg(data, 'train')
    print(f"Train: {len(tr_u)} samples", flush=True)

    # ESN warmup: last 200 samples of train
    WARMUP = 200
    warmup_u = tr_u[-WARMUP:]
    warmup_y = tr_y[-WARMUP:]

    # ---- Fit baselines on train ----
    print("Fitting ARX...", flush=True)
    arx = ARXFreeRun()
    arx.fit(tr_u, tr_y, ridge_alpha=1.0)
    arx.save(os.path.join(HERE, 'models', 'arx.npz'))
    y_init_arx = float(tr_y[-1])  # init from train tail (NOT test y)

    print("Fitting NARX...", flush=True)
    narx = NARXFreeRun(hidden_size=32)
    narx.fit(tr_u, tr_y, hidden_size=32, max_iter=2000, seed=42)
    narx.save(os.path.join(HERE, 'models', 'narx.npz'))
    y_init_narx = float(tr_y[-1])

    # ---- Build random ESN graph ----
    Wr = sp.random(2048, 2048, density=Wraw.nnz / 2048**2, dtype=np.float64, random_state=9000)
    Wr = normalize_graph(GraphData(list(range(2048)), sp.csr_matrix(Wr), {}), target_radius=0.9, log_compress=False).W.tocsr().astype(np.float64)

    # ---- Run all methods ----
    results = {}  # (method, seed) -> {segment: per-sample dict + metrics}
    per_sample_store = {}  # for npz output

    t0 = time.perf_counter()
    test_segments = ['test_multisine', 'test_arrow_full', 'test_arrow_noex']

    def run_esn_method(method_name, W_graph, seed):
        esn = build_esn(W_graph, seed=seed, input_dim=1, leak=0.5, input_scale=0.5, bias_scale=0.01)
        esn.fit(tr_u, tr_y, warmup=200, ridge_alpha=1.0)
        esn.save(os.path.join(HERE, 'models', f'esn_{method_name}_s{seed}.npz'))
        h0 = esn.warmup(warmup_u)
        out = {}
        for sn in test_segments:
            u, y = seg(data, sn)
            r = esn.free_run_with_truth(u, y, h0, n_init_trim=N_INIT)
            m = compute_metrics(r['y_true'], r['y_pred'], n_init_trim=N_INIT)
            out[sn] = {'metrics': m, **r}
            per_sample_store[f'ps|{method_name}|{seed}|{sn}'] = {
                'sample_id': r['sample_id'], 'u': r['u'],
                'y_true': r['y_true'], 'y_pred': r['y_pred'],
                'init_flag': r['init_flag']}
        results[(method_name, seed)] = out

    def run_arx_narx(method_name, model, y_init):
        out = {}
        for sn in test_segments:
            u, y = seg(data, sn)
            r = model.free_run_with_truth(u, y, y_init, n_init_trim=N_INIT)
            m = compute_metrics(r['y_true'], r['y_pred'], n_init_trim=N_INIT)
            out[sn] = {'metrics': m, **r}
            per_sample_store[f'ps|{method_name}|0|{sn}'] = {
                'sample_id': r['sample_id'], 'u': r['u'],
                'y_true': r['y_true'], 'y_pred': r['y_pred'],
                'init_flag': r['init_flag']}
        results[(method_name, 0)] = out

    # ARX + NARX (single fit, no seed)
    print("Running ARX free-run...", flush=True)
    run_arx_narx('arx', arx, y_init_arx)
    print("Running NARX free-run...", flush=True)
    run_arx_narx('narx', narx, y_init_narx)

    # MaleCNS × 5 seeds
    for s in SEEDS:
        t1 = time.perf_counter()
        run_esn_method('malecns', Wraw, s)
        print(f"  malecns s{s}: {time.perf_counter()-t1:.1f}s", flush=True)

    # Random ESN × 5 seeds (graph seed = 9000+init_seed)
    for s in SEEDS:
        t1 = time.perf_counter()
        Wr_s = sp.random(2048, 2048, density=Wraw.nnz / 2048**2, dtype=np.float64, random_state=9000+s)
        Wr_s = normalize_graph(GraphData(list(range(2048)), sp.csr_matrix(Wr_s), {}), target_radius=0.9, log_compress=False).W.tocsr().astype(np.float64)
        run_esn_method('random_esn', Wr_s, s)
        print(f"  random_esn s{s}: {time.perf_counter()-t1:.1f}s", flush=True)

    # 20 surrogates × 5 seeds
    for i, CS in enumerate(surr):
        for s in SEEDS:
            t1 = time.perf_counter()
            run_esn_method(f'surr_{SRR_SEEDS[i]}', CS, s)
            print(f"  surr_{SRR_SEEDS[i]} s{s}: {time.perf_counter()-t1:.1f}s", flush=True)

    eval_s = time.perf_counter() - t0
    print(f"Evaluation done: {len(results)} (method,seed) in {eval_s:.0f}s", flush=True)

    # ---- Save per-sample predictions ----
    np.savez_compressed(os.path.join(HERE, 'results', 'per_sample_predictions.npz'),
                        **per_sample_store)
    print(f"Per-sample predictions saved ({len(per_sample_store)} arrays)", flush=True)

    # ---- Compute summary metrics (from per-sample arrays) ----
    summary = {}
    for (method, seed), segs in results.items():
        summary[f'{method}|{seed}'] = {
            sn: segs[sn]['metrics'] for sn in test_segments
        }

    # Baselines summary
    summary['arx|0'] = {sn: results[('arx', 0)][sn]['metrics'] for sn in test_segments}
    summary['narx|0'] = {sn: results[('narx', 0)][sn]['metrics'] for sn in test_segments}

    # ---- Statistical contrasts ----
    import statistics
    def contrast(a, b, sn, key='rmse'):
        da = np.array([results[(a, s)][sn]['metrics'][key] for s in SEEDS if (a, s) in results])
        db = np.array([results[(b, s)][sn]['metrics'][key] for s in SEEDS if (b, s) in results])
        if len(da) != len(db) or len(da) == 0:
            return None
        dd = da - db
        rng = np.random.default_rng(1)
        bt = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
        return {'delta': float(dd.mean()),
                'ci': [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}

    stats = {}
    for sn in ['test_multisine', 'test_arrow_full']:
        stats[sn] = {}
        stats[sn]['malecns_vs_random'] = contrast('malecns', 'random_esn', sn)
        # Pooled surrogate
        srm = {s: np.mean([results[(f'surr_{g}', s)][sn]['metrics']['rmse'] for g in SRR_SEEDS]) for s in SEEDS}
        da = np.array([results[('malecns', s)][sn]['metrics']['rmse'] for s in SEEDS])
        db = np.array(list(srm.values()))
        dd = da - db
        rng = np.random.default_rng(1)
        bt = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
        stats[sn]['malecns_vs_surr_pooled'] = {
            'delta': float(dd.mean()),
            'ci': [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]
        }
        # vs ARX / NARX (single value, not paired)
        for base_name in ['arx', 'narx']:
            bv = results[(base_name, 0)][sn]['metrics']['rmse']
            da = np.array([results[('malecns', s)][sn]['metrics']['rmse'] for s in SEEDS])
            dd = da - bv
            rng = np.random.default_rng(1)
            bt = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
            stats[sn][f'malecns_vs_{base_name}'] = {
                'delta': float(dd.mean()),
                'ci': [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]
            }

    # ---- Cost ----
    cost = {
        'surrogate_generation_s': round(surr_gen_s, 1),
        'evaluation_s': round(eval_s, 1),
        'total_s': round(time.perf_counter() - t_start, 1),
        'free_run_latency_ms_per_sample': 'NOT_MEASURED',
        'peak_memory_mb': 'NOT_MEASURED',
        'energy': 'NOT_MEASURED',
    }

    # ---- Write results ----
    out = {
        'protocol': 'Exp03-PhaseB-SilverboxFreeRun-correction_v1',
        'supersedes': 'Exp03-PhaseB-SilverboxFreeRun-v1 (INVALID_IMPLEMENTATION)',
        'corrections': [
            'ESN: readout trained on train, state warmed from train tail, prediction from readout',
            'ARX/NARX: unified feature function, tanh(y²) consistent, no test-y init, no y-scaling',
            'Data: SHA256 verified, segments from locked protocol',
            'Per-sample output: sample_id, u, y_true, y_pred, init_flag',
        ],
        'fs_hz': FS_HZ, 'n_init': N_INIT,
        'seeds': SEEDS, 'surr_seeds': SRR_SEEDS,
        'data_sha256': data['data_sha256'],
        'data_sha_status': data['sha_status'],
        'segments': {k: [int(s), int(e)] for k, (s, e) in data['segments'].items()},
        'summary': summary,
        'stats': stats,
        'cost': cost,
        'design_note': 'Crossed design: 20 surrogates × 5 shared init seeds. '
                       'ARX/NARX are single-fit (no seed). '
                       '100 surrogate cells are NOT 100 independent MaleCNS replications.',
        'total_wall_s': round(time.perf_counter() - t_start, 1),
    }
    json.dump(out, open(os.path.join(HERE, 'results', 'freerun_stats_v1.json'), 'w'), indent=1)
    print(f"\nPhase B correction_v1 DONE in {out['total_wall_s']:.0f}s", flush=True)
    print(f"Results: {os.path.join(HERE, 'results', 'freerun_stats_v1.json')}", flush=True)

if __name__ == '__main__':
    main()
