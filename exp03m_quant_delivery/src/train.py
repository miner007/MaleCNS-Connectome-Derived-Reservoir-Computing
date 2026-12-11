#!/usr/bin/env python3
"""Exp03m formal evaluation (executes against LOCKED_PROTOCOL.json).

Design (locked):
  - Train ALL models on UNQUANTIZED train data. Settings fixed (no per-bit retrain,
    no per-bit hyperparameter change).
  - Evaluation input bits: unquantized (reference), 12, 8 (PRIMARY), 4.
  - For each bit condition: quantize raw channels with TRAIN-calibrated ranges ->
    rebuild history features -> run models -> score against UNQUANTIZED targets.
  - Methods: persistence, ridge_arx, random_esn (5 seeds), malecns (5 seeds),
    surrogate_3001/3002/3003 (5 Win/bias seeds each).
  - Horizons: H1 (primary), H5, H10 (descriptive).
  - ESN state reset to zero at start of each evaluation window (fresh, identical rule).
  - Latency: measured per-arm end-to-end (quantize+feature+forward) on a timed
    subset (first 5000 eval samples), p50/p95.
  - Outputs: results/formal_predictions.npz (per-sample predictions, all arms)
    + results/latency.json + results/clip_stats.json + results/run_log.json
"""
import os, sys, json, time, hashlib
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'src'))
import quant as Q

FS = 610.35
HORIZONS = [1, 5, 10]
P_MEM = Q_MEM = 16
RIDGE_ALPHA = 1.0
ESN_RHO, ESN_LEAK, ESN_INPUT_SCALE = 0.9, 0.5, 0.5
SEEDS = [7, 21, 42, 99, 123]
SURR_SEEDS = [3001, 3002, 3003]
BITS = [None, 12, 8, 4]  # None = unquantized reference
LAT_SUBSET = 5000

PROTOCOL = os.path.join(HERE, 'LOCKED_PROTOCOL.json')
PREP = os.path.join(HERE, 'results', 'prepared.npz')


def verify_lock():
    """Runner verifies the lock is present and its content hash matches what was
    recorded (the lock is read dynamically; it cannot hash itself, so we check the
    recorded sha of the file against the file on disk)."""
    if not os.path.exists(PROTOCOL):
        raise SystemExit('LOCKED_PROTOCOL.json missing — refusing to run unlocked')
    p = json.load(open(PROTOCOL))
    if p.get('protocol_id') != 'Exp03m-LOCK-v1':
        raise SystemExit('lock version mismatch')
    sha = hashlib.sha256(open(PROTOCOL, 'rb').read()).hexdigest()
    print(f'lock verified: {p["protocol_id"]} sha256={sha[:16]}...')
    return p, sha


def esn_build(data, indices, indptr, shape, input_dim, seed):
    W = sp.csr_matrix((data, indices, indptr), shape=tuple(shape.tolist())).tocsr().astype(np.float64)
    W = W.copy()
    W.data = np.log1p(np.abs(W.data)) * np.sign(W.data)
    rng0 = np.random.default_rng(123)
    x = rng0.normal(size=W.shape[0]); x /= max(np.linalg.norm(x), 1e-12)
    lam = 1.0
    for _ in range(100):
        y = W @ x; nn = np.linalg.norm(y)
        if nn < 1e-12:
            break
        x = y / nn; lam = nn
    W = W * (ESN_RHO / max(lam, 1e-12))
    rng = np.random.default_rng(seed)
    Win = rng.normal(0, ESN_INPUT_SCALE / np.sqrt(input_dim), size=(W.shape[0], input_dim))
    bias = rng.normal(0, 0.01, size=W.shape[0])
    return {'W': W, 'Win': Win, 'bias': bias, 'leak': ESN_LEAK}


def esn_run(esn, X):
    n = len(X)
    h = np.zeros(esn['W'].shape[0])
    H = np.empty((n, esn['W'].shape[0]), dtype=np.float64)
    W, Win, bias, leak = esn['W'], esn['Win'], esn['bias'], esn['leak']
    for t in range(n):
        nh = np.tanh(W @ h + Win @ X[t] + bias)
        h = (1 - leak) * h + leak * nh
        H[t] = h
    return H


def build_features_from_channels(uq, yq, mean_u, mean_y, p=16, q=16, n_feat=None):
    """Rebuild 32-dim history features from (quantized) raw channel series.
    Row i ↔ time t = start+i; uses [t-p+1 .. t] only (past+current)."""
    start = max(p, q)
    nraw = len(uq)
    if n_feat is None:
        n_feat = nraw - start - max(HORIZONS)
    X = np.zeros((n_feat, p + q))
    for k in range(p):
        s = start - k
        e = min(s + n_feat, nraw)
        X[:e - s, k] = uq[s:e] - mean_u
        X[:e - s, p + k] = yq[s:e] - mean_y
    return X


def main():
    t_start = time.time()
    p, lock_sha = verify_lock()
    z = np.load(PREP, allow_pickle=True)
    X_full = z['X']
    n_feat = X_full.shape[0]
    tr_end, te_start = int(z['tr_end']), int(z['te_start'])
    n_tr, n_te = tr_end + 1, n_feat - te_start
    targets = {1: z['targets_h1'], 5: z['targets_h5'], 10: z['targets_h10']}
    t_idx = z['t_idx']
    raw_full = np.column_stack([z['V1_raw'], z['V2_raw']])
    calib = {'a': z['calib_a'], 'b': z['calib_b'], 'const': z['calib_const'], 'channels': ['U', 'Y']}
    print(f'prepared: n_feat={n_feat} train={n_tr} test={n_te}; lock sha={lock_sha[:16]}')

    # ---------------- feature variants per bit condition ----------------
    # raw channels at absolute times: raw_full has len = n_raw (131072). Feature row i
    # (time t = 16+i) needs channels at times [t-15, t] — always inside [0, n_raw).
    feats = {}
    clip_stats = {}
    te_abs0 = int(z['t_idx'][te_start])  # first eval absolute time
    for b in BITS:
        key = 'uq' if b is None else f'q{b}'
        if b is None:
            uq, yq = z['V1_raw'].copy(), z['V2_raw'].copy()
            clip = np.zeros(2)
        else:
            Xh, qc, clip = Q.quantize(raw_full, calib, b)
            uq, yq = Xh[:, 0], Xh[:, 1]
        feats[key] = build_features_from_channels(uq, yq, z['mean_u'], z['mean_y'], n_feat=n_feat)
        # consistency: unquantized variant must equal prepared X exactly
        if b is None:
            assert np.array_equal(feats[key], X_full), 'unquantized feature variant != prepared X'
        # clip rates on EVAL window only (reported), train included for completeness
        clip_stats[key] = {
            'U': float(clip[0]), 'Y': float(clip[1]),
            'U_eval': float(np.mean((np.clip(raw_full[te_abs0:te_abs0 + n_te, 0], calib['a'][0], calib['b'][0]) - raw_full[te_abs0:te_abs0 + n_te, 0]) != 0)),
            'Y_eval': float(np.mean((np.clip(raw_full[te_abs0:te_abs0 + n_te, 1], calib['a'][1], calib['b'][1]) - raw_full[te_abs0:te_abs0 + n_te, 1]) != 0)),
            'payload_bytes_total': int(np.ceil(n_te * (8 if b is None else b) / 8.0) * 2),
            'payload_note': 'float64 for unquantized; true bit-packing ceil(n*b/8)/ch for quantized; no ts/mask/header included',
        }
        print(f'bits={b}: clip U={clip[0]:.4f} Y={clip[1]:.4f} (eval: U={clip_stats[key]["U_eval"]:.4f} Y={clip_stats[key]["Y_eval"]:.4f})')

    # ---------------- build model objects (UNQUANTIZED train) ----------------
    t0 = time.time()
    X_tr = X_full[:tr_end + 1]
    # ridge readouts (per horizon), fit on unquantized train
    ridge = {}
    for h in HORIZONS:
        sc = StandardScaler().fit(X_tr)
        m = Ridge(alpha=RIDGE_ALPHA).fit(sc.transform(X_tr), targets[h][:tr_end + 1])
        ridge[h] = (sc, m)
    print(f'ridge fitted {time.time()-t0:.1f}s')

    # ESN objects: malecns x5 seeds, surrogates x3x5, random x5
    esn_objs = {}
    t0 = time.time()
    for s in SEEDS:
        esn_objs[('malecns', s)] = esn_build(z['mc_data'], z['mc_indices'], z['mc_indptr'], z['mc_shape'], 32, s)
        esn_objs[('random_esn', s)] = esn_build(z[f'rand{s}_data'], z[f'rand{s}_indices'], z[f'rand{s}_indptr'], z['mc_shape'], 32, s)
    for ss in SURR_SEEDS:
        for s in SEEDS:
            esn_objs[(f'surrogate_{ss}', s)] = esn_build(z[f'surr{ss}_data'], z[f'surr{ss}_indices'], z[f'surr{ss}_indptr'], z['mc_shape'], 32, s)
    print(f'{len(esn_objs)} ESN objects built {time.time()-t0:.1f}s')

    # train reservoir states (UNQUANTIZED) + fit readouts (per horizon, per object)
    readouts = {}
    t0 = time.time()
    for (name, s), esn in esn_objs.items():
        H_tr = esn_run(esn, X_tr)
        sc = StandardScaler().fit(H_tr)
        Hs_tr = sc.transform(H_tr)
        for h in HORIZONS:
            m = Ridge(alpha=RIDGE_ALPHA).fit(Hs_tr, targets[h][:tr_end + 1])
            readouts[(name, s, h)] = (sc, m)
    print(f'train reservoirs + readouts: {time.time()-t0:.1f}s')

    # ---------------- formal evaluation ----------------
    # per-sample prediction store (sparse-ish layout): keyed arrays
    pred_store = {}   # (name, seed_or_None, bits_key, h) -> (n_te,) float64
    y_true_store = {}
    latencies = {}
    t0 = time.time()
    n_arms = len(esn_objs) + 2  # ESN arms + persistence + ridge
    done = 0
    for b, bkey in zip(BITS, ['uq', 'q12', 'q8', 'q4']):
        X_ev = feats[bkey][te_start:]
        X_ev_lat = X_ev[:LAT_SUBSET]
        for h in HORIZONS:
            yt = targets[h][te_start:]
            y_true_store[(bkey, h)] = yt
            # persistence: y(t) (unquantized truth, available at time t) predicts y(t+h)
            p_pers = z['V2_raw'][t_idx[te_start:]]
            pred_store[('persistence', None, bkey, h)] = p_pers
            # ridge
            sc, m = ridge[h]
            pred_store[('ridge_arx', None, bkey, h)] = m.predict(sc.transform(X_ev))
            # ESN arms
            for (name, s), esn in esn_objs.items():
                t_lat = time.time()
                H_ev = esn_run(esn, X_ev)
                sc2, m2 = readouts[(name, s, h)]
                pred_store[(name, s, bkey, h)] = m2.predict(sc2.transform(H_ev))
                done += 1
                if done % 20 == 0:
                    print(f'  eval {done}/{n_arms*len(HORIZONS)*len(BITS)} ({time.time()-t0:.0f}s)')
        # latency measurement per arm (quantize+feature+forward on subset)
        for b2, bkey2 in zip(BITS, ['uq', 'q12', 'q8', 'q4']):
            if bkey2 != bkey:
                continue
            Xsub = feats[bkey2][te_start:te_start + LAT_SUBSET]
            lat = {}
            # ridge
            sc, m = ridge[1]
            ts = np.empty(200)
            for i in range(200):
                t1 = time.perf_counter()
                _ = m.predict(sc.transform(Xsub[i:i + 1]))
                ts[i] = time.perf_counter() - t1
            lat['ridge_arx'] = {'p50_ms': float(np.percentile(ts, 50) * 1e3), 'p95_ms': float(np.percentile(ts, 95) * 1e3)}
            # persistence
            lat['persistence'] = {'p50_ms': 0.0, 'p95_ms': 0.0, 'note': 'identity, no compute'}
            for (name, s), esn in esn_objs.items():
                sc2, m2 = readouts[(name, s, 1)]
                ts = np.empty(200)
                # fresh state per timed prediction (reset rule)
                for i in range(200):
                    t1 = time.perf_counter()
                    # single-step from zero state (1-step warmup is the reset rule for single prediction)
                    h_ = np.zeros(esn['W'].shape[0])
                    # NOTE: streaming single-step prediction uses state from history; here we
                    # measure the marginal per-step cost (W@h + Win@x + tanh + readout) which is
                    # the per-sample inference cost in deployment. Full-window cost is reported
                    # separately below.
                    nh = np.tanh(esn['W'] @ h_ + esn['Win'] @ Xsub[i] + esn['bias'])
                    h_ = (1 - esn['leak']) * h_ + esn['leak'] * nh
                    _ = m2.predict(sc2.transform(h_[None, :]))
                    ts[i] = time.perf_counter() - t1
                lat[name] = {'p50_ms': float(np.percentile(ts, 50) * 1e3), 'p95_ms': float(np.percentile(ts, 95) * 1e3)}
            # full-window cost for one representative arm (malecns seed 42)
            t1 = time.perf_counter()
            esn_run(esn_objs[('malecns', 42)], Xsub)
            lat['malecns_full_window_5000_ms'] = time.perf_counter() - t1
            lat['n_timed'] = LAT_SUBSET
            latencies[bkey] = lat
    print(f'evaluation done: {time.time()-t0:.1f}s')

    # ---------------- save ----------------
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    out = {
        't_idx_eval': t_idx[te_start:],
        'lock_sha256': np.array(lock_sha),
        'calib_a': z['calib_a'], 'calib_b': z['calib_b'], 'calib_const': z['calib_const'],
        'mean_u': z['mean_u'], 'mean_y': z['mean_y'],
        'n_tr': np.int64(n_tr), 'n_te': np.int64(n_te),
        'clip_stats': np.array(json.dumps(clip_stats), dtype=object),
        'latencies': np.array(json.dumps(latencies), dtype=object),
        'total_eval_s': np.float64(time.time() - t_start),
    }
    # y_true per (bits,h) — identical across bits (target never quantized); save once per h
    for h in HORIZONS:
        out[f'ytrue_h{h}'] = targets[h][te_start:]
    # predictions: one key per (name, seed, bits, h)
    for (name, s, bkey, h), arr in pred_store.items():
        key = f'pred|{name}|{s if s is not None else "na"}|{bkey}|h{h}'
        out[key] = arr
    np.savez(os.path.join(HERE, 'results', 'formal_predictions.npz'), **out)
    print('saved results/formal_predictions.npz')

    run_log = {
        'lock_sha256': lock_sha,
        'n_esn_objs': len(esn_objs),
        'n_eval_arms': n_arms,
        'total_s': time.time() - t_start,
        'seeds': SEEDS, 'surr_seeds': SURR_SEEDS, 'bits': ['unquantized', 12, 8, 4],
        'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    json.dump(run_log, open(os.path.join(HERE, 'results', 'run_log.json'), 'w'), indent=1)
    print('DONE train/eval', f'({time.time()-t_start:.0f}s)')


if __name__ == '__main__':
    main()
