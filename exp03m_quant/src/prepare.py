#!/usr/bin/env python3
"""Exp03m prepare: data + features + matrices + surrogates + calib → prepared.npz

Run BEFORE lock (to produce artifacts hashed into LOCKED_PROTOCOL.json).
All preprocessing is TRAIN-only:
  - mean removal from train segment only
  - quantizer ranges from train raw channels only
  - ESN readouts are fitted later in train.py on train only
"""
import os, sys, json, time, hashlib
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'src'))
from quant import calibrate
from surrogates import community_degree_swap_control, structural_audit

# ---- locked config (mirrors LOCKED_PROTOCOL.json) ----
FS = 610.35
HORIZONS = [1, 5, 10]
P_MEM = Q_MEM = 16
ESN_NODES = 2048
ESN_RHO = 0.9
ESN_LEAK = 0.5
ESN_INPUT_SCALE = 0.5
RIDGE_ALPHA = 1.0
SEEDS = [7, 21, 42, 99, 123]
SURR_SEEDS = [3001, 3002, 3003]
TRAIN_FRAC, VAL_FRAC = 0.75, 0.125
DATA_NPZ = '/tmp/exp03k/data/silverbox_snls.npz'
MALE_NPZ = '/tmp/exp03k/data/malecns_top2048.npz'
LAB_NPZ = '/tmp/exp03k/data/community_labels.npy'
DATA_SHA = 'dadc6775c925440c75496e9009ae75aa1753c1be3b179dead108cd1c921c25f9'
MALE_SHA = 'd1feaeb8b3753623fdba8a42c9a0267fc64dbeaffa6582c1234fb3ecf375f9d9'
LAB_SHA = 'c67144ee11889298598d068a3d49a3a3a3284ac8bccc4a077c1a74cd0fb33cac'


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_features(V1, V2, p=P_MEM, q=Q_MEM):
    """Row i ↔ time t = start+i; feature [u(t)..u(t-p+1), y(t)..y(t-q+1)] (PAST only).
    Targets: y(t+h). Vectorized. V1/V2 are mean-removed (train mean)."""
    n = len(V1)
    start = max(p, q)
    h_max = max(HORIZONS)
    n_out = n - start - h_max
    X = np.zeros((n_out, p + q), dtype=np.float64)
    for k in range(p):
        X[:, k] = V1[start - k:start - k + n_out]
    for k in range(q):
        X[:, p + k] = V2[start - k:start - k + n_out]
    t_idx = np.arange(start, start + n_out)
    targets = {h: V2[start + h:start + h + n_out] for h in HORIZONS}
    return X, targets, t_idx


def random_esn_matrix(n, nnz, seed):
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, n, size=nnz)
    cols = rng.integers(0, n, size=nnz)
    m = rows != cols
    rows, cols = rows[m], cols[m]
    data = rng.normal(0, 1, size=len(rows))
    W = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    W.sum_duplicates()
    return W


def esn_matrix_stats(W):
    return {'nnz': int(W.nnz), 'n': int(W.shape[0])}


def main():
    t0 = time.time()
    # ---- verify source hashes ----
    assert sha256_file(DATA_NPZ) == DATA_SHA, 'DATA_SHA mismatch'
    assert sha256_file(MALE_NPZ) == MALE_SHA, 'MALE_SHA mismatch'
    assert sha256_file(LAB_NPZ) == LAB_SHA, 'LAB_SHA mismatch'
    print('source hashes verified')

    z = np.load(DATA_NPZ)
    V1_raw = z['V1'].astype(np.float64)
    V2_raw = z['V2'].astype(np.float64)
    n = len(V1_raw)
    assert n == 131072
    print(f'data n={n}, {n/FS:.3f} s')

    # ---- train-only mean removal (train RAW segment = first TRAIN_FRAC of raw) ----
    tr_raw_end = int(n * TRAIN_FRAC)
    m_u = float(V1_raw[:tr_raw_end].mean())
    m_y = float(V2_raw[:tr_raw_end].mean())
    V1 = V1_raw - m_u
    V2 = V2_raw - m_y
    print(f'train-only means: u={m_u:.8f} V, y={m_y:.8f} V')

    # ---- features (row i ↔ t = start+i) ----
    X, targets, t_idx = make_features(V1, V2)
    n_feat = X.shape[0]
    print(f'features: {n_feat} rows, {X.shape[1]} cols; start={max(P_MEM, Q_MEM)}')

    # ---- target-time isolated split (v3 scheme: buffer = max_h - 1) ----
    start = max(P_MEM, Q_MEM)
    max_h = max(HORIZONS)
    buffer = max_h - 1
    tr_end = int(n_feat * TRAIN_FRAC) - buffer
    va_end = int(n_feat * (TRAIN_FRAC + VAL_FRAC)) - buffer
    te_start = int(n_feat * (TRAIN_FRAC + VAL_FRAC)) + buffer
    # verify no target overlap
    last_tr_target = start + tr_end + max_h
    first_va_target = start + (tr_end + buffer + 1) + 1
    last_va_target = start + va_end + max_h
    first_te_target = start + te_start + 1
    assert last_tr_target < first_va_target, 'train/val target overlap'
    assert last_va_target < first_te_target, 'val/test target overlap'
    n_tr, n_va, n_te = tr_end + 1, va_end - (tr_end + buffer + 1) + 1, n_feat - te_start
    print(f'split: train={n_tr} (rows 0..{tr_end}), val={n_va} (rows {tr_end+buffer+1}..{va_end}), '
          f'test={n_te} (rows {te_start}..{n_feat-1})')
    print(f'  train targets t∈[{start+1},{last_tr_target}], val t∈[{first_va_target},{last_va_target}], '
          f'test t∈[{first_te_target},{start+n_feat-1+max_h}]')

    # ---- raw channel series for quantizer (full series; calib from train rows) ----
    # raw channel values at feature time t = start+i: u(t) = V1_raw[start+i], y(t) = V2_raw[start+i]
    raw = np.column_stack([V1_raw[start:start + n_feat], V2_raw[start:start + n_feat]])
    calib = calibrate(raw[:tr_end + 1], ['U', 'Y'])
    print('calib ranges:', dict(zip(['U', 'Y'],
          [(round(a, 6), round(b, 6)) for a, b in zip(calib['a'], calib['b'])])),
          'const:', calib['const'].tolist())

    # ---- MaleCNS + surrogates + random ESN ----
    mz = np.load(MALE_NPZ, allow_pickle=True)
    W_mc = sp.csr_matrix((mz['data'], mz['indices'], mz['indptr']),
                          shape=tuple(mz['shape'].tolist()))
    labels = np.load(LAB_NPZ, allow_pickle=True)
    print(f'MaleCNS: {W_mc.shape}, nnz={W_mc.nnz}')

    surr_stats = {}
    W_surr = {}
    for s in SURR_SEEDS:
        C, acc = community_degree_swap_control(W_mc, labels, seed=s, swap_factor=3.0,
                                               strength_match=True)
        st = structural_audit(W_mc, C, labels)
        surr_stats[s] = {**st, 'accepted_swaps': int(acc)}
        W_surr[s] = C
        print(f'surrogate seed={s}: nnz={C.nnz} block_l1={st["community_block_edge_l1_fraction"]:.2e} '
              f'out_str_rel={st["out_strength_mean_relative_error"]:.2e} '
              f'in_str_rel={st["in_strength_mean_relative_error"]:.2e} swaps={acc}')

    W_rand = {}
    for s in SEEDS:
        W_rand[s] = random_esn_matrix(ESN_NODES, W_mc.nnz, s)
        print(f'random ESN seed={s}: nnz={W_rand[s].nnz}')

    # ---- save ----
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    out = {
        'V1_raw': V1_raw, 'V2_raw': V2_raw, 'mean_u': np.array(m_u), 'mean_y': np.array(m_y),
        'X': X, 't_idx': t_idx,
        'targets_h1': targets[1], 'targets_h5': targets[5], 'targets_h10': targets[10],
        'raw_u': raw[:, 0], 'raw_y': raw[:, 1],
        'calib_a': calib['a'], 'calib_b': calib['b'], 'calib_const': calib['const'],
        'tr_end': np.int64(tr_end), 'va_end': np.int64(va_end),
        'te_start': np.int64(te_start), 'buffer': np.int64(buffer),
        'split': np.array([n_tr, n_va, n_te]),
        'mc_data': W_mc.data, 'mc_indices': W_mc.indices, 'mc_indptr': W_mc.indptr,
        'mc_shape': np.array(W_mc.shape),
        'lab': labels,
        'surr_seeds': np.array(SURR_SEEDS),
    }
    for s in SURR_SEEDS:
        C = W_surr[s]
        out[f'surr{s}_data'] = C.data
        out[f'surr{s}_indices'] = C.indices
        out[f'surr{s}_indptr'] = C.indptr
    for s in SEEDS:
        R = W_rand[s]
        out[f'rand{s}_data'] = R.data
        out[f'rand{s}_indices'] = R.indices
        out[f'rand{s}_indptr'] = R.indptr
    out['surr_stats'] = np.array(json.dumps(surr_stats), dtype=object)
    np.savez(os.path.join(HERE, 'results', 'prepared.npz'), **out)
    print(f'prepared.npz saved in {time.time()-t0:.1f}s')

    # matrix hashes for the protocol
    def csr_sha(W):
        h = hashlib.sha256()
        for a in (W.data.tobytes(), W.indices.tobytes(), W.indptr.tobytes(),
                  str(W.shape).encode()):
            h.update(a)
        return h.hexdigest()
    mats = {'malecns': csr_sha(W_mc)}
    for s in SURR_SEEDS:
        mats[f'surrogate_{s}'] = csr_sha(W_surr[s])
    for s in SEEDS:
        mats[f'random_{s}'] = csr_sha(W_rand[s])
    print(json.dumps(mats, indent=1))
    json.dump({'matrix_hashes': mats, 'surr_stats': surr_stats},
              open(os.path.join(HERE, 'results', 'matrix_audit.json'), 'w'), indent=1)
    print('DONE prepare')


if __name__ == '__main__':
    main()
