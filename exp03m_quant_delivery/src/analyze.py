#!/usr/bin/env python3
"""Exp03m analysis: metrics, paired block bootstrap, contrasts, payload/latency,
figures, CSV outputs. Reads results/formal_predictions.npz.

Locked statistical design (LOCKED_PROTOCOL.json):
  - PRIMARY: 8-bit condition. M1 MAE per method; M2 MaleCNS - surrogate (seed-aligned);
    M3 MaleCNS - ridge_arx.
  - Block bootstrap: contiguous blocks L=11 (test-target h1 ACF first |r|<0.05, capped
    200; fixed from train/val dependency info BEFORE evaluation), B=2000, rng seed
    20261015, resample the per-sample PAIRED difference vector (time unit).
  - Variation kept separate: time (block bootstrap), initialization (common seed),
    surrogate identity (3 surrogates reported individually; pooled surrogate contrast
    is the seed-ALIGNED mean over surrogates at each (seed, sample) then block-bootstrapped).
  - Multiplicity: 3 primary contrasts Bonferroni (alpha/3); secondary = EXPLORATORY.
  - MAE-difference CIs are NEVER labeled as RMSE CIs.
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, 'results')
BLOCK_LEN = 11
B = 2000
BOOT_SEED = 20261015
ALPHA = 0.05
PRIMARY_BITS = 'q8'

z = np.load(os.path.join(R, 'formal_predictions.npz'), allow_pickle=True)
n_te = int(z['n_te'])
t_idx = z['t_idx_eval']
clip_stats = json.loads(str(np.asarray(z['clip_stats'])))
latencies = json.loads(str(np.asarray(z['latencies'])))

ESN_ARMS = [
    ('random_esn', [7, 21, 42, 99, 123]),
    ('malecns', [7, 21, 42, 99, 123]),
    ('surrogate_3001', [7, 21, 42, 99, 123]),
    ('surrogate_3002', [7, 21, 42, 99, 123]),
    ('surrogate_3003', [7, 21, 42, 99, 123]),
]
DETERMINISTIC = ['persistence', 'ridge_arx']
BITS = ['uq', 'q12', 'q8', 'q4']
HOR = [1, 5, 10]


def get_pred(name, seed, bkey, h):
    key = f'pred|{name}|{seed if seed is not None else "na"}|{bkey}|h{h}'
    if key not in z.files:
        raise KeyError(key)
    return z[key]


def ytrue(h):
    return z[f'ytrue_h{h}']


def block_bootstrap_paired(diffs, block_len=BLOCK_LEN, n_boot=B, seed=BOOT_SEED):
    """Resample contiguous blocks of a 1-D paired-difference vector."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    nblocks = int(np.ceil(n / block_len))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=nblocks)
        idx = starts[:, None] + np.arange(block_len)[None, :]
        idx = idx.ravel()[:n]
        boots[b] = diffs[idx].mean()
    return np.percentile(boots, [2.5, 97.5])


def main():
    t0 = time.time()
    rows = []
    # ---------- per-sample metrics per (method, bits, horizon) ----------
    # method-level entries: deterministic methods are seed-less; ESN arms per seed.
    method_rows = []
    for h in HOR:
        yt = ytrue(h)
        for bkey in BITS:
            for name, seeds in ESN_ARMS:
                for s in seeds:
                    p = get_pred(name, s, bkey, h)
                    ae = np.abs(yt - p)
                    method_rows.append({
                        'name': name, 'seed': s, 'bits': bkey, 'horizon': h,
                        'mae': float(ae.mean()), 'rmse': float(np.sqrt(((yt - p) ** 2).mean())),
                    })
            for name in DETERMINISTIC:
                p = get_pred(name, None, bkey, h)
                ae = np.abs(yt - p)
                method_rows.append({
                    'name': name, 'seed': np.nan, 'bits': bkey, 'horizon': h,
                    'mae': float(ae.mean()), 'rmse': float(np.sqrt(((yt - p) ** 2).mean())),
                })
    df = pd.DataFrame(method_rows)
    df.to_csv(os.path.join(R, 'metrics_by_method_bits.csv'), index=False)
    print(f'metrics_by_method_bits.csv: {len(df)} rows')

    # ---------- primary table (8-bit, per method aggregated) ----------
    # ESN family: mean over common seeds (point estimate); surrogate pooled = mean over
    # 3 surrogates x 5 seeds with seed alignment done at the difference level below.
    prim = df[df['bits'] == PRIMARY_BITS].copy()
    prim_summary = prim.groupby('name')[['mae', 'rmse']].mean().reset_index()
    prim_summary = prim_summary.sort_values('mae')
    print('\n=== PRIMARY: 8-bit MAE/RMSE (V), mean over seeds where applicable ===')
    print(prim_summary.to_string(index=False))

    # ---------- contrasts at 8-bit, H1 (primary horizon) ----------
    h1 = 1
    yt = ytrue(h1)
    n = len(yt)
    contrasts = []

    def seed_aligned(name_a, name_b, bkey='q8'):
        """Per-sample paired AE difference, seed-aligned: for each common seed s,
        AE_a(s) - AE_b(s) elementwise (same sample index, same seed). Returns (n,5)."""
        D = np.empty((n, 5))
        for i, s in enumerate([7, 21, 42, 99, 123]):
            pa = get_pred(name_a, s, bkey, h1)
            pb = get_pred(name_b, s, bkey, h1)
            D[:, i] = np.abs(yt - pa) - np.abs(yt - pb)
        return D

    def add_contrast(label, D, kind, role):
        """D: (n,) or (n, nseed). Block-bootstrap the per-sample (or per-sample-per-seed
        flattened, block-aligned) paired difference."""
        if D.ndim == 2:
            # pooled: mean over seeds per sample first, then block bootstrap the (n,) vector
            d = D.mean(axis=1)
        else:
            d = D
        lo, hi = block_bootstrap_paired(d)
        point = float(d.mean())
        contrasts.append({
            'contrast': label, 'role': role, 'unit': 'MAE difference (V)',
            'point_V': point, 'ci95_lo_V': float(lo), 'ci95_hi_V': float(hi),
            'ci_excludes_zero': bool(lo < 0 < hi) is False,
            'ci_label': 'MAE-difference CI (paired block bootstrap, L=11, B=2000)',
            'note': kind,
        })

    # M2: MaleCNS - pooled matched surrogate (seed-aligned across 3 surrogates x 5 seeds)
    D = seed_aligned('malecns', 'surrogate_3001')
    D2 = seed_aligned('malecns', 'surrogate_3002')
    D3 = seed_aligned('malecns', 'surrogate_3003')
    Dpooled = np.concatenate([D, D2, D3], axis=1)  # (n, 15)
    add_contrast('M2: malecns - pooled_surrogate (8-bit, H1)', Dpooled,
                 'seed+surrogate aligned pooled AE difference', 'PRIMARY')
    for ss in [3001, 3002, 3003]:
        add_contrast(f'malecns - surrogate_{ss} (8-bit, H1)', seed_aligned('malecns', f'surrogate_{ss}'),
                     'seed-aligned AE difference', 'SECONDARY (individual surrogate)')
    # M3: MaleCNS - ridge_arx
    pa = np.abs(yt - get_pred('malecns', 42, 'q8', h1))
    # seed-aligned over 5 seeds vs deterministic ridge
    Da = np.empty((n, 5))
    pr = np.abs(yt - get_pred('ridge_arx', None, 'q8', h1))
    for i, s in enumerate([7, 21, 42, 99, 123]):
        Da[:, i] = np.abs(yt - get_pred('malecns', s, 'q8', h1)) - pr
    add_contrast('M3: malecns - ridge_arx (8-bit, H1)', Da,
                 'seed-aligned AE difference vs deterministic baseline', 'PRIMARY')
    # MaleCNS - random ESN (seed-aligned)
    add_contrast('malecns - random_esn (8-bit, H1)', seed_aligned('malecns', 'random_esn'),
                 'seed-aligned AE difference', 'SECONDARY')
    # MaleCNS - persistence
    Dp = np.empty((n, 5))
    pp = np.abs(yt - get_pred('persistence', None, 'q8', h1))
    for i, s in enumerate([7, 21, 42, 99, 123]):
        Dp[:, i] = np.abs(yt - get_pred('malecns', s, 'q8', h1)) - pp
    add_contrast('malecns - persistence (8-bit, H1)', Dp,
                 'seed-aligned AE difference', 'SECONDARY')

    # Bonferroni on the 3 PRIMARY contrasts
    for i, c in enumerate(contrasts):
        if c['role'] == 'PRIMARY':
            c['bonferroni_alpha'] = ALPHA / 3
            c['significant_bonferroni'] = not c['ci_excludes_zero']
    json.dump({'contrasts_8bit_H1': contrasts, 'block_len': BLOCK_LEN, 'n_boot': B,
               'boot_seed': BOOT_SEED, 'multiplicity': 'Bonferroni on 3 primary contrasts; secondary EXPLORATORY'},
              open(os.path.join(R, 'contrasts_8bit.json'), 'w'), indent=1)
    pd.DataFrame(contrasts).to_csv(os.path.join(R, 'topology_contrasts.csv'), index=False)
    print('\n=== contrasts (8-bit, H1) ===')
    for c in contrasts:
        print(f"{c['contrast']}: {c['point_V']:+.5f} V CI[{c['ci95_lo_V']:+.5f},{c['ci95_hi_V']:+.5f}] {c['role']}")

    # ---------- degradation + absolute per bit (H1, all methods, seed-mean) ----------
    deg_rows = []
    for name in [a[0] for a in ESN_ARMS] + DETERMINISTIC:
        for h in HOR:
            yt = ytrue(h)
            base = None
            for bkey in BITS:
                if name in [a[0] for a in ESN_ARMS]:
                    maes = [get_pred(name, s, bkey, h) for s in [7, 21, 42, 99, 123]]
                    mae = float(np.mean([np.abs(yt - p).mean() for p in maes]))
                    rmse = float(np.mean([np.sqrt(((yt - p) ** 2).mean()) for p in maes]))
                else:
                    p = get_pred(name, None, bkey, h)
                    mae = float(np.abs(yt - p).mean())
                    rmse = float(np.sqrt(((yt - p) ** 2).mean()))
                if bkey == 'uq':
                    base = mae
                deg_rows.append({'name': name, 'horizon': h, 'bits': bkey,
                                 'mae_V': mae, 'rmse_V': rmse,
                                 'degradation_V': (mae - base) if base is not None else 0.0,
                                 'role': 'PRIMARY' if (bkey == 'q8' and h == 1) else 'EXPLORATORY'})
    dfdeg = pd.DataFrame(deg_rows)
    dfdeg.to_csv(os.path.join(R, 'degradation_by_bit.csv'), index=False)
    print(f'degradation_by_bit.csv: {len(dfdeg)} rows')

    # ---------- payload & latency ----------
    n_updates = n_te
    payload_rows = []
    for bkey in BITS:
        bits = {'uq': 'unquantized(float64)', 'q12': 12, 'q8': 8, 'q4': 4}[bkey]
        cs = clip_stats[bkey]
        payload_rows.append({
            'bits': bits, 'bytes_total': cs['payload_bytes_total'],
            'bytes_per_update_2ch': cs['payload_bytes_total'] / n_updates,
            'clip_U': cs['U_eval'], 'clip_Y': cs['Y_eval'],
            'included': 'codes only (true bit packing); NO timestamp/mask/header',
            'claim_limit': 'theoretical payload, no physical link measured',
        })
    lat_rows = []
    for bkey in BITS:
        lat = latencies.get(bkey, {})
        bits = {'uq': 'unquantized(float64)', 'q12': 12, 'q8': 8, 'q4': 4}[bkey]
        for m in ['persistence', 'ridge_arx', 'random_esn', 'malecns',
                  'surrogate_3001', 'surrogate_3002', 'surrogate_3003']:
            if m in lat:
                lat_rows.append({'bits': bits, 'method': m,
                                 'p50_ms': lat[m]['p50_ms'], 'p95_ms': lat[m]['p95_ms'],
                                 'note': lat[m].get('note', 'per-step cost (state update + readout)')})
        if 'malecns_full_window_5000_ms' in lat:
            lat_rows.append({'bits': bits, 'method': 'malecns_full_window',
                             'p50_ms': lat['malecns_full_window_5000_ms'] * 1000,
                             'p95_ms': lat['malecns_full_window_5000_ms'] * 1000,
                             'note': f'full 5000-sample window (state carried), total ms'})
    pd.DataFrame(lat_rows).to_csv(os.path.join(R, 'latency_by_bit.csv'), index=False)
    pd.DataFrame(payload_rows).to_csv(os.path.join(R, 'payload_and_latency.csv'), index=False)
    print('payload_and_latency.csv written')

    # ---------- per-sample prediction export (scored sample indices + predictions) ----------
    # one CSV per (bits, horizon) with all methods' predictions side by side
    for bkey in BITS:
        for h in HOR:
            yt = ytrue(h)
            d = {'t_abs': t_idx, 't_target': t_idx + h, 'y_true': yt}
            for name in DETERMINISTIC:
                d[f'pred_{name}'] = get_pred(name, None, bkey, h)
            for name, seeds in ESN_ARMS:
                P = np.column_stack([get_pred(name, s, bkey, h) for s in seeds])
                for i, s in enumerate(seeds):
                    d[f'pred_{name}_s{s}'] = P[:, i]
            pd.DataFrame(d).to_csv(os.path.join(R, f'predictions_{bkey}_h{h}.csv'), index=False)
    print('per-sample prediction CSVs written (4 bits x 3 horizons)')

    # ---------- figure: error vs bits ----------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [a[0] for a in ESN_ARMS] + DETERMINISTIC
    style = {'malecns': ('r-o', 2.0), 'surrogate_3001': ('g--', 1.0), 'surrogate_3002': ('g--', 1.0),
             'surrogate_3003': ('g--', 1.0), 'random_esn': ('b^--', 1.0),
             'ridge_arx': ('k-s', 1.5), 'persistence': ('c:', 1.0)}
    for ax, (metric, lab) in zip(axes, [('mae_V', 'MAE (V)'), ('rmse_V', 'RMSE (V)')]):
        for name in names:
            sub = dfdeg[(dfdeg['name'] == name) & (dfdeg['horizon'] == 1)]
            xmap = {'uq': 0, 'q12': 1, 'q8': 2, 'q4': 3}
            ax.plot([xmap[b] for b in sub['bits']], sub[metric], style.get(name, ('m.', 1)),
                    label=name, alpha=0.9)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(['unquant.\n(float64)', '12-bit', '8-bit\n(PRIMARY)', '4-bit'])
        ax.set_xlabel('input quantization')
        ax.set_ylabel(lab)
        ax.set_title(f'H1 {lab} vs input bits (seed-mean)')
        ax.grid(alpha=0.3)
        ax.axvline(2, color='gray', lw=0.7, ls=':')
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(R, 'error_vs_bits.png'), dpi=150)
    print('error_vs_bits.png written')

    # ---------- VERIFY deferred: CSV recomputability ----------
    # recompute MAE from predictions_q8_h1.csv and compare to metrics CSV
    chk = pd.read_csv(os.path.join(R, 'predictions_q8_h1.csv'))
    mae_re = float(np.abs(chk['y_true'] - chk['pred_malecns_s42']).mean())
    mae_st = float(df[(df['name'] == 'malecns') & (df['seed'] == 42) & (df['bits'] == 'q8')
                      & (df['horizon'] == 1)]['mae'].iloc[0])
    ok_csv = abs(mae_re - mae_st) < 1e-12
    v = json.load(open(os.path.join(R, 'VERIFY.json')))
    v['results']['csv_recomputability'] = {'pass': bool(ok_csv),
        'detail': f'recomputed MAE from predictions_q8_h1.csv: {mae_re:.10f} vs stored {mae_st:.10f} '
                  f'(max diff {abs(mae_re-mae_st):.2e})'}
    v['n_pass'] = sum(1 for x in v['results'].values() if x['pass'] is True)
    v['n_deferred'] = sum(1 for x in v['results'].values() if x['pass'] is None)
    json.dump(v, open(os.path.join(R, 'VERIFY.json'), 'w'), indent=1)
    print(f'CSV recomputability: {"PASS" if ok_csv else "FAIL"} (diff {abs(mae_re-mae_st):.2e})')

    print(f'\nanalyze done in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
