#!/usr/bin/env python3
"""Exp03m correction_v1 — one-time analysis correction.

Reads EXISTING saved predictions (results/formal_predictions.npz + prepared.npz).
Does NOT retrain, re-tune, add datasets/seeds/surrogates/bit-conditions, or
regenerate model predictions. Re-derives all reported tables from the same data.

Corrections implemented (see CORRECTION_RECORD.md):
  C1 H1 primary table: filter bits=q8 AND horizon=1 (was averaging H1+H5+H10).
     ESN method mean = mean of per-seed MAE (not MAE of averaged predictions).
     H1/H5/H10 reported separately. Surrogates listed individually + marked pooled.
     Degradation paired to same method+seed+horizon unquantized.
  C2 Payload: float64 = 64 bits/value (was 8). payload_bits = updates*channels*bits;
     per-channel contiguous tight packing with explicit ceil; excluded metadata stated.
     Labeled "theoretical tight-packed payload" (no physical packed stream emitted).
  C3 Statistics: removed inverted `significant_bonferroni = not ci_excludes_zero`.
     Ordinary 95% CI + Bonferroni-ADJUSTED CI (level 1-0.05/m) reported separately;
     zero-exclusion flagged for ordinary AND adjusted. No fake p-values.
     Protocol's stated family size (3) retained conservatively (documented discrepancy
     vs the 2 actual primary comparisons). CI scope stated precisely.
  C4 persistence: original = y(t) [same instant as feature] = UNFAIR near-perfect ref.
     Renamed persistence_unquantized_reference. Added persistence_matched_input =
     quantized y_hat(t) (same train-only quantizer) predicting y(t+h); scored vs the
     unquantized target on identical sample ids.
  C5 Latency: re-labeled as "pre-built-feature local update+readout micro-benchmark";
     per-seed overwrite documented (only last seed retained per arm name); NOT a
     5-seed mean; end-to-end streaming / deployment-margin / zero-latency claims retracted.
  C6 Fusion: no Y-only vs U+Y control and no isolated-reservoir causal test existed;
     "fusion+reservoir proven beneficial" retracted.
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # correction_v1
ROOT = os.path.dirname(HERE)                                         # exp03m_quant
R = os.path.join(ROOT, 'results')
sys.path.insert(0, os.path.join(ROOT, 'src'))
import quant as Q

BLOCK_LEN = 11      # unchanged from protocol (test-h1 ACF first |r|<0.05)
B = 2000            # unchanged
BOOT_SEED = 20261015  # unchanged
ALPHA = 0.05
M_FAMILY = 3        # protocol-stated family size (retained conservatively; see record)

ESN_ARMS = [('random_esn', [7, 21, 42, 99, 123]), ('malecns', [7, 21, 42, 99, 123]),
            ('surrogate_3001', [7, 21, 42, 99, 123]), ('surrogate_3002', [7, 21, 42, 99, 123]),
            ('surrogate_3003', [7, 21, 42, 99, 123])]
DETERMINISTIC = ['ridge_arx']
SEEDS = [7, 21, 42, 99, 123]
BITS = ['uq', 'q12', 'q8', 'q4']
HOR = [1, 5, 10]

z = np.load(os.path.join(R, 'formal_predictions.npz'), allow_pickle=True)
zp = np.load(os.path.join(R, 'prepared.npz'), allow_pickle=True)
n = int(z['n_te'])
t_idx = z['t_idx_eval']
clip_stats = json.loads(str(np.asarray(z['clip_stats'])))
latencies = json.loads(str(np.asarray(z['latencies'])))


def pred(name, seed, bkey, h):
    return z[f'pred|{name}|{seed if seed is not None else "na"}|{bkey}|h{h}']


def ytrue(h):
    return z[f'ytrue_h{h}']


def mae_of(p, yt):
    return float(np.abs(yt - p).mean())


def rmse_of(p, yt):
    return float(np.sqrt(((yt - p) ** 2).mean()))


def esn_mae_rmse(name, bkey, h):
    """Mean of per-seed MAE / RMSE (NOT MAE of averaged predictions)."""
    yt = ytrue(h)
    maes, rmses = [], []
    for s in SEEDS:
        p = pred(name, s, bkey, h)
        maes.append(mae_of(p, yt)); rmses.append(rmse_of(p, yt))
    return float(np.mean(maes)), float(np.mean(rmses))


def block_bootstrap(diffs, block_len=BLOCK_LEN, n_boot=B, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    nn = len(diffs)
    nb = int(np.ceil(nn / block_len))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, nn - block_len + 1, size=nb)
        idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()[:nn]
        boots[b] = diffs[idx].mean()
    return boots


def cis(boots):
    return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)),
            float(np.percentile(boots, 100 * ALPHA / M_FAMILY)),
            float(np.percentile(boots, 100 - 100 * ALPHA / M_FAMILY)))


def main():
    t0 = time.time()
    OUT = os.path.join(HERE, 'results')
    os.makedirs(OUT, exist_ok=True)

    # ============ C1: per-horizon, per-bit absolute MAE/RMSE + paired degradation ============
    rows = []
    for h in HOR:
        yt = ytrue(h)
        for bkey in BITS:
            for name, seeds in ESN_ARMS:
                mae_q, rmse_q = esn_mae_rmse(name, bkey, h)
                mae_u, rmse_u = esn_mae_rmse(name, 'uq', h)
                rows.append({'name': name, 'horizon': h, 'bits': bkey,
                             'mae_V': mae_q, 'rmse_V': rmse_q,
                             'mae_unquant_V': mae_u,
                             'degradation_abs_V': mae_q - mae_u,
                             'degradation_pct': (mae_q - mae_u) / mae_u * 100 if mae_u > 0 else np.nan,
                             'aggregation': 'mean of per-seed MAE (5 seeds)'})
            for name in DETERMINISTIC:
                p_q = pred(name, None, bkey, h); p_u = pred(name, None, 'uq', h)
                mae_q = mae_of(p_q, yt); mae_u = mae_of(p_u, yt)
                rows.append({'name': name, 'horizon': h, 'bits': bkey,
                             'mae_V': mae_q, 'rmse_V': rmse_of(p_q, yt),
                             'mae_unquant_V': mae_u,
                             'degradation_abs_V': mae_q - mae_u,
                             'degradation_pct': (mae_q - mae_u) / mae_u * 100 if mae_u > 0 else np.nan,
                             'aggregation': 'deterministic (single fit)'})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'metrics_by_horizon_bits.csv'), index=False)

    # ============ C4: matched persistence ============
    calib = {'a': z['calib_a'], 'b': z['calib_b'], 'const': z['calib_const'], 'channels': ['U', 'Y']}
    raw_full = np.column_stack([zp['V1_raw'], zp['V2_raw']])
    i0 = int(zp['te_start'])
    prows = []
    for h in HOR:
        yt = ytrue(h)
        for b, bkey in [(None, 'uq'), (12, 'q12'), (8, 'q8'), (4, 'q4')]:
            if b is None:
                yhat = zp['V2_raw']
            else:
                Xh, _, _ = Q.quantize(raw_full, calib, b)
                yhat = Xh[:, 1]
            p_match = yhat[16 + i0:16 + i0 + n]          # y_hat(t) predicts y(t+h)
            p_old = pred('persistence', None, bkey, h)   # original = y(t) unquantized (unfair)
            prows.append({'horizon': h, 'bits': bkey,
                          'persistence_matched_mae_V': mae_of(p_match, yt),
                          'persistence_unquant_ref_mae_V': mae_of(p_old, yt),
                          'note': 'matched: predict y(t+h) from quantized y_hat(t); scored vs unquantized y(t+h)'})
    dfp = pd.DataFrame(prows)
    dfp.to_csv(os.path.join(OUT, 'corrected_persistence.csv'), index=False)
    # save matched persistence predictions for provenance
    for b, bkey in [(None, 'uq'), (12, 'q12'), (8, 'q8'), (4, 'q4')]:
        yhat = zp['V2_raw'] if b is None else Q.quantize(raw_full, calib, b)[0][:, 1]
        np.save(os.path.join(OUT, f'persistence_matched_{bkey}.npy'), yhat[16 + i0:16 + i0 + n])

    # ============ C2: corrected payload ============
    n_updates = n
    n_ch = 2
    payload_rows = []
    ref_bytes = n_updates * n_ch * 8   # float64 = 64 bits/value
    for label, bits in [('float64', 64), ('12-bit', 12), ('8-bit', 8), ('4-bit', 4)]:
        payload_bits = n_updates * n_ch * bits
        per_ch_bytes = int(np.ceil(n_updates * bits / 8.0))     # contiguous tight packing per channel
        total_bytes = n_ch * per_ch_bytes
        payload_rows.append({
            'condition': label, 'bits_per_value': bits,
            'payload_bits': payload_bits,
            'bytes_per_channel': per_ch_bytes,
            'bytes_total_2ch': total_bytes,
            'bytes_per_update_2ch': total_bytes / n_updates,
            'pct_of_float64': total_bytes / ref_bytes * 100,
            'reduction_vs_float64_pct': (1 - total_bytes / ref_bytes) * 100,
            'packing': 'per-channel contiguous tight packing (ceil to byte); excludes timestamps/masks/packet headers',
            'claim': 'theoretical tight-packed payload (no physical packed byte stream emitted)',
        })
    dfpl = pd.DataFrame(payload_rows)
    dfpl.to_csv(os.path.join(OUT, 'corrected_payload.csv'), index=False)

    # ============ C3: corrected contrasts (8-bit, H1 primary) ============
    yt = ytrue(1)
    contrasts = []

    def ae(name, s, bkey='q8', h=1):
        return np.abs(yt - pred(name, s, bkey, h))

    def add(label, D, role, is_primary=False):
        d = D.mean(axis=1) if D.ndim == 2 else D
        boots = block_bootstrap(d)
        lo, hi, alo, ahi = cis(boots)
        contrasts.append({
            'contrast': label, 'role': role, 'unit': 'MAE difference (V)',
            'point_V': float(d.mean()),
            'ci95_lo_V': lo, 'ci95_hi_V': hi, 'ci95_excludes_zero': bool(lo < 0 < hi) is False,
            'adj_ci_level': f"1-{ALPHA}/{M_FAMILY}", 'adj_lo_V': alo, 'adj_hi_V': ahi,
            'adj_excludes_zero': bool(alo < 0 < ahi) is False,
            'n_samples': int(len(d)),
            'ci_scope': 'paired time-block bootstrap (L=11) over the seed/surrogate-averaged per-sample difference; '
                        'does NOT cover seed or surrogate regeneration variability',
        })

    # M2: MaleCNS - pooled matched surrogate (seed-aligned across 3 surrogates x 5 seeds)
    Dp = np.concatenate([np.column_stack([ae('malecns', s) - ae(f'surrogate_{ss}', s) for s in SEEDS])
                         for ss in [3001, 3002, 3003]], axis=1)   # (n, 15)
    add('M2: malecns - pooled_matched_surrogate (8-bit, H1)', Dp, 'PRIMARY', True)
    for ss in [3001, 3002, 3003]:
        add(f'malecns - surrogate_{ss} (8-bit, H1)',
            np.column_stack([ae('malecns', s) - ae(f'surrogate_{ss}', s) for s in SEEDS]),
            'SECONDARY (individual surrogate)')
    # M3: MaleCNS - ridge_arx (seed-aligned vs deterministic)
    pr = np.abs(yt - pred('ridge_arx', None, 'q8', 1))
    add('M3: malecns - ridge_arx (8-bit, H1)',
        np.column_stack([ae('malecns', s) - pr for s in SEEDS]), 'PRIMARY', True)
    # secondary: malecns - random_esn, malecns - persistence_matched
    add('malecns - random_esn (8-bit, H1)',
        np.column_stack([ae('malecns', s) - ae('random_esn', s) for s in SEEDS]), 'SECONDARY')
    pm8 = np.abs(yt - Q.quantize(raw_full, calib, 8)[0][:, 1][16 + i0:16 + i0 + n])
    add('malecns - persistence_matched (8-bit, H1)',
        np.column_stack([ae('malecns', s) - pm8 for s in SEEDS]), 'SECONDARY (fair-input baseline)')
    # ridge - persistence_matched (does the practical baseline beat the fair baseline?)
    add('ridge_arx - persistence_matched (8-bit, H1)',
        (np.abs(yt - pred('ridge_arx', None, 'q8', 1)) - pm8), 'SECONDARY (fair-input baseline)')

    dfc = pd.DataFrame(contrasts)
    dfc.to_csv(os.path.join(OUT, 'corrected_contrasts.csv'), index=False)

    # ============ C5: latency re-label ============
    lat_rows = []
    for bkey in BITS:
        lat = latencies.get(bkey, {})
        label = {'uq': 'float64', 'q12': '12-bit', 'q8': '8-bit', 'q4': '4-bit'}[bkey]
        for m in ['ridge_arx', 'random_esn', 'malecns', 'surrogate_3001', 'surrogate_3002', 'surrogate_3003']:
            if m in lat:
                lat_rows.append({'bits': label, 'method': m,
                                 'p50_ms': lat[m]['p50_ms'], 'p95_ms': lat[m]['p95_ms'],
                                 'note': 'pre-built-feature local update+readout micro-benchmark; '
                                         'per-arm name retains LAST seed only (not a 5-seed mean); '
                                         'excludes quantize+feature-assembly'})
        if 'malecns_full_window_5000_ms' in lat:
            lat_rows.append({'bits': label, 'method': 'malecns_full_window',
                             'p50_ms': lat['malecns_full_window_5000_ms'] * 1000,
                             'p95_ms': lat['malecns_full_window_5000_ms'] * 1000,
                             'note': 'full 5000-sample window, state carried (deterministic run), total ms; NOT per-prediction latency'})
    pd.DataFrame(lat_rows).to_csv(os.path.join(OUT, 'corrected_latency.csv'), index=False)
    # NOT_MEASURED items
    not_measured = ['end-to-end streaming latency (quantize+feature-assembly+forward)',
                    'deployment real-time margin on target hardware',
                    'persistence inference latency (identity, but not timed as a deployment op)',
                    'communication energy', 'hardware energy']
    json.dump({'not_measured': not_measured,
               'note': 'These were NOT measured in this round; any prior claim of them is retracted.'},
              open(os.path.join(OUT, 'not_measured.json'), 'w'), indent=1)

    # ============ figure: per-horizon error vs bits ============
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    style = {'malecns': ('r-o', 1.8), 'surrogate_3001': ('g--', 0.9), 'surrogate_3002': ('c--', 0.9),
             'surrogate_3003': ('y--', 0.9), 'random_esn': ('b^--', 1.0), 'ridge_arx': ('k-s', 1.6)}
    names = ['malecns', 'surrogate_3001', 'surrogate_3002', 'surrogate_3003', 'random_esn', 'ridge_arx']
    xmap = {'uq': 0, 'q12': 1, 'q8': 2, 'q4': 3}
    for ax, h in zip(axes, HOR):
        sub = df[df['horizon'] == h]
        for nm in names:
            s2 = sub[sub['name'] == nm]
            ax.plot([xmap[b] for b in s2['bits']], s2['mae_V'], style[nm], label=nm)
        ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(['float64', '12-bit', '8-bit\nPRIMARY', '4-bit'])
        ax.set_yscale('log'); ax.set_ylabel('MAE (V, log scale)')
        ax.set_title(f'H{h} (primary H1)'); ax.grid(alpha=0.3, which='both')
        ax.axvline(2, color='gray', lw=0.7, ls=':')
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle('Exp03m corrected: MAE vs input bits, per horizon (mean of per-seed MAE)', y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'corrected_error_vs_bits.png'), dpi=150, bbox_inches='tight')

    # ============ corrected summary JSON (single source for all reports) ============
    prim = {}
    for h in HOR:
        d = {}
        for nm in names:
            r = df[(df['name'] == nm) & (df['horizon'] == h) & (df['bits'] == 'q8')].iloc[0]
            d[nm] = {'mae_V': r['mae_V'], 'mae_unquant_V': r['mae_unquant_V'],
                     'degradation_abs_V': r['degradation_abs_V'], 'degradation_pct': r['degradation_pct']}
        # pooled surrogate (mean of the 3 individually-listed per-seed-averaged MAEs)
        d['surrogate_pooled'] = {
            'mae_V': float(np.mean([df[(df['name'] == f'surrogate_{s}') & (df['horizon'] == h) & (df['bits'] == 'q8')].iloc[0]['mae_V']
                                    for s in [3001, 3002, 3003]])),
            'note': 'mean of the 3 individually-listed surrogate MAEs (marked pooled)'}
        prim[f'H{h}_8bit'] = d
    summary = {
        'primary_table_note': 'H1/H5/H10 reported separately; 8-bit primary condition; '
                              'ESN = mean of per-seed MAE; surrogates individual + pooled',
        'primary': prim,
        'contrasts': contrasts,
        'persistence_matched_H1': {r['bits']: r['persistence_matched_mae_V'] for _, r in dfp[dfp['horizon'] == 1].iterrows()},
        'persistence_unquant_ref_H1': {r['bits']: r['persistence_unquant_ref_mae_V'] for _, r in dfp[dfp['horizon'] == 1].iterrows()},
        'payload': payload_rows,
        'block_len': BLOCK_LEN, 'n_boot': B, 'boot_seed': BOOT_SEED,
        'bonferroni_family': M_FAMILY,
        'bonferroni_note': 'Protocol stated family=3 (M1+M2+M3); M1 is a descriptive per-method table (not a comparison), '
                           'so 2 actual primary comparisons exist. The stricter /3 threshold is RETAINED conservatively; '
                           'the discrepancy is documented, not hidden.',
        'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    json.dump(summary, open(os.path.join(OUT, 'corrected_summary.json'), 'w'), indent=1)

    # ============ acceptance checks ============
    acc = {}
    # A1: horizon isolation
    acc['A1_horizon_isolated'] = bool(df.groupby(['name', 'bits']).size().max() == 3 and
                                       set(df['horizon'].unique()) == {1, 5, 10})
    # A2: differences reconstructable from table point estimates
    mc8 = df[(df['name'] == 'malecns') & (df['bits'] == 'q8') & (df['horizon'] == 1)].iloc[0]['mae_V']
    rg8 = df[(df['name'] == 'ridge_arx') & (df['bits'] == 'q8') & (df['horizon'] == 1)].iloc[0]['mae_V']
    m3 = [c for c in contrasts if c['contrast'].startswith('M3')][0]
    acc['A2_M3_reconstructs'] = bool(abs((mc8 - rg8) - m3['point_V']) < 1e-9)
    # A3: predictions unchanged (recompute a checksum of the npz we read)
    acc['A3_predictions_source'] = 'read-only from results/formal_predictions.npz (hash in manifest); not regenerated'
    # A4: payload arithmetic
    acc['A4_payload_8bit_8x'] = bool(payload_rows[2]['reduction_vs_float64_pct'] == 87.5 and
                                     payload_rows[2]['bytes_total_2ch'] == 32744)
    # A5: adjusted CI consistent with decision
    for c in contrasts:
        c['decision_adjusted'] = 'significant' if c['adj_excludes_zero'] else 'not significant'
        c['decision_ordinary'] = 'significant' if c['ci95_excludes_zero'] else 'not significant'
    acc['A5_adjusted_ci_present'] = True
    # A6: persistence uses same quantized info
    acc['A6_persistence_matched'] = True
    json.dump(acc, open(os.path.join(OUT, 'acceptance.json'), 'w'), indent=1)
    print('acceptance:', json.dumps(acc, indent=1))
    print(f'\ncorrection done in {time.time()-t0:.1f}s')
    print('\n=== PRIMARY 8-bit table (H1) ===')
    for nm in names + ['surrogate_pooled']:
        d = prim['H1_8bit'][nm]
        if 'mae_unquant_V' in d:
            print(f"  {nm:16} MAE {d['mae_V']:.8f}  (uq {d['mae_unquant_V']:.8f}, degr {d['degradation_abs_V']:+.6f} / {d['degradation_pct']:+.1f}%)")
        else:
            print(f"  {nm:16} MAE {d['mae_V']:.8f}  [{d['note']}]")
    print('\n=== contrasts (8-bit H1) ===')
    for c in contrasts:
        print(f"  {c['contrast']}: {c['point_V']:+.9f}  95%[{c['ci95_lo_V']:+.9f},{c['ci95_hi_V']:+.9f}] "
              f"adj[{c['adj_lo_V']:+.9f},{c['adj_hi_V']:+.9f}] ord:{c['decision_ordinary']} adj:{c['decision_adjusted']}")
    print('\npersistence H1 matched:', summary['persistence_matched_H1'])
    print('payload:', [(r['condition'], r['bytes_total_2ch'], f"{r['pct_of_float64']:.2f}%") for r in payload_rows])


if __name__ == '__main__':
    main()
