#!/usr/bin/env python3
"""LAYER-1 reproduction: recompute paper metrics, CIs, tables from SAVED per-seed results.

Source of truth = the saved result.json rows (per-seed baseline/treatment metric values)
in the v4 evidence_core / canonical Exp03d results. We do NOT retrain here.
Outputs: results/layer1_*.json, tables/*.csv
"""
import os, sys, json, numpy as np
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE,'results'),exist_ok=True); os.makedirs(os.path.join(HERE,'tables'),exist_ok=True)
rng=np.random.default_rng(42)

def boot_ci(d, n=10000, rng=rng):
    b=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(n)])
    return [float(np.percentile(b,2.5)), float(np.percentile(b,97.5))]

def load_rows(p):
    r=json.load(open(p))
    rows=r['rows']
    base=np.array([x['baseline']['metric_value'] for x in rows])
    treat=np.array([x['treatment']['metric_value'] for x in rows])
    d=base-treat
    seeds=[x['seed'] for x in rows]
    return r, base, treat, d, seeds

out={}
for k in ['N039','N040']:
    r,base,treat,d,seeds=load_rows(os.path.join(HERE,'evidence',k,'result.json'))
    lo,hi=boot_ci(d)
    rec={
      'task': r['benchmark']['name'], 'params': r['benchmark'].get('params'),
      'baseline_kind': r['baseline']['kind'],
      'n_seeds': len(seeds), 'seed_range': [min(seeds),max(seeds)],
      # recomputed from saved per-seed values (independent of the file's own summary)
      'benefit_delta_mean_recomputed': float(d.mean()),
      'benefit_delta_mean_stored': r['summary'].get('benefit_delta_mean'),
      'benefit_delta_mean_match': bool(np.isclose(d.mean(), r['summary'].get('benefit_delta_mean',0), rtol=1e-9)),
      'benefit_delta_ci95_recomputed': [lo,hi],
      'frac_seeds_positive': float((d>0).mean()),
      'baseline_metric_mean': float(base.mean()), 'malecns_metric_mean': float(treat.mean()),
      # two relative estimators (not mixed)
      'rel_mean_of_per_seed_pct': float(((base-treat)/base).mean()*100),
      'rel_two_group_means_pct': float((base.mean()-treat.mean())/base.mean()*100),
      # TOST (from archived CLAIM_GATE_SUMMARY if present; else from result)
      'practical_margin_abs_nrmse': 0.01,
      'point_estimate_exceeds_margin': bool(d.mean()>=0.01),
    }
    # archived CI/TOST if available
    gate=os.path.join(HERE,'evidence',f'{k}','CLAIM_GATE_SUMMARY.json')
    if os.path.exists(gate):
        g=json.load(open(gate))
        rec['archived']=g
    # TOST from result if embedded
    if 'tost' in json.dumps(r):
        rec['tost_present_in_result']=True
    out[k]=rec
    # per-seed CSV
    with open(os.path.join(HERE,'tables',f'{k}_per_seed.csv'),'w') as f:
        f.write('seed,baseline_metric,malecns_metric,benefit_delta\n')
        for x,b,t in zip(seeds,base,treat):
            f.write(f'{x},{b:.9g},{t:.9g},{b-t:.9g}\n')

json.dump(out, open(os.path.join(HERE,'results','layer1_synthetic.json'),'w'), indent=1)
print(json.dumps(out, indent=1, ensure_ascii=False))
