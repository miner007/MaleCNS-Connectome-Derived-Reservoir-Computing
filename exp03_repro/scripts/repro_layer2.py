#!/usr/bin/env python3
"""LAYER-2 reproduction: re-run model predictions from FIXED data + matrix + config.

N039/N040: full 50-seed set (50000-50049), both treatment (MaleCNS) and per-seed
degree_strength_block_random baseline, via the archived Exp03d engine.
Other experiments: one representative seed end-to-end (NOT a full-seed rerun).
Determinism: single-threaded BLAS. Outputs results/layer2_*.json + per-seed CSVs.
"""
import os, sys, json, time
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE,'results'),exist_ok=True); os.makedirs(os.path.join(HERE,'tables'),exist_ok=True)
# single-threaded for reproducibility
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from src.graph import load_npz_graph
from src.engine import evaluate_condition

g=load_npz_graph(os.path.join(HERE,'malecns_top2048.npz'))
cat=json.load(open(os.path.join(HERE,'evidence','catalog_N40.json')))
def find(k,o):
    if isinstance(o,dict):
        if o.get('id')==k: return o
        for v in o.values():
            r=find(k,v)
            if r: return r
    elif isinstance(o,list):
        for v in o:
            r=find(k,v)
            if r: return r
    return None
RUN={'reservoir':{'spectral_radius':0.9,'leak':0.5,'input_scale':0.5,'bias_scale':0.01,'activation':'tanh','log_compress':True},
     'ridge_grid':[1e-08,1e-06,1e-04,1e-02,1.0],'washout':200,'train_len':5000,'val_len':2500,'test_len':2500}
SEEDS=list(range(50000,50050))

def run_task(k):
    spec=find(k,cat)
    rows=[]; t0=time.perf_counter()
    for s in SEEDS:
        tr=evaluate_condition(g, spec['treatment'], spec['benchmark'], s, RUN)
        ba=evaluate_condition(g, spec['baseline'], spec['benchmark'], s, RUN)
        rows.append({'seed':s,
                     'treat_nrmse':tr['metric_value'],'base_nrmse':ba['metric_value'],
                     'benefit_delta':ba['metric_value']-tr['metric_value'],
                     'treat_alpha':tr.get('ridge_alpha'),'base_alpha':ba.get('ridge_alpha')})
    return spec, rows, time.perf_counter()-t0

report={}
for k in ['N039','N040']:
    spec,rows,dt=run_task(k)
    d=np.array([r['benefit_delta'] for r in rows])
    base=np.array([r['base_nrmse'] for r in rows]); treat=np.array([r['treat_nrmse'] for r in rows])
    # proper bootstrap CI from the rerun per-seed deltas (fresh rng draws)
    rngb=np.random.default_rng(42); boots=[d[rngb.integers(0,len(d),len(d))].mean() for _ in range(10000)]
    # compare to stored result.json
    stored=json.load(open(os.path.join(HERE,'evidence',k,'result.json')))
    srows=stored['rows']; sd=np.array([x['baseline']['metric_value']-x['treatment']['metric_value'] for x in srows])
    sbase=np.array([x['baseline']['metric_value'] for x in srows]); streat=np.array([x['treatment']['metric_value'] for x in srows])
    report[k]={
      'n_seeds':len(rows),'wall_s':round(dt,1),
      'rerun_mean_delta':float(d.mean()),'stored_mean_delta':float(stored['summary']['benefit_delta_mean']),
      'rerun_ci95':[float(np.percentile(boots,2.5)), float(np.percentile(boots,97.5))],
      'mean_abs_diff_delta_vs_stored':float(np.mean(np.abs(d-sd))),
      'max_abs_diff_delta_vs_stored':float(np.max(np.abs(d-sd))),
      'mean_abs_diff_base_vs_stored':float(np.mean(np.abs(base-sbase))),
      'mean_abs_diff_treat_vs_stored':float(np.mean(np.abs(treat-streat))),
      'frac_seeds_positive':float((d>0).mean()),
    }
    with open(os.path.join(HERE,'tables',f'{k}_rerun_per_seed.csv'),'w') as f:
        f.write('seed,treat_nrmse,base_nrmse,benefit_delta\n')
        for r in rows: f.write(f"{r['seed']},{r['treat_nrmse']:.9g},{r['base_nrmse']:.9g},{r['benefit_delta']:.9g}\n")
    json.dump({'spec':spec,'rows':rows}, open(os.path.join(HERE,'results',f'layer2_{k}.json'),'w'), indent=1)
    print(f"{k}: {report[k]['rerun_mean_delta']:.6f} (stored {report[k]['stored_mean_delta']:.6f}) "
          f"mean|Δdiff|={report[k]['mean_abs_diff_delta_vs_stored']:.2e} max={report[k]['max_abs_diff_delta_vs_stored']:.2e} "
          f"({dt:.0f}s)", flush=True)
json.dump(report, open(os.path.join(HERE,'results','layer2_synthetic.json'),'w'), indent=1)
print('LAYER-2 DONE', flush=True)
