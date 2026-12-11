#!/usr/bin/env python3
"""Generate Phase B tables + figure from the saved free-run results."""
import os, sys, json
import numpy as np
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(HERE,'tables'),exist_ok=True); os.makedirs(os.path.join(HERE,'figures'),exist_ok=True)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pred=np.load(os.path.join(HERE,'results','freerun_predictions.npz'),allow_pickle=True)
st=json.load(open(os.path.join(HERE,'results','freerun_stats.json')))
SEEDS=[7,21,42,99,123]; SRR=list(range(7000,7020))
def rm(m,s,sn): return float(pred['pred|%s|%d|%s'%(m,s,sn)].item()['rmse_mV'])
def nrm(m,s,sn): return float(pred['pred|%s|%d|%s'%(m,s,sn)].item()['nrmse'])

# Table: per-method mean RMSE (mV) per record (5 init seeds)
rows=[]
for sn in ['test_multisine','test_arrow_full','test_arrow_noex']:
    base=st['baselines'].get(sn,{})
    vals={'linear':base.get('linear',{}).get('rmse_mV'),'narx':base.get('narx',{}).get('rmse_mV'),
          'random_esn':float(np.mean([rm('random_esn',s,sn) for s in SEEDS])),
          'malecns':float(np.mean([rm('malecns',s,sn) for s in SEEDS])),
          'surrogate_ensemble':float(np.mean([float(np.mean([rm('surr_%d'%g,s,sn) for s in SEEDS])) for g in SRR]))}
    for m,v in vals.items():
        if m in ('linear','narx'):
            sd = 0.0
        elif m == 'surrogate_ensemble':
            per=[float(np.mean([rm('surr_%d'%g,s,sn) for s in SEEDS])) for g in SRR]
            sd = float(np.std(per))
        else:
            sd = float(np.std([rm(m,s,sn) for s in SEEDS]))
        rows.append({'record':sn,'method':m,'rmse_mV_mean':v,'rmse_mV_sd':sd,'n_init_trimming':50})
import csv
with open(os.path.join(HERE,'tables','table_b_freerun_rmse.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# Table: contrasts
crow=[]
for sn in ['test_multisine','test_arrow_full']:
    d,ci=st['stats'][sn]['malecns_vs_surr_pooled']
    crow.append({'record':sn,'contrast':'MaleCNS - surrogate_ensemble(20)','delta_mV':d,'ci_lo':ci[0],'ci_hi':ci[1],'excludes_zero':not(ci[0]<0<ci[1]),'primary':True})
    dr,cir=st['stats'][sn]['malecns_vs_random']
    crow.append({'record':sn,'contrast':'MaleCNS - random_ESN','delta_mV':dr,'ci_lo':cir[0],'ci_hi':cir[1],'excludes_zero':not(cir[0]<0<cir[1]),'primary':False})
# MaleCNS vs NARX (primary) - compute paired bootstrap over 5 seeds
for sn in ['test_multisine','test_arrow_full']:
    da=np.array([rm('malecns',s,sn) for s in SEEDS]); db=np.array([st['baselines'][sn]['narx']['rmse_mV']]*len(SEEDS))
    dd=da-db; rng=np.random.default_rng(1); bt=[dd[rng.integers(0,len(dd),len(dd))].mean() for _ in range(5000)]
    ci=[float(np.percentile(bt,2.5)),float(np.percentile(bt,97.5))]
    crow.append({'record':sn,'contrast':'MaleCNS - NARX (nonlinear baseline)','delta_mV':float(dd.mean()),'ci_lo':ci[0],'ci_hi':ci[1],'excludes_zero':not(ci[0]<0<ci[1]),'primary':True})
with open(os.path.join(HERE,'tables','table_b_contrasts.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(crow[0].keys())); w.writeheader(); w.writerows(crow)

# Figure: faceted RMSE per record + surrogate distribution
fig,axes=plt.subplots(1,3,figsize=(13,4))
order=['linear','narx','random_esn','malecns','surrogate_ensemble']
colors={'linear':'#888','narx':'#16a34a','random_esn':'#3b82f6','malecns':'#ef4444','surrogate_ensemble':'#a855f7'}
for ax,sn in zip(axes,['test_multisine','test_arrow_full','test_arrow_noex']):
    base=st['baselines'].get(sn,{})
    vals={'linear':base.get('linear',{}).get('rmse_mV'),'narx':base.get('narx',{}).get('rmse_mV'),
          'random_esn':float(np.mean([rm('random_esn',s,sn) for s in SEEDS])),
          'malecns':float(np.mean([rm('malecns',s,sn) for s in SEEDS])),
          'surrogate_ensemble':float(np.mean([float(np.mean([rm('surr_%d'%g,s,sn) for s in SEEDS])) for g in SRR]))}
    names=list(vals.keys()); y=[vals[n] for n in names]
    ax.bar(range(len(names)),y,color=[colors[n] for n in names],width=0.6)
    for i,v in enumerate(y): ax.text(i,v,f'{v:.1f}',ha='center',va='bottom',fontsize=8)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace('_','\n') for n in names],fontsize=7)
    ax.set_ylabel('free-run RMSE (mV)'); ax.set_title(sn,fontsize=9); ax.set_ylim(0,max(y)*1.15)
    ax.axhline(min(y),color='gray',lw=0.5,ls=':',alpha=0.5)
fig.suptitle('Figure B1. Silverbox OFFICIAL free-run: RMSE per test record (mV). All methods converge (null).',fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE,'figures','fig_b_freerun_rmse.png'),dpi=160,bbox_inches='tight'); plt.close(fig)
print('tables + figure written')
print('mean RMSE mV by method:')
for sn in ['test_multisine','test_arrow_full','test_arrow_noex']:
    print(sn, {r['method']:round(r['rmse_mV_mean'],2) for r in rows if r['record']==sn})
