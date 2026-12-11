#!/usr/bin/env python3
"""Phase B: Silverbox OFFICIAL free-run engineering comparison.

LOCKED design (see LOCKED_PROTOCOL.json):
- Official nonlinearbenchmark.org free-run protocol (verified from lsdsvf-silverbox repo):
  detrend -> official segments (train=75% of multisine; tests=multisine tail + arrow_full + arrow_noex);
  free-run simulation (state advanced by model, NO test-y feedback); trim n_init=50 from metrics.
- fs = 610.35 Hz (official; the 51.2 kHz value was retracted in v3).
- Methods: linear dynamic baseline, NARX (public nonlinear baseline), random ESN, MaleCNS2048,
  and 20 community-degree-swap + IPF strength-matched surrogates.
- MaleCNS uses 5 shared init seeds; random ESN separates recurrent-graph seed from input/bias seed;
  surrogates use 20 independent graphs x 5 shared init seeds.
- NOT a statistical power guarantee (finite budget). Ex post extension (Silverbox reused).
"""
import os, sys, json, time, hashlib
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE,'results'),exist_ok=True)
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np, scipy.sparse as sp
from src.graph import load_npz_graph, normalize_graph, GraphData
import src.surrogates_exp03m as SUR

FS=610.35; N_INIT=50
SEEDS=[7,21,42,99,123]; SRR_SEEDS=list(range(7000,7020))   # 20 independent surrogate graphs
G=load_npz_graph(os.path.join(HERE,'malecns_top2048.npz'))
Wraw=normalize_graph(G,target_radius=0.9,log_compress=True).W.tocsr().astype(np.float64)
meta=json.load(open(os.path.join(HERE,'results','layer3_provenance.json')))
# community labels from the npz metadata
COMM=json.loads(np.load(os.path.join(HERE,'malecns_top2048.npz'),allow_pickle=True)['metadata'].item())['community_labels']

def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
z=np.load(os.path.join(HERE,'silverbox_snls.npz'),allow_pickle=True)
U=1e3*(z['V1']-z['V1'].mean()); Y=1e3*(z['V2']-z['V2'].mean())  # detrend -> mV
N=len(U)
# official 0-based segments
seg_arrow_full=np.arange(100,40574); seg_arrow_noex=np.arange(100,100+32000)
seg_multi=np.arange(40650,127399); Lm=len(seg_multi); s0=int(0.75*Lm)
seg_train=seg_multi[:s0]; seg_testm=seg_multi[s0:]
SEGMENTS={'train':seg_train,'test_multisine':seg_testm,'test_arrow_full':seg_arrow_full,'test_arrow_noex':seg_arrow_noex}
def seg(name): idx=SEGMENTS[name]; return U[idx],Y[idx]

def esn_build(W, seed, input_dim=1):
    n=W.shape[0]; rng=np.random.default_rng(seed)
    Win=rng.normal(0,0.5/np.sqrt(max(1,input_dim)),(n,input_dim)); b=rng.normal(0,0.01,n)
    return W,Win,b
def esn_freerun(W,Win,b,u,init):
    n=W.shape[0]; h=np.zeros(n); m=len(u); out=np.empty(m)
    for t in range(m):
        h=0.5*h+0.5*np.tanh(W@h+Win[:,0]*u[t]+b); out[t]=h[init]
    return out
def nrmse(y,p): 
    y=np.asarray(y);p=np.asarray(p);k=min(N_INIT,len(y));return float(np.sqrt(np.mean((p[k:]-y[k:])**2))/max(float(np.std(y[k:])),1e-12))
def rmse(y,p):
    y=np.asarray(y);p=np.asarray(p);k=min(N_INIT,len(y));return float(np.sqrt(np.mean((p[k:]-y[k:])**2)))
def mae(y,p):
    y=np.asarray(y);p=np.asarray(p);k=min(N_INIT,len(y));return float(np.mean(np.abs(p[k:]-y[k:])))

def run_esn_on_segment(W,Win,b,segname):
    u,y=seg(segname); out=esn_freerun(W,Win,b,u,init=0)
    return {'rmse_mV':rmse(y,out),'nrmse':nrmse(y,out),'mae_mV':mae(y,out)}

# ---- generate + audit surrogates (20 independent graphs) ----
t0=time.perf_counter(); surr=[]; audits=[]
for s in SRR_SEEDS:
    C,acc=SUR.community_degree_swap_control(Wraw,COMM,seed=s,swap_factor=10.0,strength_match=True)
    CC=C.W if hasattr(C,'W') else C
    CC=sp.csr_matrix(CC).astype(np.float64)
    Cn=normalize_graph(GraphData(list(range(CC.shape[0])),CC,{}),target_radius=0.9,log_compress=False).W.tocsr().astype(np.float64)
    a=SUR.structural_audit(Wraw,C,COMM)
    surr.append(Cn); audits.append({'surr_seed':s,'swaps_accepted':int(acc),**a})
surr_gen_s=time.perf_counter()-t0
print(f'surrogates generated: {len(surr)} in {surr_gen_s:.0f}s',flush=True)
json.dump(audits,open(os.path.join(HERE,'results','surr_audits.json'),'w'),indent=1)

# ---- run all methods x 5 seeds on all segments ----
results={}  # (method,seed) -> {segment: metrics}
t0=time.perf_counter()
def register(method,seed,W):
    W,Win,b=esn_build(W,seed); key=(method,seed); results[key]={}
    for sn in ['test_multisine','test_arrow_full','test_arrow_noex']:
        results[key][sn]=run_esn_on_segment(W,Win,b,sn)
# MaleCNS
for s in SEEDS:
    t1=time.perf_counter(); register('malecns',s,Wraw); print(f'  malecns s{s}: {time.perf_counter()-t1:.1f}s',flush=True)
# random ESN (separate recurrent graph seed per method; input/bias seed = init seed)
for s in SEEDS:
    Wr=sp.random(2048,2048,density=Wraw.nnz/2048**2,dtype=np.float64,random_state=9000+s)
    Wr=normalize_graph(GraphData(list(range(Wr.shape[0])),sp.csr_matrix(Wr),{}),target_radius=0.9,log_compress=False).W.tocsr().astype(np.float64)
    register('random_esn',s,Wr)
# 20 surrogates x 5 seeds
for i,CS in enumerate(surr):
    for s in SEEDS:
        register(f'surr_{SRR_SEEDS[i]}',s,CS)
eval_s=time.perf_counter()-t0
print(f'eval done: {len(results)} (method,seed) free-runs in {eval_s:.0f}s',flush=True)
np.savez(os.path.join(HERE,'results','freerun_predictions.npz'), **{f'pred|{m}|{s}|{sn}':results[(m,s)][sn] for (m,s),d in results.items() for sn in d})

# ---- linear + NARX baselines (fit on train, free-run on tests) ----
tr_u,tr_y=seg('train')
# linear dynamic: ARX y(t)=a*y(t-1)+b*u(t)+c (fit via ridge on lagged features)
def lin_features(u,y):
    return np.column_stack([y[1:],u[1:],u[:-1]])
# NARX: y(t)=f(y(t-1),u(t),u(t-1)) via tanh net (2 hidden)
import sklearn.linear_model as lm
def fit_linear(u,y):
    X=np.column_stack([y[1:],u[1:],u[:-1]]); yy=y[1:]
    m=lm.Ridge(alpha=1.0).fit(X,yy); return m
def lin_freerun(model,u,init):
    out=np.empty(len(u)); yhat=init
    for t in range(len(u)):
        x=np.array([yhat,u[t], u[t-1] if t>0 else 0.0]); yhat=float(model.predict(x.reshape(1,-1))[0]); out[t]=yhat
    return out
def narx_fit(u,y):
    X=np.column_stack([y[1:],u[1:],u[:-1], np.tanh(y[1:]*y[1:]), u[1:]*u[:-1]])
    import sklearn.neural_network as nn
    net=nn.MLPRegressor(hidden_layer_sizes=(32,),activation='tanh',max_iter=2000,random_state=42)
    net.fit(X,y[1:]); return net
def narx_freerun(net,u,init):
    out=np.empty(len(u)); yp=init
    for t in range(len(u)):
        x=np.array([yp,u[t], u[t-1] if t>0 else 0.0, yp*yp, (u[t]*(u[t-1] if t>0 else 0.0))])
        yp=float(net.predict(x.reshape(1,-1))[0]); out[t]=yp
    return out
linm=fit_linear(tr_u,tr_y); nmx=narx_fit(tr_u,tr_y)
base={}
for sn in ['test_multisine','test_arrow_full','test_arrow_noex']:
    u,y=seg(sn); init=y[0]
    lo=lin_freerun(linm,u,init); no=narx_freerun(nmx,u,init)
    base[sn]={'linear':{'rmse_mV':rmse(y,lo),'nrmse':nrmse(y,lo),'mae_mV':mae(y,lo)},
              'narx':{'rmse_mV':rmse(y,no),'nrmse':nrmse(y,no),'mae_mV':mae(y,no)}}
json.dump(base,open(os.path.join(HERE,'results','freerun_baselines.json'),'w'),indent=1)
print('baselines done',flush=True)

# ---- stats (crossed design; do NOT treat 20x5 as 100 independent MaleCNS) ----
import statistics
def seg_metric(methods, sn, key='rmse_mV'):
    return {m: np.array([results[(m,s)][sn][key] for s in SEEDS]) for m in methods}
# MaleCNS vs random ESN (per seed, paired) ; MaleCNS vs surrogate ensemble
def contrast(a,b,sn,key='rmse_mV'):
    da=np.array([results[(a,s)][sn][key] for s in SEEDS]); db=np.array([results[(b,s)][sn][key] for s in SEEDS])
    dd=da-db; rng=np.random.default_rng(1); bt=[dd[rng.integers(0,len(dd),len(dd))].mean() for _ in range(5000)]
    return float(dd.mean()),[float(np.percentile(bt,2.5)),float(np.percentile(bt,97.5))]
stats={}
for sn in ['test_multisine','test_arrow_full']:
    stats[sn]={'malecns_vs_random':contrast('malecns','random_esn',sn),
               'malecns_vs_surr_pooled':None}
    # pooled surrogate: average the 20 graphs' per-seed RMSE first, then vs MaleCNS per seed
    srm={s:np.mean([results[(f'surr_{g}',s)][sn]['rmse_mV'] for g in SRR_SEEDS]) for s in SEEDS}
    da=np.array([results[('malecns',s)][sn]['rmse_mV'] for s in SEEDS]); db=np.array(list(srm.values()))
    dd=da-db; rng=np.random.default_rng(1); bt=[dd[rng.integers(0,len(dd),len(dd))].mean() for _ in range(5000)]
    stats[sn]['malecns_vs_surr_pooled']=[float(dd.mean()),[float(np.percentile(bt,2.5)),float(np.percentile(bt,97.5))]]
json.dump({'segments':{k:[int(x) for x in v.tolist()] for k,v in {n:SEGMENTS[n] for n in SEGMENTS}.items()},
           'n_init':N_INIT,'fs':FS,'seeds':SEEDS,'surr_seeds':SRR_SEEDS,
           'surrogate_generation_s':round(surr_gen_s,1),'eval_s':round(eval_s,1),
           'baselines':base,'stats':stats,
           'design_note':'Crossed design: 20 surrogates x 5 shared init seeds; MaleCNS/random share the same 5 init seeds. The 100 surrogate (graph,seed) cells are NOT 100 independent MaleCNS replications. Surrogate-level inference would use the 20 graphs; seed-level uses 5. Intervals cover the resampled unit only, not graph-regeneration or retraining variability.'},
          open(os.path.join(HERE,'results','freerun_stats.json'),'w'),indent=1)
print('Phase B DONE',flush=True)
