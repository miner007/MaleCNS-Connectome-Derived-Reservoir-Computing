from __future__ import annotations
import time,resource
import numpy as np
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score
from .graph import *
from .reservoir import Reservoir,nrmse,r2,cls_metrics
from .benchmarks import make


def graph_variant(g,spec,seed,smoke=False):
    n_nodes=spec.get('n_nodes');policy=spec.get('node_selection','top_strength')
    base=subgraph(g,int(n_nodes),policy=policy,seed=seed+444) if n_nodes else g
    kind=spec.get('kind','fruitfly')
    sf=spec.get('swap_factor',10)
    if smoke:sf=min(float(sf),0.10)
    if kind=='fruitfly':out=base
    elif kind=='edge_random':out=random_edge_count_matched(base,seed)
    elif kind=='degree_random':out=degree_preserving_random(base,seed,sf)
    elif kind=='degree_strength_random':out=degree_strength_preserving_random(base,seed,sf)
    elif kind=='degree_strength_block_random':out=degree_strength_block_preserving_random(base,seed,min(sf,0.05) if smoke else sf)
    elif kind=='weight_shuffle':out=weight_shuffle(base,seed)
    elif kind=='row_weight_shuffle':out=row_weight_shuffle(base,seed)
    elif kind=='block_random':out=block_count_matched_random(base,seed)
    elif kind=='degree_block_random':out=degree_block_preserving_random(base,seed,min(sf,0.10) if smoke else sf)
    elif kind=='rewired':out=rewire_degree_preserving(base,min(float(spec.get('intensity',.5)),.03) if smoke else spec.get('intensity',.5),seed)
    elif kind=='rewired_strength_matched':out=rewire_strength_matched(base,min(float(spec.get('intensity',.5)),.03) if smoke else spec.get('intensity',.5),seed)
    elif kind=='node_lesion':out=lesion_nodes(base,spec.get('fraction',.1),spec.get('mode','random'),seed)
    elif kind=='edge_lesion':out=lesion_edges(base,spec.get('fraction',.1),spec.get('mode','random'),seed)
    elif kind=='absolute_weights':out=absolute_weights(base)
    elif kind=='sign_shuffle':out=sign_shuffle(base,seed)
    else:raise ValueError(f'unknown graph variant {kind}')
    return out


def _split_sequence(X,Y,seed,train_frac=.55,val_frac=.2):
    rng=np.random.default_rng(seed);idx=rng.permutation(len(Y));a=int(len(Y)*train_frac);b=int(len(Y)*(train_frac+val_frac))
    return (X[idx[:a]],Y[idx[:a]]),(X[idx[a:b]],Y[idx[a:b]]),(X[idx[b:]],Y[idx[b:]])


def _ridge_grid(kind,Htr,ytr,Hv,yv,grid):
    best=None
    for alpha in grid:
        if kind=='regression':m=Ridge(alpha=alpha).fit(Htr,ytr);score=-nrmse(yv,m.predict(Hv))
        else:m=RidgeClassifier(alpha=alpha).fit(Htr,ytr);score=float(accuracy_score(yv,m.predict(Hv)))
        if best is None or score>best[0]:best=(score,alpha)
    return float(best[1])


def evaluate_condition(g,spec,bench_spec,seed,run_cfg):
    t0=time.perf_counter();G=graph_variant(g,spec,seed,bool(run_cfg.get('smoke',False)))
    params=dict(bench_spec.get('params',{}));train_profile=params.pop('train_profile',None);ridge_profile=params.pop('ridge_profile',None)
    if run_cfg.get('smoke',False) and 'n_samples' in params:params['n_samples']=min(int(params['n_samples']),int(run_cfg.get('smoke_n_samples',60)))
    b=make(bench_spec['name'],seed=seed,**params)
    noise=float(params.get('input_noise',0.0) or 0.0)
    if noise>0:
        rng=np.random.default_rng(seed+77001);b['X']=np.asarray(b['X'])+rng.normal(0,noise,size=np.asarray(b['X']).shape)
    rcfg={**run_cfg.get('reservoir',{}),**spec.get('reservoir',{})}
    R=Reservoir(G,input_dim=b['X'].shape[-1],seed=seed,spectral_radius=rcfg.get('spectral_radius',.9),leak=rcfg.get('leak',.5),input_scale=rcfg.get('input_scale',.5),bias_scale=rcfg.get('bias_scale',.01),activation=rcfg.get('activation','tanh'),log_compress=rcfg.get('log_compress',True),input_fraction=rcfg.get('input_fraction',1.0),readout_fraction=rcfg.get('readout_fraction',1.0))
    alpha_grid=list(run_cfg.get('ridge_grid',[1e-6,1e-4,1e-2,1.0]))
    if ridge_profile=='weak':alpha_grid=[1e-12,1e-10,1e-8]
    elif ridge_profile=='strong':alpha_grid=[1e-2,1e-1,1.0,10.0]
    if b['kind'].startswith('stream_'):
        X=b['X'];Y=b['Y'];wash=int(run_cfg.get('washout',200));tr=int(run_cfg.get('train_len',2500));va=int(run_cfg.get('val_len',800));te=int(run_cfg.get('test_len',2500))
        if train_profile=='low':tr=int(run_cfg.get('low_train_len',500))
        elif train_profile=='very_low':tr=int(run_cfg.get('very_low_train_len',250))
        need=wash+tr+va+te
        if len(X)<need:raise ValueError(f'benchmark stream {len(X)} < required {need}')
        H=R.run_stream(X[:need],washout=0);a=wash;b1=a+tr;c=b1+va;d=c+te;Htr,Hv,Hte=H[a:b1],H[b1:c],H[c:d];ytr,yv,yte=Y[a:b1],Y[b1:c],Y[c:d]
        if b['kind']=='stream_regression':
            alpha=_ridge_grid('regression',Htr,ytr,Hv,yv,alpha_grid);m=Ridge(alpha=alpha).fit(Htr,ytr);pred=m.predict(Hte)
            if b['metric']=='memory_capacity':
                vals=[]
                for j in range(yte.shape[1]):
                    yy=yte[:,j];pp=pred[:,j];corr=np.corrcoef(yy,pp)[0,1] if np.std(pp)>1e-12 else 0.0;vals.append(float(max(0.0,(corr if np.isfinite(corr) else 0.0)**2)))
                metric=float(sum(vals));extra={'memory_by_delay':vals,'nrmse':nrmse(yte,pred),'diagnostic_only':True}
            else:metric=nrmse(yte,pred);extra={'r2':r2(yte,pred)}
        else:
            alpha=_ridge_grid('classification',Htr,ytr,Hv,yv,alpha_grid);m=RidgeClassifier(alpha=alpha).fit(Htr,ytr);pred=m.predict(Hte);extra=cls_metrics(yte,pred);metric=extra['accuracy']
        n_test=len(yte)
    else:
        train_frac=float(run_cfg.get('seq_train_frac',.55));val_frac=float(run_cfg.get('seq_val_frac',.2))
        if train_profile=='low':train_frac=float(run_cfg.get('seq_low_train_frac',.20));val_frac=.20
        (Xtr,ytr),(Xv,yv),(Xte,yte)=_split_sequence(b['X'],b['Y'],seed+999,train_frac,val_frac);Htr=R.run_sequences(Xtr);Hv=R.run_sequences(Xv);Hte=R.run_sequences(Xte);alpha=_ridge_grid('classification',Htr,ytr,Hv,yv,alpha_grid);m=RidgeClassifier(alpha=alpha).fit(Htr,ytr);pred=m.predict(Hte);extra=cls_metrics(yte,pred);metric=extra['accuracy'];n_test=len(yte)
    elapsed=time.perf_counter()-t0;rss=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {'metric_name':b['metric'],'metric_value':float(metric),'higher_is_better':bool(b['higher_is_better']),'extra':extra,'ridge_alpha':float(alpha),'latency_s':elapsed,'peak_rss_kb':rss,'n_test':int(n_test),'graph':graph_stats(G),'graph_meta':G.metadata,'reservoir_meta':R.meta,'benchmark_meta':b.get('meta',{})}


def run_experiment(exp,g,run_cfg,seeds):
    rows=[]
    for seed in seeds:
        base=evaluate_condition(g,exp['baseline'],exp['benchmark'],seed,run_cfg);treat=evaluate_condition(g,exp['treatment'],exp['benchmark'],seed,run_cfg);hib=base['higher_is_better'];delta=(treat['metric_value']-base['metric_value']) if hib else (base['metric_value']-treat['metric_value'])
        rows.append({'seed':int(seed),'baseline':base,'treatment':treat,'benefit_delta':float(delta)})
    vals=np.array([r['benefit_delta'] for r in rows]);return {'id':exp['id'],'title':exp['title'],'family':exp['family'],'primary':bool(exp.get('primary',False)),'confirmatory':bool(exp.get('confirmatory',False)),'benchmark':exp['benchmark'],'baseline':exp['baseline'],'treatment':exp['treatment'],'claim_gate':exp.get('claim_gate'),'rows':rows,'summary':{'n_seeds':len(rows),'benefit_delta_mean':float(vals.mean()),'benefit_delta_sd':float(vals.std(ddof=1)) if len(vals)>1 else 0.0,'benefit_delta_median':float(np.median(vals))}}


def load_graph(config):
    fmt=config.get('graph_format','roi_json');path=config['graph_path']
    if fmt=='roi_json':return load_roi_json(path)
    if fmt=='edge_csv':return load_edge_csv(path,**config.get('edge_csv_columns',{}))
    if fmt=='npz':return load_npz_graph(path)
    raise ValueError(fmt)
