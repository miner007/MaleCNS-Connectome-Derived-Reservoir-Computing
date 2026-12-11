from __future__ import annotations
import numpy as np
from scipy import stats

def paired_summary(x,seed=123,nboot=20000,nperm=50000):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if len(x)==0:return {}
    rng=np.random.default_rng(seed);boots=np.array([rng.choice(x,size=len(x),replace=True).mean() for _ in range(nboot)]);ci=np.quantile(boots,[.025,.975])
    if len(x)>1:
        try:w=float(stats.wilcoxon(x,alternative='two-sided',zero_method='zsplit').pvalue)
        except Exception:w=np.nan
        t=float(stats.ttest_1samp(x,0).pvalue);sd=x.std(ddof=1);dz=float(x.mean()/sd) if sd>1e-12 else np.inf*np.sign(x.mean())
        # paired sign-flip randomization, exact for n<=18 otherwise Monte Carlo
        if len(x)<=18:
            vals=[]
            for mask in range(1<<len(x)):
                signs=np.array([1 if (mask>>i)&1 else -1 for i in range(len(x))]);vals.append(abs(np.mean(x*signs)))
            perm=float(np.mean(np.asarray(vals)>=abs(x.mean())-1e-15))
        else:
            cnt=0;target=abs(x.mean())
            chunk=2000;done=0
            while done<nperm:
                k=min(chunk,nperm-done);signs=rng.choice([-1.0,1.0],size=(k,len(x)));means=np.abs((signs*x).mean(axis=1));cnt+=int(np.sum(means>=target-1e-15));done+=k
            perm=float((cnt+1)/(nperm+1))
    else:w=t=perm=np.nan;dz=np.nan
    return {'n':int(len(x)),'mean':float(x.mean()),'median':float(np.median(x)),'sd':float(x.std(ddof=1)) if len(x)>1 else 0.0,'bootstrap95':[float(ci[0]),float(ci[1])],'wilcoxon_p':float(w) if np.isfinite(w) else None,'paired_t_p':float(t) if np.isfinite(t) else None,'signflip_p':float(perm) if np.isfinite(perm) else None,'cohens_dz':float(dz) if np.isfinite(dz) else None,'positive_fraction':float(np.mean(x>0)),'negative_fraction':float(np.mean(x<0))}

def holm(pvals):
    p=np.asarray([1.0 if p is None or not np.isfinite(p) else p for p in pvals]);m=len(p);o=np.argsort(p);adj=np.empty(m);mx=0
    for rank,idx in enumerate(o):mx=max(mx,(m-rank)*p[idx]);adj[idx]=min(1,mx)
    return adj.tolist()
def bh(pvals):
    p=np.asarray([1.0 if p is None or not np.isfinite(p) else p for p in pvals]);m=len(p);o=np.argsort(p);adj=np.ones(m);prev=1
    for rank in range(m-1,-1,-1):idx=o[rank];v=min(prev,p[idx]*m/(rank+1));adj[idx]=v;prev=v
    return adj.tolist()

def paired_tost(x, margin):
    """Two one-sided tests for equivalence of paired benefit deltas to zero.

    H0 is mean <= -margin OR mean >= +margin. Equivalence is supported when both
    one-sided p-values are < .05. Intended only when margin was frozen a priori.
    """
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)];m=float(margin)
    if len(x)<2 or m<=0:return {'n':int(len(x)),'margin':m,'p_lower':None,'p_upper':None,'p_tost':None,'equivalent_005':False,'ci90':None}
    n=len(x);mu=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(n))
    if se<=1e-15:
        eq=bool(-m<mu<m);return {'n':n,'margin':m,'p_lower':0.0 if mu>-m else 1.0,'p_upper':0.0 if mu<m else 1.0,'p_tost':0.0 if eq else 1.0,'equivalent_005':eq,'ci90':[mu,mu]}
    df=n-1
    tlo=(mu-(-m))/se;plo=float(1-stats.t.cdf(tlo,df))
    thi=(mu-m)/se;pup=float(stats.t.cdf(thi,df))
    crit=stats.t.ppf(.95,df);ci=[float(mu-crit*se),float(mu+crit*se)]
    pt=max(plo,pup)
    return {'n':n,'margin':m,'p_lower':plo,'p_upper':pup,'p_tost':float(pt),'equivalent_005':bool(pt<.05),'ci90':ci}
