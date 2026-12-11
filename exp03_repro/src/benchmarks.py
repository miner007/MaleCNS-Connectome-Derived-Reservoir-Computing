from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp


def split_stream(X,Y,train=3000,val=1000,test=3000,washout=200):
    need=washout+train+val+test
    if len(X)<need: raise ValueError(f'stream too short {len(X)} < {need}')
    a=washout;b=a+train;c=b+val;d=c+test
    return {'washout_X':X[:a],'train_X':X[:b],'train_Y':Y[:b],'val_X':X[b:c],'val_Y':Y[b:c],'test_X':X[c:d],'test_Y':Y[c:d],'washout':a}


def memory_capacity(seed=0,max_delay=50,T=11000,**kw):
    rng=np.random.default_rng(seed);u=rng.uniform(-1,1,size=T);X=u[:,None]
    Y=np.zeros((T,max_delay))
    for d in range(1,max_delay+1):Y[d:,d-1]=u[:-d]
    return {'kind':'stream_regression','X':X,'Y':Y,'metric':'memory_capacity','higher_is_better':True,'meta':{'max_delay':max_delay}}


def nonlinear_memory(seed=0,delay=20,T=11000,**kw):
    rng=np.random.default_rng(seed);u=rng.uniform(-1,1,size=T);X=u[:,None];Y=np.zeros(T);Y[delay:]=np.sin(3*u[:-delay])+0.25*(u[:-delay]**2)
    return {'kind':'stream_regression','X':X,'Y':Y,'metric':'nrmse','higher_is_better':False,'meta':{'delay':delay}}


def temporal_xor(seed=0,delay=5,T=11000,**kw):
    rng=np.random.default_rng(seed);u=rng.integers(0,2,size=T);X=(2*u-1)[:,None].astype(float);Y=np.zeros(T,dtype=int);Y[delay:]=np.bitwise_xor(u[delay:],u[:-delay])
    return {'kind':'stream_classification','X':X,'Y':Y,'metric':'accuracy','higher_is_better':True,'meta':{'delay':delay}}


def narma(seed=0,order=10,T=11000,max_stability_resamples=20,**kw):
    """Literature-aligned NARMA variants with deterministic divergence handling.

    Some published NARMA recurrences can diverge for occasional U[0,.5] input
    realizations. To avoid graph-dependent case deletion, instability is handled
    *before any reservoir is evaluated*: a deterministic replacement input seed is
    generated until a finite target stream is obtained. The requested and realized
    input seeds and resample count are recorded in metadata.

    - NARMA-10: classic (0.3, 0.05, 1.5, 0.1), U[0,.5].
    - NARMA-20: common tanh-stabilized extension of the classic coefficients.
    - NARMA-30: Schrauwen-style (0.2, 0.04, 1.5, 0.001), U[0,.5].
    """
    if order==10:
        alpha,beta,gamma,delta=0.3,0.05,1.5,0.1; wrapper='none'; formulation='classic_narma10'
    elif order==20:
        alpha,beta,gamma,delta=0.3,0.05,1.5,0.1; wrapper='tanh'; formulation='tanh_stabilized_narma20'
    elif order==30:
        alpha,beta,gamma,delta=0.2,0.04,1.5,0.001; wrapper='none'; formulation='schrauwen_style_narma30'
    else:
        alpha,beta,gamma,delta=0.3,0.05,1.5,0.1; wrapper='none'; formulation='generalized_classic'
    for attempt in range(int(max_stability_resamples)+1):
        source_seed=int(seed)+attempt*1000003
        rng=np.random.default_rng(source_seed);u=rng.uniform(0,0.5,size=T);y=np.zeros(T);stable=True
        for t in range(order,T-1):
            raw=alpha*y[t]+beta*y[t]*np.sum(y[t-order+1:t+1])+gamma*u[t-order+1]*u[t]+delta
            y[t+1]=np.tanh(raw) if wrapper=='tanh' else raw
            if not np.isfinite(y[t+1]) or abs(y[t+1])>1e3:
                stable=False;break
        if stable:
            return {'kind':'stream_regression','X':u[:,None],'Y':y,'metric':'nrmse','higher_is_better':False,'meta':{'order':order,'alpha':alpha,'beta':beta,'gamma':gamma,'delta':delta,'wrapper':wrapper,'formulation':formulation,'input_range':[0,0.5],'requested_seed':int(seed),'source_seed':source_seed,'stability_resamples':attempt}}
    raise FloatingPointError(f'NARMA-{order} failed to generate a finite target after {max_stability_resamples+1} deterministic attempts; requested seed={seed}')

def mackey_glass(seed=0,horizon=1,T=11000,tau=17,beta=.2,gamma=.1,n=10,**kw):
    x=np.ones(T+horizon+tau+2)*1.2
    rng=np.random.default_rng(seed);x[:tau+1]+=rng.normal(0,.01,size=tau+1)
    for t in range(tau,T+horizon+tau+1):
        x[t+1]=x[t]+beta*x[t-tau]/(1+x[t-tau]**n)-gamma*x[t]
    s=x[tau+1:tau+1+T+horizon];X=s[:T,None];Y=s[horizon:horizon+T]
    return {'kind':'stream_regression','X':X,'Y':Y,'metric':'nrmse','higher_is_better':False,'meta':{'horizon':horizon}}


def lorenz(seed=0,horizon=1,T=11000,dt=.02,**kw):
    def f(t,s):
        x,y,z=s;return [10*(y-x),x*(28-z)-y,x*y-(8/3)*z]
    total=T+horizon+100
    sol=solve_ivp(f,[0,dt*(total-1)],[1,1,1],t_eval=np.arange(total)*dt,rtol=1e-7,atol=1e-9)
    s=sol.y.T[100:100+T+horizon];mu=s[:T].mean(0);sd=s[:T].std(0);sn=(s-mu)/sd
    return {'kind':'stream_regression','X':sn[:T],'Y':sn[horizon:horizon+T],'metric':'nrmse','higher_is_better':False,'meta':{'horizon':horizon,'dt':dt}}


def channel_equalization(seed=0,snr_db=24,T=11000,**kw):
    """Classic nonlinear channel equalization benchmark (Appeltant/Paquot form)."""
    rng=np.random.default_rng(seed);symbols=np.array([-3,-1,1,3]);d=rng.choice(symbols,size=T+30);q=np.zeros(T+30,dtype=float)
    # q(n)=0.08d(n+2)-0.12d(n+1)+d(n)+0.18d(n-1)-0.1d(n-2)+...+0.01d(n-7)
    for t in range(8,T+18):
        q[t]=0.08*d[t+2]-0.12*d[t+1]+d[t]+0.18*d[t-1]-0.10*d[t-2]+0.091*d[t-3]-0.05*d[t-4]+0.04*d[t-5]+0.03*d[t-6]+0.01*d[t-7]
    clean=q+0.036*q*q-0.011*q*q*q;segment=clean[8:8+T];noise_sd=np.std(segment)/(10**(snr_db/20));u=segment+rng.normal(0,noise_sd,size=T);target=d[8:8+T]
    return {'kind':'stream_classification','X':u[:,None],'Y':target,'metric':'symbol_accuracy','higher_is_better':True,'meta':{'snr_db':snr_db,'standard_classic_channel':True}}

def looming(seed=0,n_samples=1600,length=60,observe_frac=.5,ood=False,noise=.01,**kw):
    """Early collision-vs-near-miss classification from angular retinal cues.

    Direct-hit and near-miss trajectories share overlapping initial positions; the label is
    determined by lateral velocity/closest approach, preventing a trivial static-offset rule.
    """
    rng=np.random.default_rng(seed);Xs=[];ys=[]
    L=max(8,int(round(length*observe_frac))); t=np.linspace(0,1,length)
    for i in range(n_samples):
        hit=i%2==0
        speed=rng.uniform(.7,1.4) if not ood else rng.uniform(1.4,2.1)
        x0=rng.uniform(-.45,.45); z0=rng.uniform(1.8,2.4); radius=rng.uniform(.055,.095)
        # At t=1 a hit approaches zero lateral offset; a miss retains a small offset.
        target_offset=rng.normal(0,.025) if hit else rng.choice([-1,1])*rng.uniform(.12,.30)
        vx=(target_offset-x0)
        z=np.maximum(.12,z0-speed*t)
        x=x0+vx*t
        dist=np.sqrt(z*z+x*x)
        angular=2*np.arctan2(radius,dist)
        elevation=np.arctan2(x,z)
        expansion=np.gradient(angular)
        X=np.c_[angular,elevation,expansion]
        X+=rng.normal(0,noise,size=X.shape)
        Xs.append(X[:L]);ys.append(1 if hit else 0)
    order=rng.permutation(n_samples);X=np.asarray([Xs[i] for i in order]);y=np.asarray([ys[i] for i in order])
    return {'kind':'sequence_classification','X':X,'Y':y,'metric':'accuracy','higher_is_better':True,'meta':{'observe_frac':observe_frac,'ood':ood,'n_samples':n_samples}}

def mixed_temporal(seed=0,n_samples=1600,length=80,noise=.1,**kw):
    rng=np.random.default_rng(seed);X=[];Y=[]
    for i in range(n_samples):
        cls=i%4;t=np.linspace(0,1,length)
        if cls==0:s=np.sin(2*np.pi*3*t)
        elif cls==1:s=np.sin(2*np.pi*5*t+.5)
        elif cls==2:s=np.sign(np.sin(2*np.pi*3*t))
        else:s=np.sin(2*np.pi*3*t)*np.sin(2*np.pi*.7*t)
        s=s+rng.normal(0,noise,size=length);X.append(np.c_[s,np.gradient(s)]);Y.append(cls)
    o=rng.permutation(n_samples)
    return {'kind':'sequence_classification','X':np.asarray(X)[o],'Y':np.asarray(Y)[o],'metric':'accuracy','higher_is_better':True,'meta':{'noise':noise}}

BUILDERS={'memory_capacity':memory_capacity,'nonlinear_memory':nonlinear_memory,'temporal_xor':temporal_xor,'narma':narma,'mackey_glass':mackey_glass,'lorenz':lorenz,'channel_equalization':channel_equalization,'looming':looming,'mixed_temporal':mixed_temporal}

def make(name,**kwargs):return BUILDERS[name](**kwargs)
