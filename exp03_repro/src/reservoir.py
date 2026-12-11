from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from .graph import GraphData, normalize_graph

class Reservoir:
    def __init__(self,g:GraphData,input_dim:int,seed:int,spectral_radius=.9,leak=.5,input_scale=.5,bias_scale=.01,activation='tanh',log_compress=True,input_fraction=1.0,readout_fraction=1.0):
        ng=normalize_graph(g,target_radius=spectral_radius,log_compress=log_compress)
        self.W=ng.W.tocsr();self.n=g.n;self.input_dim=input_dim;self.leak=float(leak);self.activation=activation
        rng=np.random.default_rng(seed)
        self.Win=np.zeros((self.n,input_dim),dtype=np.float64)
        k=max(1,min(self.n,int(round(self.n*float(input_fraction)))))
        input_nodes=np.sort(rng.choice(self.n,size=k,replace=False)) if k<self.n else np.arange(self.n)
        self.Win[input_nodes]=rng.normal(0,input_scale/np.sqrt(max(1,input_dim)),size=(len(input_nodes),input_dim))
        self.bias=rng.normal(0,bias_scale,size=self.n)
        kr=max(1,min(self.n,int(round(self.n*float(readout_fraction)))))
        # separate deterministic stream; identical node identities for paired graph conditions
        rr=np.random.default_rng(seed+99173)
        self.readout_nodes=np.sort(rr.choice(self.n,size=kr,replace=False)) if kr<self.n else np.arange(self.n)
        self.meta={'input_nodes':int(k),'readout_nodes':int(kr),'spectral_radius':float(spectral_radius),'leak':float(leak),'input_scale':float(input_scale),'activation':activation,'log_compress':bool(log_compress)}
    def reset(self):return np.zeros(self.n,dtype=np.float64)
    def _act(self,z):
        if self.activation=='relu':return np.maximum(z,0)
        if self.activation=='sigmoid':return 1/(1+np.exp(-np.clip(z,-40,40)))
        return np.tanh(z)
    def run_stream(self,X,washout=0):
        X=np.asarray(X,dtype=np.float64);h=self.reset();states=np.zeros((len(X),len(self.readout_nodes)),dtype=np.float64)
        for t,u in enumerate(X):
            nh=self._act(self.W@h+self.Win@u+self.bias);h=(1-self.leak)*h+self.leak*nh;states[t]=h[self.readout_nodes]
        return states[int(washout):]
    def run_sequences(self,Xseq):
        feats=[]
        for X in Xseq:
            H=self.run_stream(X,0);h=H[-1];feats.append(np.r_[h,H.mean(0),H.std(0)])
        return np.asarray(feats)

def nrmse(y,p):
    y=np.asarray(y);p=np.asarray(p);den=np.std(y)
    return float(np.sqrt(np.mean((y-p)**2))/max(float(den),1e-12))
def nmse(y,p):
    y=np.asarray(y);p=np.asarray(p);return float(np.mean((y-p)**2)/max(float(np.var(y)),1e-12))
def r2(y,p):
    y=np.asarray(y);p=np.asarray(p);ss=np.sum((y-p)**2);den=np.sum((y-y.mean(0))**2);return float(1-ss/max(float(den),1e-12))
def cls_metrics(y,p):return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',zero_division=0))}
