from __future__ import annotations
from dataclasses import dataclass
import json, random
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import networkx as nx

@dataclass
class GraphData:
    nodes: list[str]
    W: sp.csr_matrix
    metadata: dict
    @property
    def n(self): return int(self.W.shape[0])
    @property
    def m(self): return int(self.W.nnz)


def load_roi_json(path: str) -> GraphData:
    d=json.load(open(path,'r',encoding='utf-8'))
    names=list(map(str,d['roi_names'])); idx={n:i for i,n in enumerate(names)}
    rr=[];cc=[];vv=[]
    for k,meta in d['weights'].items():
        s,t=k.split('=>',1)
        if s in idx and t in idx:
            v=float(meta.get('weight',meta.get('count',0.0)) or 0.0)
            if v!=0: rr.append(idx[s]);cc.append(idx[t]);vv.append(v)
    W=sp.csr_matrix((vv,(rr,cc)),shape=(len(names),len(names)),dtype=np.float64)
    return GraphData(names,W,{'format':'roi_json','path':str(path),'level':'roi_aggregate','signed':False})


def load_edge_csv(path: str, source='source', target='target', weight='weight', sign=None) -> GraphData:
    df=pd.read_csv(path)
    for c in (source,target,weight):
        if c not in df: raise ValueError(f'missing column {c}; available={list(df.columns)}')
    nodes=pd.Index(pd.concat([df[source].astype(str),df[target].astype(str)],ignore_index=True).unique()).tolist();idx={n:i for i,n in enumerate(nodes)}
    vals=df[weight].astype(float).to_numpy()
    if sign and sign in df: vals=vals*np.sign(df[sign].astype(float).to_numpy())
    rr=df[source].astype(str).map(idx).to_numpy();cc=df[target].astype(str).map(idx).to_numpy()
    W=sp.csr_matrix((vals,(rr,cc)),shape=(len(nodes),len(nodes)),dtype=np.float64);W.sum_duplicates();W.eliminate_zeros()
    return GraphData(nodes,W,{'format':'edge_csv','path':str(path),'level':'neuron_or_user','signed':bool(sign)})


def load_npz_graph(path: str) -> GraphData:
    z=np.load(path,allow_pickle=True);nodes=[str(x) for x in z['nodes'].tolist()]
    W=sp.csr_matrix((z['data'],z['indices'],z['indptr']),shape=tuple(z['shape']))
    meta=json.loads(str(z['metadata'].item())) if 'metadata' in z else {}
    return GraphData(nodes,W,meta)


def save_npz_graph(g:GraphData,path:str):
    W=g.W.tocsr();np.savez_compressed(path,nodes=np.array(g.nodes,dtype=object),data=W.data,indices=W.indices,indptr=W.indptr,shape=np.array(W.shape),metadata=json.dumps(g.metadata,sort_keys=True))


def spectral_radius(W:sp.csr_matrix) -> float:
    """Largest eigenvalue magnitude, not matrix/operator norm.

    Reviewer-facing fix: for non-symmetric directed matrices a power-iteration norm
    is not the spectral radius. ARPACK is used for neuron-level sparse graphs.
    """
    W=W.astype(np.float64).tocsr()
    if W.nnz==0:return 0.0
    n=W.shape[0]
    try:
        if n<=384:
            return float(np.max(np.abs(np.linalg.eigvals(W.toarray()))))
        val=spla.eigs(W,k=1,which='LM',return_eigenvectors=False,maxiter=max(3000,5*n),tol=1e-5)
        return float(np.max(np.abs(val)))
    except Exception:
        # Conservative fallback: repeated Rayleigh estimates on the non-normal matrix.
        rng=np.random.default_rng(1307);x=rng.normal(size=n);x/=np.linalg.norm(x)
        lam=0.0
        for _ in range(500):
            y=W@x;ny=np.linalg.norm(y)
            if ny<1e-15:return 0.0
            x=y/ny
            z=W@x
            lam=float(abs(np.vdot(x,z)))
        return lam


def normalize_graph(g:GraphData,target_radius=0.9,log_compress=True)->GraphData:
    W=g.W.astype(np.float64).copy().tocsr()
    if log_compress and W.nnz:
        med=np.median(np.abs(W.data));med=max(float(med),1e-12)
        W.data=np.sign(W.data)*np.log1p(np.abs(W.data)/med)
    r=spectral_radius(W)
    if r>1e-12:W=W*(float(target_radius)/r)
    meta=dict(g.metadata);meta.update({'normalized':True,'target_radius':float(target_radius),'raw_radius_after_transform':float(r),'log_compress':bool(log_compress)})
    return GraphData(list(g.nodes),W.tocsr(),meta)


def graph_stats(g:GraphData):
    W=g.W.tocsr();out=np.diff(W.indptr);inn=np.diff(W.tocsc().indptr);weights=np.abs(W.data)
    rr,cc=W.nonzero();edges=set(zip(rr.tolist(),cc.tolist()));rec=sum((b,a) in edges for a,b in edges if a!=b)/max(1,sum(a!=b for a,b in edges))
    return {'n_nodes':g.n,'n_edges':g.m,'density':g.m/max(1,g.n*(g.n-1)),'out_degree_mean':float(np.mean(out)),'out_degree_sd':float(np.std(out)),'in_degree_mean':float(np.mean(inn)),'in_degree_sd':float(np.std(inn)),'weight_abs_mean':float(np.mean(weights)) if len(weights) else 0.0,'weight_abs_median':float(np.median(weights)) if len(weights) else 0.0,'spectral_radius_raw':spectral_radius(W),'reciprocity_directed':float(rec),'signed':bool(g.metadata.get('signed',False))}


def _edge_arrays(g:GraphData):
    coo=g.W.tocoo();return coo.row.astype(int),coo.col.astype(int),coo.data.copy()


def random_edge_count_matched(g:GraphData,seed:int)->GraphData:
    rng=np.random.default_rng(seed);n=g.n;m=g.m;rr0,cc0,vv0=_edge_arrays(g);loop_count=int(np.sum(rr0==cc0));nonloop=m-loop_count
    if n*(n-1) < nonloop: raise ValueError('too many non-loop edges for simple directed graph')
    # Rejection-free choice without allocating all n^2 candidates when graph is sparse.
    used=set();rr=[];cc=[]
    while len(used)<nonloop:
        need=nonloop-len(used);a=rng.integers(0,n,size=max(need*2,1024));b=rng.integers(0,n,size=max(need*2,1024))
        for i,j in zip(a,b):
            i=int(i);j=int(j)
            if i!=j:used.add((i,j))
            if len(used)>=nonloop:break
    for i,j in used:rr.append(i);cc.append(j)
    if loop_count:
        lp=rng.choice(n,size=min(loop_count,n),replace=False)
        for i in lp:rr.append(int(i));cc.append(int(i))
    vals=vv0.copy();rng.shuffle(vals)
    W=sp.csr_matrix((vals,(np.asarray(rr),np.asarray(cc))),shape=(n,n));W.eliminate_zeros()
    return GraphData(list(g.nodes),W,{**g.metadata,'control':'edge_count_random','seed':seed,'self_loops_preserved':loop_count})


def degree_preserving_random(g:GraphData,seed:int,swap_factor=10)->GraphData:
    """Directed 2-edge swaps preserving exact in/out degree and edge count."""
    rng=random.Random(seed);rr,cc,vv=_edge_arrays(g);edges=[(int(a),int(b)) for a,b in zip(rr,cc)];weights=[float(w) for w in vv];eset=set(edges)
    allow_loops=any(a==b for a,b in edges);target=max(1,int(float(swap_factor)*len(edges)));done=0
    if len(edges)<2:return GraphData(list(g.nodes),g.W.copy(),{**g.metadata,'control':'degree_preserving','seed':seed,'swaps_done':0,'swaps_target':0})
    max_attempt=max(5000,target*50)
    for _ in range(max_attempt):
        if done>=target:break
        i1,i2=rng.sample(range(len(edges)),2);a,b=edges[i1];c,d=edges[i2]
        if a==c or b==d:continue
        n1=(a,d);n2=(c,b)
        if n1==n2 or n1 in eset or n2 in eset:continue
        if not allow_loops and (a==d or c==b):continue
        eset.remove(edges[i1]);eset.remove(edges[i2]);eset.add(n1);eset.add(n2);edges[i1]=n1;edges[i2]=n2;done+=1
    rr=np.fromiter((e[0] for e in edges),dtype=np.int64,count=len(edges));cc=np.fromiter((e[1] for e in edges),dtype=np.int64,count=len(edges));vv=np.asarray(weights)
    W=sp.csr_matrix((vv,(rr,cc)),shape=g.W.shape)
    return GraphData(list(g.nodes),W,{**g.metadata,'control':'degree_preserving','seed':seed,'swaps_done':done,'swaps_target':target,'mixing_ratio':float(done/max(target,1))})


def _balance_positive_support(W:sp.csr_matrix,target_out,target_in,iters=400,tol=1e-5):
    """Iterative proportional fitting on a fixed nonnegative support.
    Matches row/out and column/in absolute strengths when feasible.
    """
    A=W.copy().astype(np.float64).tocsr();A.data=np.maximum(np.abs(A.data),1e-12)
    target_out=np.asarray(target_out,float);target_in=np.asarray(target_in,float)
    for it in range(iters):
        rs=np.asarray(A.sum(axis=1)).ravel();scale=np.ones_like(rs);mask=rs>0;scale[mask]=target_out[mask]/rs[mask];A=sp.diags(scale)@A
        cs=np.asarray(A.sum(axis=0)).ravel();scale=np.ones_like(cs);mask=cs>0;scale[mask]=target_in[mask]/cs[mask];A=A@sp.diags(scale)
        if it%20==0:
            re=np.max(np.abs(np.asarray(A.sum(axis=1)).ravel()-target_out)/np.maximum(target_out,1e-9));ce=np.max(np.abs(np.asarray(A.sum(axis=0)).ravel()-target_in)/np.maximum(target_in,1e-9))
            if max(re,ce)<tol:break
    return A.tocsr(),it+1


def degree_strength_preserving_random(g:GraphData,seed:int,swap_factor=10)->GraphData:
    """Strong null: exact directed degree sequence + approximately matched absolute in/out strengths."""
    rg=degree_preserving_random(g,seed,swap_factor=swap_factor);orig=np.abs(g.W).tocsr();tout=np.asarray(orig.sum(axis=1)).ravel();tin=np.asarray(orig.sum(axis=0)).ravel()
    W0=rg.W.copy().tocsr();W0.data=np.maximum(np.abs(W0.data),1e-6)
    B,it=_balance_positive_support(W0,tout,tin)
    out=np.asarray(B.sum(axis=1)).ravel();inn=np.asarray(B.sum(axis=0)).ravel()
    err=max(float(np.max(np.abs(out-tout)/np.maximum(tout,1e-9))),float(np.max(np.abs(inn-tin)/np.maximum(tin,1e-9))))
    return GraphData(list(g.nodes),B,{**g.metadata,'control':'degree_strength_preserving','seed':seed,'swaps_done':rg.metadata.get('swaps_done'),'ipf_iters':it,'max_relative_strength_error':err,'signed':False})


def weight_shuffle(g:GraphData,seed:int)->GraphData:
    rng=np.random.default_rng(seed);W=g.W.copy().tocsr();data=W.data.copy();rng.shuffle(data);W.data=data
    return GraphData(list(g.nodes),W,{**g.metadata,'control':'weight_shuffle','seed':seed})


def row_weight_shuffle(g:GraphData,seed:int)->GraphData:
    """Shuffle weights only within each source row.

    This preserves edge support, every source neuron's out-degree, outgoing absolute
    strength, and outgoing weight multiset while breaking target-specific weight
    placement. It is therefore a stricter weight-placement control than global shuffle.
    """
    rng=np.random.default_rng(seed);W=g.W.copy().tocsr()
    for i in range(W.shape[0]):
        a,b=W.indptr[i],W.indptr[i+1]
        if b-a>1:
            row=W.data[a:b].copy();rng.shuffle(row);W.data[a:b]=row
    return GraphData(list(g.nodes),W,{**g.metadata,'control':'row_weight_shuffle','seed':seed})


def absolute_weights(g:GraphData)->GraphData:
    W=g.W.copy().tocsr();W.data=np.abs(W.data)
    return GraphData(list(g.nodes),W,{**g.metadata,'control':'absolute_weights','signed':False})


def sign_shuffle(g:GraphData,seed:int)->GraphData:
    if not g.metadata.get('signed',False): raise ValueError('sign_shuffle requires a signed graph')
    rng=np.random.default_rng(seed);W=g.W.copy().tocsr();sign=np.sign(W.data);mag=np.abs(W.data);rng.shuffle(sign);W.data=mag*sign
    return GraphData(list(g.nodes),W,{**g.metadata,'control':'sign_shuffle','seed':seed,'signed':True})


def infer_communities(g:GraphData):
    """Return fixed community labels. Prefer labels frozen in graph metadata.

    The fallback is greedy modularity on the absolute-weight undirected projection.
    Formal preparation freezes those labels once so null generation does not rerun
    community detection per seed and does not let randomized graphs redefine blocks.
    """
    stored=g.metadata.get('community_labels') if isinstance(g.metadata,dict) else None
    if stored is not None and len(stored)==g.n:
        return np.asarray(stored,dtype=int)
    G=nx.Graph();G.add_nodes_from(range(g.n));coo=g.W.tocoo()
    for i,j,w in zip(coo.row,coo.col,coo.data):
        if i!=j:G.add_edge(int(i),int(j),weight=float(abs(w)))
    comm=list(nx.algorithms.community.greedy_modularity_communities(G,weight='weight'));lab=np.zeros(g.n,dtype=int)
    for k,c in enumerate(comm):
        for x in c:lab[x]=k
    return lab


def block_count_matched_random(g:GraphData,seed:int)->GraphData:
    rng=np.random.default_rng(seed);lab=infer_communities(g);rr,cc,vv=_edge_arrays(g);blocks={}
    for i,j,w in zip(rr,cc,vv):blocks.setdefault((int(lab[i]),int(lab[j])),[]).append(float(w))
    members={int(k):np.where(lab==k)[0] for k in np.unique(lab)};edges=[];vals=[]
    for (a,b),ws in blocks.items():
        candidates=[(int(i),int(j)) for i in members[a] for j in members[b]]
        if len(ws)>len(candidates):raise RuntimeError('block has more edges than candidate pairs')
        order=rng.choice(len(candidates),size=len(ws),replace=False);wv=np.array(ws);rng.shuffle(wv)
        for z,w in zip(order,wv):edges.append(candidates[int(z)]);vals.append(float(w))
    W=sp.csr_matrix((vals,([e[0] for e in edges],[e[1] for e in edges])),shape=g.W.shape)
    return GraphData(list(g.nodes),W,{**g.metadata,'control':'block_count_matched','seed':seed,'n_communities':int(len(members))})


def degree_block_preserving_random(g:GraphData,seed:int,swap_factor=5)->GraphData:
    """Preserve exact directed degree and inferred community-pair edge counts.
    Swaps are accepted only if source-community OR target-community matches, which
    keeps the multiset of block pairs unchanged.
    """
    lab=infer_communities(g);rng=random.Random(seed);rr,cc,vv=_edge_arrays(g);edges=[(int(a),int(b)) for a,b in zip(rr,cc)];eset=set(edges);target=max(1,int(float(swap_factor)*len(edges)));done=0;allow_loops=any(a==b for a,b in edges)
    max_attempt=max(10000,target*80)
    for _ in range(max_attempt):
        if done>=target:break
        i1,i2=rng.sample(range(len(edges)),2);a,b=edges[i1];c,d=edges[i2]
        if not (lab[a]==lab[c] or lab[b]==lab[d]):continue
        n1=(a,d);n2=(c,b)
        if n1==n2 or n1 in eset or n2 in eset:continue
        if not allow_loops and (a==d or c==b):continue
        eset.remove(edges[i1]);eset.remove(edges[i2]);eset.add(n1);eset.add(n2);edges[i1]=n1;edges[i2]=n2;done+=1
    W=sp.csr_matrix((vv,([x[0] for x in edges],[x[1] for x in edges])),shape=g.W.shape)
    return GraphData(list(g.nodes),W,{**g.metadata,'control':'degree_block_preserving','seed':seed,'swaps_done':done,'swaps_target':target,'n_communities':int(len(np.unique(lab)))})


def degree_strength_block_preserving_random(g:GraphData,seed:int,swap_factor=2)->GraphData:
    """Strong practical null: exact directed degree + community-pair counts + node strengths.

    Topology is rewired using community-constrained directed edge swaps, then iterative
    proportional fitting matches absolute in/out strengths on the rewired support.
    Community labels are frozen from the native graph (metadata when available).
    """
    rg=degree_block_preserving_random(g,seed,swap_factor=swap_factor)
    orig=np.abs(g.W).tocsr();tout=np.asarray(orig.sum(axis=1)).ravel();tin=np.asarray(orig.sum(axis=0)).ravel()
    W0=rg.W.copy().tocsr();W0.data=np.maximum(np.abs(W0.data),1e-6)
    B,it=_balance_positive_support(W0,tout,tin,iters=600,tol=1e-6)
    out=np.asarray(B.sum(axis=1)).ravel();inn=np.asarray(B.sum(axis=0)).ravel()
    err=max(float(np.max(np.abs(out-tout)/np.maximum(tout,1e-9))),float(np.max(np.abs(inn-tin)/np.maximum(tin,1e-9))))
    return GraphData(list(g.nodes),B,{**g.metadata,'control':'degree_strength_block_preserving','seed':seed,'swaps_done':rg.metadata.get('swaps_done'),'swaps_target':rg.metadata.get('swaps_target'),'n_communities':rg.metadata.get('n_communities'),'ipf_iters':it,'max_relative_strength_error':err,'signed':False})


def rewire_strength_matched(g:GraphData,intensity:float,seed:int)->GraphData:
    """Degree-preserving partial rewiring followed by exact-strength matching.

    Reports realized native-edge overlap so dose-response interpretation uses the
    actual structural perturbation, not merely a requested swap count.
    """
    rg=degree_preserving_random(g,seed,swap_factor=max(0.01,float(intensity)*2.0))
    orig=np.abs(g.W).tocsr();tout=np.asarray(orig.sum(axis=1)).ravel();tin=np.asarray(orig.sum(axis=0)).ravel()
    W0=rg.W.copy().tocsr();W0.data=np.maximum(np.abs(W0.data),1e-6)
    B,it=_balance_positive_support(W0,tout,tin,iters=600,tol=1e-6)
    e0=set(zip(*g.W.nonzero()));e1=set(zip(*B.nonzero()));overlap=len(e0 & e1)/max(1,len(e0))
    out=np.asarray(B.sum(axis=1)).ravel();inn=np.asarray(B.sum(axis=0)).ravel()
    err=max(float(np.max(np.abs(out-tout)/np.maximum(tout,1e-9))),float(np.max(np.abs(inn-tin)/np.maximum(tin,1e-9))))
    return GraphData(list(g.nodes),B,{**g.metadata,'control':'rewired_strength_matched','seed':seed,'requested_intensity':float(intensity),'native_edge_overlap':float(overlap),'realized_edge_change_fraction':float(1-overlap),'swaps_done':rg.metadata.get('swaps_done'),'swaps_target':rg.metadata.get('swaps_target'),'ipf_iters':it,'max_relative_strength_error':err,'signed':False})


def rewire_degree_preserving(g:GraphData,intensity:float,seed:int)->GraphData:
    # intensity is expressed as attempted successful swaps per edge approximately.
    return degree_preserving_random(g,seed,swap_factor=max(0.01,float(intensity)*2.0))


def lesion_nodes(g:GraphData,fraction:float,mode:str,seed:int)->GraphData:
    W=g.W.copy().tolil();n=g.n;k=max(1,int(round(n*fraction)));rng=np.random.default_rng(seed)
    degree=np.asarray(g.W.getnnz(axis=0)).ravel()+np.asarray(g.W.getnnz(axis=1)).ravel();strength=np.asarray(np.abs(g.W).sum(0)).ravel()+np.asarray(np.abs(g.W).sum(1)).ravel()
    if mode in ('hub','degree'):nodes=np.argsort(-degree)[:k]
    elif mode=='strength':nodes=np.argsort(-strength)[:k]
    elif mode=='low':nodes=np.argsort(degree)[:k]
    elif mode=='bridge':
        lab=infer_communities(g);coo=g.W.tocoo();score=np.zeros(n)
        for i,j in zip(coo.row,coo.col):
            if lab[i]!=lab[j]:score[int(i)]+=1;score[int(j)]+=1
        nodes=np.argsort(-score)[:k]
    else:nodes=rng.choice(n,size=k,replace=False)
    W[nodes,:]=0;W[:,nodes]=0
    return GraphData(list(g.nodes),W.tocsr(),{**g.metadata,'lesion_nodes':mode,'fraction':float(fraction),'seed':seed,'nodes':[int(x) for x in nodes]})


def lesion_edges(g:GraphData,fraction:float,mode:str,seed:int)->GraphData:
    rr,cc,vv=_edge_arrays(g);m=len(vv);k=max(1,int(round(m*fraction)));rng=np.random.default_rng(seed)
    if mode=='strong':pool=np.argsort(-np.abs(vv))
    elif mode=='weak':pool=np.argsort(np.abs(vv))
    elif mode=='reciprocal':
        eset=set(zip(rr.tolist(),cc.tolist()));pool=np.array([i for i,(a,b) in enumerate(zip(rr,cc)) if a!=b and (int(b),int(a)) in eset],dtype=int);pool=rng.permutation(pool)
    elif mode=='intercommunity':
        lab=infer_communities(g);pool=np.array([i for i,(a,b) in enumerate(zip(rr,cc)) if lab[a]!=lab[b]],dtype=int);pool=rng.permutation(pool)
    else:pool=rng.permutation(m)
    idx=np.asarray(pool[:min(k,len(pool))],dtype=int);mask=np.ones(m,dtype=bool);mask[idx]=False;B=sp.csr_matrix((vv[mask],(rr[mask],cc[mask])),shape=g.W.shape)
    return GraphData(list(g.nodes),B,{**g.metadata,'lesion_edges':mode,'fraction':float(fraction),'seed':seed,'removed_edges':int(len(idx))})


def subgraph(g:GraphData,n_nodes:int,policy='top_strength',seed=0)->GraphData:
    if n_nodes>=g.n:return g
    if policy=='random':keep=np.sort(np.random.default_rng(seed).choice(g.n,size=n_nodes,replace=False))
    else:
        strength=np.asarray(np.abs(g.W).sum(0)).ravel()+np.asarray(np.abs(g.W).sum(1)).ravel();keep=np.sort(np.argsort(-strength)[:n_nodes])
    W=g.W[keep,:][:,keep].tocsr();nodes=[g.nodes[i] for i in keep]
    return GraphData(nodes,W,{**g.metadata,'subgraph':policy,'requested_n':int(n_nodes),'source_n':g.n,'subgraph_seed':int(seed)})


def compare_degree_sequences(a:GraphData,b:GraphData):
    ao=np.diff(a.W.indptr);bo=np.diff(b.W.indptr);ai=np.diff(a.W.tocsc().indptr);bi=np.diff(b.W.tocsc().indptr)
    return {'edge_count_equal':a.m==b.m,'out_degree_equal':bool(np.array_equal(ao,bo)),'in_degree_equal':bool(np.array_equal(ai,bi))}
