"""
Exp03e v7.2 surrogates (carried over unchanged from v7.1).

load_csr_npz / strength_match_ipf / community_degree_swap_control /
community_block_stub_control / structural_audit / louvain_labels are identical
to v7.1 so the surrogate C (matched degree/swap control of MaleCNS W) is
exactly the same object as in v7.1.
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp

def load_csr_npz(path):
    z = np.load(path, allow_pickle=True)
    return sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape'].tolist()))

def louvain_labels(W, seed=39040):
    import networkx as nx
    A = np.abs(W).tocsr(); coo = A.tocoo()
    g = nx.Graph(); g.add_nodes_from(range(W.shape[0]))
    for i, j, w in zip(coo.row, coo.col, coo.data):
        if i == j: continue
        if g.has_edge(int(i), int(j)): g[int(i)][int(j)]['weight'] += float(w)
        else: g.add_edge(int(i), int(j), weight=float(w))
    comms = nx.algorithms.community.louvain_communities(g, weight='weight', seed=seed)
    labels = np.empty(W.shape[0], dtype=np.int32)
    for k, c in enumerate(comms):
        for n in c: labels[n] = k
    return labels

def strength_match_ipf(topology, target_W, iterations=50, eps=1e-9):
    A = topology.tocsr().astype(np.float64).copy(); A.data = np.ones_like(A.data)
    T = target_W.tocsr().astype(np.float64)
    target_in = np.asarray(np.abs(T).sum(axis=1)).ravel(); target_out = np.asarray(np.abs(T).sum(axis=0)).ravel()
    for _ in range(iterations):
        rs = np.asarray(A.sum(axis=1)).ravel(); rf = np.divide(target_in, rs + eps, out=np.ones_like(rs), where=rs > 0); A = sp.diags(rf) @ A
        cs = np.asarray(A.sum(axis=0)).ravel(); cf = np.divide(target_out, cs + eps, out=np.ones_like(cs), where=cs > 0); A = A @ sp.diags(cf)
    Tc = T.tocsc(); sgn = np.ones(T.shape[1], dtype=float)
    for j in range(T.shape[1]):
        d = Tc.data[Tc.indptr[j]:Tc.indptr[j+1]]
        if len(d): sgn[j] = 1 if np.sum(np.sign(d)) >= 0 else -1
    C = A.tocoo(); C.data *= sgn[C.col]
    return C.tocsr()

def community_block_stub_control(W, labels, seed=0, strength_match=True):
    """Directed multigraph-stub null constrained by source/target community block.
    Before sparse coalescing it preserves each node's source/out stub count, target/in stub count,
    and community-pair edge counts. Duplicate edges/self loops may occur and are audited.
    """
    coo = W.tocoo(); rng = np.random.default_rng(seed)
    src = coo.col.copy(); dst = coo.row.copy(); new_dst = dst.copy()
    blocks = {}
    for idx, (s, t) in enumerate(zip(src, dst)):
        key = (int(labels[s]), int(labels[t])); blocks.setdefault(key, []).append(idx)
    for ids in blocks.values():
        ids = np.asarray(ids, dtype=np.int64); vals = dst[ids].copy(); rng.shuffle(vals); new_dst[ids] = vals
    topo = sp.coo_matrix((np.ones(len(src), np.float64), (new_dst, src)), shape=W.shape).tocsr(); topo.sum_duplicates()
    if strength_match: return strength_match_ipf(topo, W)
    return topo

def community_degree_swap_control(W, labels, seed=0, swap_factor=5.0, strength_match=True):
    """Directed simple-graph double-edge swaps constrained to the same source-community and target-community blocks.
    Preserves every node's in/out degree exactly and preserves the community-pair edge-count matrix exactly.
    Self-loops/duplicate edges are rejected.
    """
    coo = W.tocoo(); src = coo.col.astype(np.int32).copy(); dst = coo.row.astype(np.int32).copy(); rng = np.random.default_rng(seed)
    groups = {}
    for i, (s, t) in enumerate(zip(src, dst)):
        groups.setdefault((int(labels[s]), int(labels[t])), []).append(i)
    edge_set = set((int(s), int(t)) for s, t in zip(src, dst))
    attempts = int(max(1, swap_factor * len(src))); accepted = 0
    valid_groups = [np.asarray(v, dtype=np.int64) for v in groups.values() if len(v) >= 2]
    weights = np.array([len(g) for g in valid_groups], float); weights /= weights.sum()
    for _ in range(attempts):
        g = valid_groups[int(rng.choice(len(valid_groups), p=weights))]
        i, j = rng.choice(g, 2, replace=False); s1, t1 = int(src[i]), int(dst[i]); s2, t2 = int(src[j]), int(dst[j])
        if s1 == s2 or t1 == t2: continue
        n1 = (s1, t2); n2 = (s2, t1)
        if s1 == t2 or s2 == t1 or n1 in edge_set or n2 in edge_set: continue
        edge_set.remove((s1, t1)); edge_set.remove((s2, t2)); edge_set.add(n1); edge_set.add(n2)
        dst[i], dst[j] = t2, t1; accepted += 1
    topo = sp.csr_matrix((np.ones(len(src), np.float64), (dst, src)), shape=W.shape)
    C = strength_match_ipf(topo, W) if strength_match else topo
    return C, accepted

def structural_audit(native, ctrl, labels):
    def degs(A):
        return np.diff(A.tocsc().indptr), np.diff(A.tocsr().indptr)
    no, ni = degs(native); co, ci = degs(ctrl)
    ns_out = np.asarray(np.abs(native).sum(axis=0)).ravel(); cs_out = np.asarray(np.abs(ctrl).sum(axis=0)).ravel()
    ns_in = np.asarray(np.abs(native).sum(axis=1)).ravel(); cs_in = np.asarray(np.abs(ctrl).sum(axis=1)).ravel()
    def rel(a, b): return float(np.mean(np.abs(a - b) / (np.abs(a) + 1e-9)))
    def block_counts(A):
        c = A.tocoo(); d = {}
        for s, t in zip(c.col, c.row): d[(int(labels[s]), int(labels[t]))] = d.get((int(labels[s]), int(labels[t])), 0) + 1
        return d
    b1, b2 = block_counts(native), block_counts(ctrl); keys = set(b1) | set(b2)
    block_l1 = sum(abs(b1.get(k, 0) - b2.get(k, 0)) for k in keys) / max(1, sum(b1.values()))
    return {
        'native_nnz': int(native.nnz), 'control_nnz': int(ctrl.nnz),
        'out_degree_mean_abs_diff': float(np.mean(np.abs(no - co))),
        'in_degree_mean_abs_diff': float(np.mean(np.abs(ni - ci))),
        'out_strength_mean_relative_error': rel(ns_out, cs_out),
        'in_strength_mean_relative_error': rel(ns_in, cs_in),
        'community_block_edge_l1_fraction': float(block_l1)
    }
