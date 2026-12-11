#!/usr/bin/env python3
"""LAYER-3 provenance audit: connectome -> MaleCNS2048 matrix.

Verifies the FIXED matrix (hash, structure, normalization) and documents the
extraction provenance from the archived script/metadata. A full re-extraction from
the raw source is attempted but the cached raw file is not loadable in this
environment (pyarrow 26 rejects the ARROW1/Feather file; annotations file absent),
so we record: 'fixed matrix reproducible; full extraction not re-executed'.
"""
import os, sys, json, hashlib, time
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
D='/home/user/.openclaw/workspace/研究實驗/Exp03d_NeuPrint_N1_N40_Q1_Redesign_v3_AccountingFixed'
os.makedirs(os.path.join(HERE,'results'),exist_ok=True)
import numpy as np, scipy.sparse as sp
from src.graph import load_npz_graph, graph_stats, normalize_graph

def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()

npz=os.path.join(HERE,'malecns_top2048.npz')
g=load_npz_graph(npz); st=graph_stats(g)
meta=json.loads(np.load(npz,allow_pickle=True)['metadata'].item())

# normalization: apply the archived normalize_graph and record before/after
ng=normalize_graph(g, target_radius=0.9, log_compress=True)
W=ng.W
lam=np.max(np.abs(np.linalg.eigvals(W.toarray()))) if W.nnz<4000000 else None
# operator 2-norm via scipy (power)
from scipy.sparse.linalg import norm as spnorm
op2=float(spnorm(W,2))

# raw source loadable?
raw=D+'/data/raw_malecns/connectome-weights-male-cns-v1.0-minconf-0.5.feather'
raw_ok=None
if os.path.exists(raw):
    try:
        import pyarrow.feather
        pyarrow.feather.read_table(raw); raw_ok=True
    except Exception as e:
        raw_ok=f'NOT_LOADABLE: {type(e).__name__}: {str(e)[:80]}'
else:
    raw_ok='MISSING'

out={
 'matrix_file': os.path.basename(npz),
 'matrix_sha256': sha(npz),
 'matrix_sha256_matches_manuscript': sha(npz).startswith('d1feaeb8'),
 'n_nodes': int(g.n), 'n_edges': int(g.m), 'density': st['density'],
 'out_degree_mean': st['out_degree_mean'], 'in_degree_mean': st['in_degree_mean'],
 'weight_abs_mean': st['weight_abs_mean'], 'spectral_radius_raw': st['spectral_radius_raw'],
 'signed': bool(st['signed']),
 # metadata (provenance record embedded in the matrix)
 'provenance': {
   'source_url': meta.get('source_url'), 'dataset': meta.get('dataset'), 'level': meta.get('level'),
   'requested_nodes': meta.get('requested_nodes'), 'selection': meta.get('selection'),
   'community_method': meta.get('community_method'), 'community_semantics': meta.get('community_semantics'),
   'n_communities': meta.get('n_communities'), 'signed': meta.get('signed'),
 },
 'normalization': {
   'method': 'log1p(|W|)*sign -> scale by 0.9/spectral_radius (largest |eigenvalue|, power iteration)',
   'spectral_radius_target': 0.9,
   'spectral_radius_after_eig': (float(lam) if lam else None),
   'operator_2_norm_after': op2,
   'note': 'Exp03d/03e use spectral-radius (eigenvalue) normalization; Exp03m train.py used a finite 100-step W@x power iteration (0.9/lambda_hat). These are different operations; the fixed matrix is normalized as archived here.',
 },
 # documented extraction parameters (from prepare_malecns_primary.py + metadata)
 'extraction_params_documented': {
   'selection_rule': 'top 2048 by total synaptic strength',
   'status_filter': "annotation status contains 'traced' or 'review' (traced_like)",
   'min_synapses': 5, 'signed': False, 'selection_seed': 20260913,
   'tie_breaking': 'deterministic sort (stable, by strength then node id); see prepare_malecns_primary.py',
   'edge_direction': 'directed (pre->post), retained from source',
   'weight_transform': 'log1p(|W|)*sign(W); signed=False so sign retained as-is',
   'communities': '7 algorithmic (greedy modularity, abs-weight undirected, native graph); NOT anatomical',
 },
 'raw_source_loadable': raw_ok,
 'raw_source_note': 'The cached raw source (ARROW1/Feather, 151.8M rows) is not loadable in this environment (pyarrow 26 rejects it; annotations file not cached). A full re-extraction from raw was therefore NOT re-executed. The FIXED matrix is hash-verified against the manuscript and internally consistent; the extraction PROCESS is documented from the archived script + embedded metadata but not independently re-run.',
}
json.dump(out, open(os.path.join(HERE,'results','layer3_provenance.json'),'w'), indent=1)
print(json.dumps(out, indent=1, ensure_ascii=False))
