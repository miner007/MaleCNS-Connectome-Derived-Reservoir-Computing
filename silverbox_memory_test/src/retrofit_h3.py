#!/usr/bin/env python3
"""H3 Retrofit: multi-seed readout retraining (seeds 0-9).

Pre-generates surrogate graphs (cached), then for each seed:
  - Re-randomizes Win/bias per seed (paired initialization across graphs)
  - Retrains Ridge readout on train
  - Computes RMSE on test_multisine

This is a NEW experiment (retrained readouts), NOT the original checkpoints.
"""
import os, sys, json, time, hashlib
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
ROOT = "/home/user/exp03_repro"
sys.path.insert(0, os.path.join(ROOT, "correction_v2_1"))

from src.esn import ESNFreeRun, compute_metrics
from src.graph import load_npz_graph, normalize_graph, GraphData, spectral_radius
from src.surrogates_exp03m import community_degree_swap_control, strength_match_ipf

FS = 610.35
N_INIT = 50
WARMUP = 200
SEEDS = list(range(10))
GRAPH_SEEDS = list(range(7000, 7020))

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    t0 = time.time()
    print("=== H3 Retrofit: Multi-seed readout retraining ===")
    
    # Load data
    z = np.load(os.path.join(ROOT, "silverbox_snls.npz"))
    U = 1e3 * (z["V1"] - z["V1"].mean())
    Y = 1e3 * (z["V2"] - z["V2"].mean())
    u_tr = U[40650:105711]
    y_tr = Y[40650:105711]
    u_te = U[105711:127399]
    y_te = Y[105711:127399]
    
    # Load MaleCNS graph
    mc_raw = load_npz_graph(os.path.join(ROOT, "malecns_top2048.npz"))
    labels = np.array(mc_raw.metadata.get("community_labels", []), dtype=int)
    
    # Load seed-7 MaleCNS for scaler params
    mc_s7 = ESNFreeRun.load(os.path.join(ROOT, "correction_v1/models/esn_malecns_s7.npz"))
    u_mean = float(mc_s7.scaler_u.mean_[0])
    u_scale = float(mc_s7.scaler_u.scale_[0])
    print(f"Scaler: u_mean={u_mean:.4f}, u_scale={u_scale:.4f}")
    
    # ---- Pre-generate and cache all graphs ----
    graph_cache_dir = os.path.join(OUT, "results", "graph_cache")
    os.makedirs(graph_cache_dir, exist_ok=True)
    
    graphs = {}
    # MaleCNS
    mc_norm = normalize_graph(mc_raw, target_radius=0.9, log_compress=True)
    graphs["malecns"] = mc_norm.W.astype(np.float64).tocsr()
    print(f"MaleCNS W: shape={mc_norm.W.shape}, nnz={mc_norm.W.nnz}")
    
    # Surrogates
    for g_seed in GRAPH_SEEDS:
        cache_path = os.path.join(graph_cache_dir, f"surr_{g_seed}.npz")
        if os.path.exists(cache_path):
            zc = np.load(cache_path)
            W = sp.csr_matrix((zc["data"], zc["indices"], zc["indptr"]), shape=tuple(zc["shape"]))
            graphs[f"surr_{g_seed}"] = W
        else:
            t_g = time.time()
            C, accepted = community_degree_swap_control(
                mc_raw.W, labels, seed=g_seed, swap_factor=10.0, strength_match=True)
            W = C.tocsr().astype(np.float64)
            r = spectral_radius(W)
            if r > 1e-12:
                W = W * (0.9 / r)
            graphs[f"surr_{g_seed}"] = W
            np.savez(cache_path, data=W.data, indices=W.indices, indptr=W.indptr,
                     shape=np.array(W.shape))
            print(f"  surr_{g_seed}: nnz={W.nnz}, gen_time={time.time()-t_g:.1f}s")
        print(f"Graphs cached: {len(graphs)}/21")
    
    # Pre-scale u
    u_tr_s = (u_tr - u_mean) / u_scale
    u_te_s = (u_te - u_mean) / u_scale
    
    # ---- Multi-seed H3 ----
    results = {}
    for s in SEEDS:
        results[s] = {}
        t_seed = time.time()
        rng = np.random.default_rng(s)
        n = 2048
        
        # MaleCNS
        Win_mc = rng.normal(0, 0.5, (n, 1))
        b_mc = rng.normal(0, 0.01, n)
        esn = ESNFreeRun(graphs["malecns"], Win_mc, b_mc, leak=0.5)
        H = esn._advance(u_tr_s, np.zeros(n))
        rd = Ridge(alpha=1.0).fit(H[WARMUP:], y_tr[WARMUP:])
        h0 = H[-1]
        H_te = esn._advance(u_te_s, h0)
        y_pred = rd.predict(H_te)
        diff = y_pred[N_INIT:] - y_te[N_INIT:]
        rmse_mc = float(np.sqrt(np.mean(diff ** 2)))
        results[s]["malecns"] = rmse_mc
        
        # Surrogates
        surr_rmses = []
        for g_seed in GRAPH_SEEDS:
            key = f"surr_{g_seed}"
            Win_su = rng.normal(0, 0.5, (n, 1))
            b_su = rng.normal(0, 0.01, n)
            esn_su = ESNFreeRun(graphs[key], Win_su, b_su, leak=0.5)
            H_su = esn_su._advance(u_tr_s, np.zeros(n))
            rd_su = Ridge(alpha=1.0).fit(H_su[WARMUP:], y_tr[WARMUP:])
            h0_su = H_su[-1]
            H_te_su = esn_su._advance(u_te_s, h0_su)
            y_pred_su = rd_su.predict(H_te_su)
            diff_su = y_pred_su[N_INIT:] - y_te[N_INIT:]
            surr_rmses.append(float(np.sqrt(np.mean(diff_su ** 2))))
        
        results[s]["surr_rmses"] = surr_rmses
        results[s]["surr_mean"] = float(np.mean(surr_rmses))
        results[s]["surr_std"] = float(np.std(surr_rmses, ddof=1))
        results[s]["diff"] = rmse_mc - float(np.mean(surr_rmses))
        
        print(f"Seed {s}: MC={rmse_mc:.3f}, SurrMean={np.mean(surr_rmses):.3f}, "
              f"diff={results[s]['diff']:+.3f} mV ({time.time()-t_seed:.0f}s)")
    
    # Save
    out = {
        "description": "H3 retrofit: multi-seed readout retraining (seeds 0-9)",
        "note": "NEW experiment. Win/bias re-randomized per seed. Graph W fixed. "
                "Scaler shared from seed-7 MaleCNS checkpoint. "
                "NOT the original checkpoints — labeled as new configuration.",
        "seeds": SEEDS,
        "n_surrogates": len(GRAPH_SEEDS),
        "results": {str(s): v for s, v in results.items()},
        "runtime_s": round(time.time() - t0, 1),
    }
    json_path = os.path.join(OUT, "results", "H3_RETROFIT_MULTI_SEED.json")
    json.dump(out, open(json_path, "w"), indent=1)
    print(f"\nSaved: {json_path}")
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f} min)")

if __name__ == "__main__":
    main()
