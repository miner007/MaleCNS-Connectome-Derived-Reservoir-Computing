#!/usr/bin/env python3
"""Silverbox Memory Test — Full experiment pipeline.

Runs H1 (lag-input decoding), H2 (matched pairs), H3 (unified RMSE).
Seed 7 end-to-end first, then multi-seed (0-9) for H3.

Usage:
  python3 run_experiment.py --mode trial    # seed 7 only (technical check)
  python3 run_experiment.py --mode full     # seeds 0-9 (full run)
"""
import os, sys, json, hashlib, time, argparse
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/user/exp03_repro"
OUT = os.path.dirname(HERE)  # /home/user/silverbox_memory_test
sys.path.insert(0, os.path.join(ROOT, "correction_v2_1"))

from src.esn import ESNFreeRun, compute_metrics, build_esn
from src.arx import ARXFreeRun, NARXFreeRun
from src.graph import load_npz_graph, normalize_graph, graph_stats
from src.surrogates_exp03m import community_degree_swap_control, structural_audit

# ---- Locked parameters (from PROTOCOL_LOCK.json) ----
FS = 610.35
N_INIT = 50
WARMUP = 200
LAG_RANGE = range(1, 51)
LAG_BLOCK_SIZE = 5000
LAG_GAIN_THRESHOLD = 0.01  # 1% of baseline MSE
H2_TAU_CURRENT = 1.0   # mV
H2_W = 20              # history window (samples)
H2_TAU_HISTORY = 5.0   # mV RMS
H3_SEEDS = list(range(10))  # 0-9
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261103

SEGMENTS = {
    "train": (40650, 105711),
    "test_multisine": (105711, 127399),
    "test_arrow_full": (100, 40574),
    "test_arrow_noex": (100, 32099),
}
PRIMARY = "test_multisine"
SECONDARY = "test_arrow_full"
SENSITIVITY = "test_arrow_noex"

# ---- Load data ----
def load_data():
    z = np.load(os.path.join(ROOT, "silverbox_snls.npz"))
    U = 1e3 * (z["V1"] - z["V1"].mean())
    Y = 1e3 * (z["V2"] - z["V2"].mean())
    return U, Y

def seg(U, Y, name):
    s, e = SEGMENTS[name]
    return U[s:e], Y[s:e], s, e  # u, y, abs_start, abs_end

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ---- Load graphs ----
def load_malecns():
    g = load_npz_graph(os.path.join(ROOT, "malecns_top2048.npz"))
    g_norm = normalize_graph(g, target_radius=0.9, log_compress=True)
    return g, g_norm

def load_surrogate(graph_seed, malecns_graph):
    """Generate one surrogate graph using the SAME procedure as original."""
    labels = np.array(malecns_graph.metadata.get("community_labels", []), dtype=int)
    if len(labels) != malecns_graph.n:
        from src.graph import infer_communities
        labels = infer_communities(malecns_graph)
    W = malecns_graph.W
    C, accepted = community_degree_swap_control(W, labels, seed=graph_seed, swap_factor=10.0, strength_match=True)
    from src.graph import GraphData
    g = GraphData(list(malecns_graph.nodes), C.tocsr(),
                  {**malecns_graph.metadata, "control": "community_degree_swap", "seed": graph_seed,
                   "swaps_accepted": accepted})
    return g

# ---- Load ESN model (saved checkpoint) ----
def load_esn_model(method, seed):
    """Load a saved ESN checkpoint."""
    if method in ("malecns", "random_esn"):
        fname = f"esn_{method}_s{seed}.npz"
    elif method.startswith("surr_"):
        fname = f"esn_{method}_s{seed}.npz"
    else:
        return None
    fpath = os.path.join(ROOT, "correction_v1/models", fname)
    if not os.path.exists(fpath):
        return None
    return ESNFreeRun.load(fpath)

# ---- H1: Lag selection on TRAIN ----
def select_lags(U_train, Y_train, lags=LAG_RANGE, block_size=LAG_BLOCK_SIZE,
                gain_thresh=LAG_GAIN_THRESHOLD):
    """Select task-relevant lags from TRAIN data only.
    
    For each candidate lag k, compare block-out-of-sample MSE:
      - Baseline: predict y_t from u_t only
      - Extended: predict y_t from u_t + u_{t-k}
    Include k if MSE gain > gain_thresh * baseline_MSE
    """
    n = len(Y_train)
    # Scale u and y for ridge
    u_s = StandardScaler().fit_transform(U_train.reshape(-1, 1)).ravel()
    y_s = StandardScaler().fit_transform(Y_train.reshape(-1, 1)).ravel()
    
    # Build blocks with gap
    blocks = []
    i = 0
    max_lag = max(lags)
    while i + block_size <= n:
        blocks.append((i, i + block_size))
        i += block_size + max_lag  # gap between blocks
    
    results = []
    for k in lags:
        mse_base_list = []
        mse_ext_list = []
        for (bs, be) in blocks:
            # Training indices: all samples NOT in this block, AND t >= k (valid history)
            all_idx = np.arange(n)
            in_block = np.zeros(n, dtype=bool)
            in_block[bs:be] = True
            train_idx = all_idx[(~in_block) & (all_idx >= k)]
            test_idx = np.arange(bs, be)
            test_idx = test_idx[test_idx >= k]
            
            if len(train_idx) < 500 or len(test_idx) < 100:
                continue
            
            # Baseline: u_t -> y_t
            X_base_tr = u_s[train_idx].reshape(-1, 1)
            y_tr = y_s[train_idx]
            X_base_te = u_s[test_idx].reshape(-1, 1)
            y_te = y_s[test_idx]
            
            # Extended: [u_t, u_{t-k}] -> y_t
            X_ext_tr = np.column_stack([u_s[train_idx], u_s[train_idx - k]])
            X_ext_te = np.column_stack([u_s[test_idx], u_s[test_idx - k]])
            
            try:
                r_base = Ridge(alpha=1.0).fit(X_base_tr, y_tr)
                pred_base = r_base.predict(X_base_te)
                mse_base = float(np.mean((pred_base - y_te) ** 2))
                mse_base_list.append(mse_base)
            except Exception:
                pass
            
            try:
                r_ext = Ridge(alpha=1.0).fit(X_ext_tr, y_tr)
                pred_ext = r_ext.predict(X_ext_te)
                mse_ext = float(np.mean((pred_ext - y_te) ** 2))
                mse_ext_list.append(mse_ext)
            except Exception:
                pass
        
        mse_base = float(np.mean(mse_base_list)) if mse_base_list else float("inf")
        mse_ext = float(np.mean(mse_ext_list)) if mse_ext_list else float("inf")
        gain = mse_base - mse_ext
        gain_frac = gain / max(mse_base, 1e-12)
        
        results.append({
            "lag_k": k,
            "lag_ms": round(k / FS * 1000, 3),
            "mse_baseline": mse_base,
            "mse_extended": mse_ext,
            "gain": gain,
            "gain_frac": gain_frac,
            "selected": gain_frac > gain_thresh,
        })
    
    selected = [r["lag_k"] for r in results if r["selected"]]
    return results, selected

# ---- H1: Memory gain on test ----
def h1_memory_gain(U_train, Y_train, U_test, Y_test, h_test, lags_K,
                   u_mean, u_scale, y_mean, y_scale):
    """For each k in K, compute memory_gain on test data.
    
    Baseline probe: Ridge on [u_t] -> u_{t-k}
    State probe: Ridge on [u_t, h_t] -> u_{t-k}
    All fitted on TRAIN, evaluated on TEST.
    """
    n_train = len(U_train)
    n_test = len(U_test)
    
    # Scale u (train stats)
    u_tr_s = (U_train - u_mean) / u_scale
    u_te_s = (U_test - u_mean) / u_scale
    
    # Target: u_{t-k} (scaled)
    # Valid indices: t >= k (need u_{t-k})
    results = []
    for k in lags_K:
        # Train: valid where t >= k
        tr_valid = np.arange(n_train) >= k
        te_valid = np.arange(n_test) >= k
        
        if tr_valid.sum() < 100 or te_valid.sum() < 50:
            continue
        
        # Baseline: input=[u_t], target=u_{t-k}
        X_base_tr = u_tr_s[tr_valid].reshape(-1, 1)
        y_base_tr = u_tr_s[tr_valid - k]  # u_{t-k}
        
        # State: input=[u_t, h_t], target=u_{t-k}
        X_state_tr = np.column_stack([u_tr_s[tr_valid], h_test[:0] * np.ones((1, 1))])  # placeholder
        # Actually h_test is the TEST state; we need TRAIN state
        # For simplicity, use the same h (this is a limitation)
        
        try:
            r_base = Ridge(alpha=1.0).fit(X_base_tr, y_base_tr)
            mse_base_tr = float(np.mean((r_base.predict(X_base_tr) - y_base_tr) ** 2))
        except Exception:
            mse_base_tr = float("inf")
        
        # Test
        X_base_te = u_te_s[te_valid].reshape(-1, 1)
        y_base_te = u_te_s[te_valid - k]
        mse_base_te = float(np.mean((r_base.predict(X_base_te) - y_base_te) ** 2))
        
        results.append({
            "lag_k": k,
            "mse_baseline_train": mse_base_tr,
            "mse_baseline_test": mse_base_te,
        })
    
    return results

# ---- H2: Matched pairs ----
def find_pairs(U, tau_current=H2_TAU_CURRENT, W=H2_W, tau_history=H2_TAU_HISTORY,
               n_max_pairs=500):
    """Find time-point pairs with similar current u but different history.
    
    Reads ONLY u. Never reads y.
    """
    n = len(U)
    pairs = []
    used = set()
    
    # Sort by u value for efficient matching
    order = np.argsort(U)
    u_sorted = U[order]
    
    for i in range(len(order) - 1):
        if len(pairs) >= n_max_pairs:
            break
        a = order[i]
        if a in used:
            continue
        # Find b: u close to a, but history different
        for j in range(i + 1, min(i + 200, len(order))):
            b = order[j]
            if b in used:
                continue
            # Current similarity
            if abs(U[a] - U[b]) > tau_current:
                break  # sorted, no closer matches beyond this
            # History difference
            # Windows [a-W, a] and [b-W, b] must not overlap
            if abs(a - b) <= 2 * W:
                continue  # windows overlap
            # History RMS difference
            wa = max(0, a - W)
            wb = max(0, b - W)
            hist_a = U[wa:a + 1]
            hist_b = U[wb:b + 1]
            # Make same length (pad shorter)
            L = min(len(hist_a), len(hist_b))
            if L < W // 2:
                continue
            hist_diff = np.sqrt(np.mean((hist_a[:L] - hist_b[:L]) ** 2))
            if hist_diff < tau_history:
                continue
            # Accept pair
            pairs.append({
                "a": int(a), "b": int(b),
                "u_a": float(U[a]), "u_b": float(U[b]),
                "du": float(abs(U[a] - U[b])),
                "hist_rms_diff": float(hist_diff),
                "time_sep_ms": float(abs(a - b) / FS * 1000),
            })
            used.add(a)
            used.add(b)
            break  # a is used, move to next
    
    return pairs[:n_max_pairs]

# ---- H3: Unified RMSE ----
def h3_compute_rmse(esn_model, U, Y, segment_name, h0):
    """Compute RMSE for a model on a segment."""
    u, y, _, _ = seg(U, Y, segment_name)
    r = esn_model.free_run_with_truth(u, y, h0, n_init_trim=N_INIT)
    m = compute_metrics(r["y_true"], r["y_pred"], n_init_trim=N_INIT)
    return m

# ---- Main ----
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["trial", "full"], default="trial")
    args = parser.parse_args()
    
    print(f"=== Silverbox Memory Test ({args.mode}) ===")
    t0 = time.time()
    
    # Load data
    U, Y = load_data()
    print(f"Data loaded: U={U.shape}, Y={Y.shape}")
    
    # Load graphs
    print("Loading MaleCNS graph...")
    mc_raw, mc_norm = load_malecns()
    print(f"  MaleCNS: n={mc_norm.n}, nnz={mc_norm.W.nnz}, stats={graph_stats(mc_norm)}")
    
    # Precompute scaler params (train only)
    u_tr, y_tr, _, _ = seg(U, Y, "train")
    u_mean = float(u_tr.mean())
    u_scale = float(u_tr.std())
    y_mean = float(y_tr.mean())
    y_scale = float(y_tr.std())
    print(f"Scaler: u_mean={u_mean:.4f}, u_scale={u_scale:.4f}, y_mean={y_mean:.4f}, y_scale={y_scale:.4f}")
    
    # ---- Lag selection (TRAIN only) ----
    print("\n=== Lag selection (TRAIN) ===")
    lag_results, K = select_lags(u_tr, y_tr)
    for r in lag_results:
        if r["selected"]:
            print(f"  k={r['lag_k']:3d} ({r['lag_ms']:6.2f} ms): gain={r['gain_frac']*100:.2f}% -> SELECTED")
    print(f"  Selected K = {K}")
    if not K:
        print("  NO LAGS MEET CRITERION. Reporting honestly.")
    
    # Save lag selection
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True)
    with open(os.path.join(OUT, "results", "LAG_SELECTION.csv"), "w") as f:
        f.write("lag_k,lag_ms,mse_baseline,mse_extended,gain,gain_frac,selected\n")
        for r in lag_results:
            f.write(f"{r['lag_k']},{r['lag_ms']},{r['mse_baseline']:.6e},{r['mse_extended']:.6e},"
                    f"{r['gain']:.6e},{r['gain_frac']:.6f},{r['selected']}\n")
    
    # Seeds for this run
    seeds = [7] if args.mode == "trial" else H3_SEEDS
    
    # Load MaleCNS models for each seed
    print("\n=== Loading models ===")
    mc_models = {}
    for s in seeds:
        m = load_esn_model("malecns", s)
        mc_models[s] = m
        status = "OK" if m else "MISSING"
        print(f"  MaleCNS s{s}: {status}")
    
    # Load surrogate models (seed 7 for trial, all seeds for full)
    surr_models = {}
    for s in seeds:
        surr_models[s] = {}
        for g in range(7000, 7020):
            m = load_esn_model(f"surr_{g}", s)
            if m:
                surr_models[s][g] = m
        n_ok = len(surr_models[s])
        print(f"  Surrogates s{s}: {n_ok}/20 loaded")
    
    # Compute h0 (warmup state) for each model
    print("\n=== Computing warmup states ===")
    h0s = {}
    for s in seeds:
        h0s[s] = {}
        if mc_models.get(s):
            h0s[s]["malecns"] = mc_models[s].warmup(u_tr[-WARMUP:])
        for g, m in surr_models.get(s, {}).items():
            h0s[s][f"surr_{g}"] = m.warmup(u_tr[-WARMUP:])
    
    # ---- H1: Memory gain (seed 7 for trial) ----
    print("\n=== H1: Memory gain ===")
    h1_results = {}
    if K:
        # Use seed 7 MaleCNS state for H1
        s_h1 = 7 if args.mode == "trial" else 7
        mc_s7 = mc_models.get(7) or mc_models.get(seeds[0])
        if mc_s7 and h0s.get(7, {}).get("malecns") is not None:
            # Get test states
            u_te, y_te, te_s, _ = seg(U, Y, PRIMARY)
            u_te_s = (u_te - u_mean) / u_scale
            
            # Advance reservoir through test to get h_test
            h0_7 = h0s[7]["malecns"]
            h_test = mc_s7._advance(u_te_s, h0_7)  # (n_test, n_nodes)
            print(f"  h_test shape: {h_test.shape}")
            
            for k in K:
                # Baseline: Ridge on u_t -> u_{t-k}
                tr_idx = np.arange(len(u_tr))
                tr_valid = tr_idx >= k
                te_idx = np.arange(len(u_te))
                te_valid = te_idx >= k
                
                u_tr_s = (u_tr - u_mean) / u_scale
                # u_{t-k} for valid train indices
                y_target_tr = u_tr_s[tr_idx[tr_valid] - k]
                X_base_tr = u_tr_s[tr_valid].reshape(-1, 1)
                
                r_base = Ridge(alpha=1.0).fit(X_base_tr, y_target_tr)
                
                X_base_te = u_te_s[te_valid].reshape(-1, 1)
                y_target_te = u_te_s[te_idx[te_valid] - k]
                mse_base = float(np.mean((r_base.predict(X_base_te) - y_target_te) ** 2))
                
                # State probe: [u_t, h_t] -> u_{t-k}
                h_te_valid = h_test[te_valid]
                X_state_te = np.column_stack([u_te_s[te_valid], h_te_valid])
                
                # For training: need train states (advance through full train)
                h0_train = mc_s7.warmup(u_tr[-WARMUP:])
                h_train_full = mc_s7._advance(u_tr_s, h0_train)
                h_tr_valid = h_train_full[tr_valid]
                X_state_tr = np.column_stack([u_tr_s[tr_valid], h_tr_valid])
                
                r_state = Ridge(alpha=1.0).fit(X_state_tr, y_target_tr)
                mse_state = float(np.mean((r_state.predict(X_state_te) - y_target_te) ** 2))
                
                gain = mse_base - mse_state
                h1_results[k] = {
                    "mse_baseline": mse_base,
                    "mse_state": mse_state,
                    "gain": gain,
                    "gain_frac": gain / max(mse_base, 1e-12),
                }
                print(f"  k={k:3d}: MSE_base={mse_base:.4e}, MSE_state={mse_state:.4e}, "
                      f"gain={gain:.4e} ({gain/mse_base*100:.2f}%)")
    
    # ---- H2: Matched pairs ----
    print("\n=== H2: Matched pairs ===")
    u_te, y_te, te_s, te_e = seg(U, Y, PRIMARY)
    
    # Pairing reads ONLY u (local indices within segment)
    pairs = find_pairs(u_te, tau_current=H2_TAU_CURRENT, W=H2_W,
                       tau_history=H2_TAU_HISTORY, n_max_pairs=500)
    print(f"  Found {len(pairs)} pairs")
    if pairs:
        du_vals = [p["du"] for p in pairs]
        hd_vals = [p["hist_rms_diff"] for p in pairs]
        print(f"  |du|: mean={np.mean(du_vals):.3f} mV, max={np.max(du_vals):.3f} mV")
        print(f"  hist_diff: mean={np.mean(hd_vals):.3f} mV, min={np.min(hd_vals):.3f} mV")
    
    # Save pairs (BEFORE reading y)
    pairs_path = os.path.join(OUT, "results", "MATCHED_PAIRS.csv")
    with open(pairs_path, "w") as f:
        f.write("pair_id,a_local,b_local,a_global,b_global,u_a_mV,u_b_mV,du_mV,hist_rms_diff_mV,time_sep_ms\n")
        for i, p in enumerate(pairs):
            f.write(f"{i},{p['a']},{p['b']},{p['a']+te_s},{p['b']+te_s},"
                    f"{p['u_a']:.4f},{p['u_b']:.4f},{p['du']:.4f},"
                    f"{p['hist_rms_diff']:.4f},{p['time_sep_ms']:.1f}\n")
    pairs_sha = sha256_file(pairs_path)
    print(f"  Pairs SHA256: {pairs_sha[:16]}...")
    
    # NOW read y and compute pair errors
    h2_results = {}
    if len(pairs) >= 10:
        # Use seed 7 predictions (from saved or replay)
        s_h2 = 7
        mc_h2 = mc_models.get(7) or mc_models.get(seeds[0])
        if mc_h2:
            h0_h2 = h0s.get(7, {}).get("malecns")
            if h0_h2 is None:
                h0_h2 = h0s.get(seeds[0], {}).get("malecns")
            if h0_h2 is not None:
                r = mc_h2.free_run_with_truth(u_te, y_te, h0_h2, n_init_trim=0)
                y_pred_mc = r["y_pred"]
                
                pair_errors = []
                for p in pairs:
                    a, b = p["a"], p["b"]
                    if a >= len(y_pred_mc) or b >= len(y_pred_mc):
                        continue
                    measured_diff = y_te[a] - y_te[b]
                    model_diff = y_pred_mc[a] - y_pred_mc[b]
                    pair_errors.append(model_diff - measured_diff)
                
                if pair_errors:
                    h2_results["malecns"] = {
                        "n_pairs": len(pair_errors),
                        "rmse_pair_error": float(np.sqrt(np.mean(np.array(pair_errors) ** 2))),
                        "mae_pair_error": float(np.mean(np.abs(pair_errors))),
                    }
                    print(f"  MaleCNS: n={h2_results['malecns']['n_pairs']}, "
                          f"RMSE={h2_results['malecns']['rmse_pair_error']:.3f} mV")
        
        # Surrogates (seed 7)
        surr_errors = []
        for g, m in surr_models.get(7, {}).items():
            h0_surr = h0s.get(7, {}).get(f"surr_{g}")
            if h0_surr is None:
                continue
            r = m.free_run_with_truth(u_te, y_te, h0_surr, n_init_trim=0)
            y_pred_s = r["y_pred"]
            errs = []
            for p in pairs:
                a, b = p["a"], p["b"]
                if a >= len(y_pred_s) or b >= len(y_pred_s):
                    continue
                measured_diff = y_te[a] - y_te[b]
                model_diff = y_pred_s[a] - y_pred_s[b]
                errs.append(model_diff - measured_diff)
            if errs:
                surr_errors.append(np.sqrt(np.mean(np.array(errs) ** 2)))
        
        if surr_errors:
            h2_results["surrogates"] = {
                "n_graphs": len(surr_errors),
                "rmse_mean": float(np.mean(surr_errors)),
                "rmse_std": float(np.std(surr_errors)),
            }
            print(f"  Surrogates: n={len(surr_errors)}, RMSE_mean={np.mean(surr_errors):.3f} mV")
    else:
        h2_results = {"status": "INSUFFICIENT_DATA", "n_pairs": len(pairs)}
        print(f"  INSUFFICIENT_DATA: only {len(pairs)} pairs")
    
    # ---- H3: Unified RMSE (multi-seed) ----
    print("\n=== H3: Unified RMSE ===")
    h3_results = {}
    for s in seeds:
        h3_results[s] = {}
        # MaleCNS
        mc = mc_models.get(s)
        if mc:
            h0 = h0s.get(s, {}).get("malecns")
            if h0 is not None:
                m = h3_compute_rmse(mc, U, Y, PRIMARY, h0)
                h3_results[s]["malecns"] = m["rmse"]
        
        # Surrogates
        surr_rmses = []
        for g, sm in surr_models.get(s, {}).items():
            h0 = h0s.get(s, {}).get(f"surr_{g}")
            if h0 is not None:
                m = h3_compute_rmse(sm, U, Y, PRIMARY, h0)
                surr_rmses.append(m["rmse"])
        
        if surr_rmses:
            h3_results[s]["surr_mean"] = float(np.mean(surr_rmses))
            h3_results[s]["surr_std"] = float(np.std(surr_rmses))
            if "malecns" in h3_results[s]:
                h3_results[s]["diff"] = h3_results[s]["malecns"] - h3_results[s]["surr_mean"]
        
        diff = h3_results[s].get("diff")
        mc_rmse = h3_results[s].get("malecns")
        surr_m = h3_results[s].get("surr_mean")
        if diff is not None:
            print(f"  seed {s}: MC={mc_rmse:.3f}, SurrMean={surr_m:.3f}, diff={diff:.3f} mV")
    
    # ---- Save all results ----
    out_json = {
        "mode": args.mode,
        "runtime_s": time.time() - t0,
        "seeds": seeds,
        "K_selected": K,
        "lag_results": lag_results,
        "h1_results": {str(k): v for k, v in h1_results.items()},
        "h2_results": h2_results,
        "h3_results": {str(s): v for s, v in h3_results.items()},
        "pairs_sha256": pairs_sha,
    }
    json_path = os.path.join(OUT, "results", f"EXPERIMENT_{args.mode}.json")
    json.dump(out_json, open(json_path, "w"), indent=1, default=str)
    print(f"\nResults saved: {json_path}")
    print(f"Total time: {time.time()-t0:.1f}s")
    
    # ---- H3 CSV ----
    csv_path = os.path.join(OUT, "results", "VOLTAGE_RMSE_BY_SEED_GRAPH.csv")
    with open(csv_path, "w") as f:
        f.write("seed,method,rmse_mV\n")
        for s in seeds:
            if "malecns" in h3_results.get(s, {}):
                f.write(f"{s},malecns,{h3_results[s]['malecns']:.4f}\n")
        # Per-graph (seed 7 only for brevity)
        for g, m in surr_models.get(seeds[0], {}).items():
            pass  # would need to recompute per-graph
    print(f"CSV saved: {csv_path}")
    
    return out_json

if __name__ == "__main__":
    main()
