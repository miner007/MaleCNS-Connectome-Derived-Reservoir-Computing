#!/usr/bin/env python3
"""Silverbox Memory Test — Follow-up: H1 + H2 multi-seed (config C) + H3 verification.

Optimized: precomputes train states per (seed, graph), then all 29 lags share them.
Checkpointing: saves per-(seed,graph) results, supports resume.
"""
import os, sys, json, hashlib, time, argparse
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge

HERE = os.path.dirname(os.path.abspath(__file__))
FOUT = os.path.dirname(HERE)
OUT = "/home/user/silverbox_memory_test"
ROOT = "/home/user/exp03_repro"
sys.path.insert(0, os.path.join(ROOT, "correction_v2_1"))

from src.esn import ESNFreeRun
from src.graph import load_npz_graph, normalize_graph

FS = 610.35
N_INIT = 50
WARMUP = 200
SEEDS = list(range(10))
GRAPH_SEEDS = list(range(7000, 7020))
N_GRAPHS = 21

def sha256_file(p):
    if not os.path.exists(p): return "MISSING"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s] if args.seeds else SEEDS
    t0 = time.time()
    sys.stdout.write(f"=== Follow-up: H1+H2 multi-seed (config C), seeds={seeds} ===\n"); sys.stdout.flush()

    # Load shared assets
    z = np.load(os.path.join(ROOT, "silverbox_snls.npz"))
    U = 1e3 * (z["V1"] - z["V1"].mean())
    Y = 1e3 * (z["V2"] - z["V2"].mean())
    u_tr, y_tr = U[40650:105711], Y[40650:105711]
    u_te, y_te = U[105711:127399], Y[105711:127399]

    mc7 = ESNFreeRun.load(os.path.join(ROOT, "correction_v1/models/esn_malecns_s7.npz"))
    u_mean, u_scale = float(mc7.scaler_u.mean_[0]), float(mc7.scaler_u.scale_[0])
    u_tr_s = (u_tr - u_mean) / u_scale
    u_te_s = (u_te - u_mean) / u_scale

    import csv
    K = [int(r["lag_k"]) for r in csv.DictReader(open(os.path.join(OUT, "results", "LAG_SELECTION.csv"))) if r["selected"] == "True"]
    pair_rows = list(csv.DictReader(open(os.path.join(OUT, "results", "MATCHED_PAIRS.csv"))))
    pairs = [(int(r["a_local"]), int(r["b_local"])) for r in pair_rows]
    pairs_sha = sha256_file(os.path.join(OUT, "results", "MATCHED_PAIRS.csv"))

    # Load graphs
    cache_dir = os.path.join(OUT, "results", "graph_cache")
    graphs = {}
    mc_raw = load_npz_graph(os.path.join(ROOT, "malecns_top2048.npz"))
    mc_norm = normalize_graph(mc_raw, target_radius=0.9, log_compress=True)
    graphs["malecns"] = mc_norm.W.astype(np.float64).tocsr()
    for g in GRAPH_SEEDS:
        path = os.path.join(cache_dir, f"surr_{g}.npz")
        zc = np.load(path)
        graphs[f"surr_{g}"] = sp.csr_matrix((zc["data"], zc["indices"], zc["indptr"]), shape=tuple(zc["shape"]))

    sys.stdout.write(f"Scaler: u_mean={u_mean:.4f}, u_scale={u_scale:.4f}\n"); sys.stdout.flush()
    sys.stdout.write(f"K ({len(K)} lags), Pairs: {len(pairs)}, Graphs: {len(graphs)}/21\n"); sys.stdout.flush()

    # Checkpoint
    ckpt_path = os.path.join(FOUT, "results", "followup_checkpoint.json")
    ckpt = json.load(open(ckpt_path)) if os.path.exists(ckpt_path) else {}
    sys.stdout.write(f"Checkpoint: {len(ckpt)}/210 combos done\n"); sys.stdout.flush()

    results = {}
    for s in seeds:
        results[s] = {}
        rng = np.random.default_rng(s)
        n = 2048

        for gname in ["malecns"] + [f"surr_{g}" for g in GRAPH_SEEDS]:
            combo_key = f"s{s}_{gname}"
            if combo_key in ckpt:
                results[s][gname] = ckpt[combo_key]
                continue

            Win = rng.normal(0, 0.5, (n, 1))
            b = rng.normal(0, 0.01, n)
            W = graphs[gname]
            esn = ESNFreeRun(W, Win, b, leak=0.5)

            t_combo = time.time()
            # Train advance (one time per combo)
            H = esn._advance(u_tr_s, np.zeros(n))
            rd = Ridge(alpha=1.0).fit(H[WARMUP:], y_tr[WARMUP:])
            h0 = H[-1]
            H_te = esn._advance(u_te_s, h0)
            y_pred = rd.predict(H_te)

            # H3
            rmse_h3 = float(np.sqrt(np.mean((y_pred[N_INIT:] - y_te[N_INIT:])**2)))
            # H2
            pe = np.array([(y_pred[a] - y_pred[b]) - (y_te[a] - y_te[b]) for a, b in pairs
                           if a < len(y_pred) and b < len(y_pred)])
            rmse_h2 = float(np.sqrt(np.mean(pe**2))) if len(pe) else float('nan')

            # H1: all 29 lags (share H, H_te)
            h1_gains = {}
            for k in K:
                tr_idx = np.arange(len(u_tr))
                tr_v = tr_idx >= k
                te_idx = np.arange(len(u_te))
                te_v = te_idx >= k
                if tr_v.sum() < 100: continue

                Xb_tr = u_tr_s[tr_v].reshape(-1, 1)
                yt_tr = u_tr_s[tr_idx[tr_v] - k]
                r_b = Ridge(alpha=1.0).fit(Xb_tr, yt_tr)
                mse_b = float(np.mean((r_b.predict(u_te_s[te_v].reshape(-1, 1)) - u_te_s[te_idx[te_v] - k])**2))

                Xs_tr = np.column_stack([u_tr_s[tr_v], H[tr_v]])
                r_s = Ridge(alpha=1.0).fit(Xs_tr, yt_tr)
                Xs_te = np.column_stack([u_te_s[te_v], H_te[te_v]])
                mse_s = float(np.mean((r_s.predict(Xs_te) - u_te_s[te_idx[te_v] - k])**2))

                gain = mse_b - mse_s
                h1_gains[str(k)] = {"mse_base": mse_b, "mse_state": mse_s, "gain": gain,
                                     "gain_frac": gain / max(mse_b, 1e-12)}

            agg = float(np.mean([v["gain"] for v in h1_gains.values()])) if h1_gains else float('nan')
            dt = time.time() - t_combo

            results[s][gname] = {"rmse_h3": rmse_h3, "rmse_h2": rmse_h2,
                                  "h1_gains": h1_gains, "h1_agg_gain": agg}
            ckpt[combo_key] = results[s][gname]
            sys.stdout.write(f"  s{s} {gname}: H3={rmse_h3:.2f} H2={rmse_h2:.2f} H1agg={agg:.4f} ({dt:.0f}s) [{len(ckpt)}/210]\n")
            sys.stdout.flush()

            if len(ckpt) % 5 == 0:
                json.dump(ckpt, open(ckpt_path, "w"))

        # Per-seed summary
        mc = results[s].get("malecns", {})
        surrs = [results[s].get(f"surr_{g}", {}) for g in GRAPH_SEEDS]
        surrs = [x for x in surrs if x]
        if mc and surrs:
            d3 = mc["rmse_h3"] - np.mean([x["rmse_h3"] for x in surrs])
            d2 = mc["rmse_h2"] - np.mean([x["rmse_h2"] for x in surrs])
            d1 = mc["h1_agg_gain"] - np.mean([x["h1_agg_gain"] for x in surrs])
            sys.stdout.write(f"  SEED {s}: dH1={d1:+.4f} dH2={d2:+.3f} dH3={d3:+.3f}\n"); sys.stdout.flush()

    json.dump(ckpt, open(ckpt_path, "w"))
    out = {"config": "C", "seeds": seeds, "K": K, "n_pairs": len(pairs),
           "pairs_sha256": pairs_sha,
           "results": {str(s): results[s] for s in seeds},
           "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(FOUT, "results", "FOLLOWUP_RESULTS.json"), "w"), indent=1)
    sys.stdout.write(f"\nDone. {time.time()-t0:.0f}s\n"); sys.stdout.flush()

if __name__ == "__main__":
    main()
