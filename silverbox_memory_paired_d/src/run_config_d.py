#!/usr/bin/env python3
"""Config D: Paired input mapping correction.

Key correction vs Config C: ONE Win + ONE b per seed, shared by all 21 graphs.
Config C drew Win/b separately per graph (RNG state advanced per graph),
violating the paired-initialization requirement.

Also corrects H1 scoring: test indices require t >= max(50, k).

Usage:
  python3 run_config_d.py --verify          # small verification (seed 7, 3 graphs)
  python3 run_config_d.py                   # full batch (210 combos)
  python3 run_config_d.py --seeds 0,1,2     # subset
  python3 run_config_d.py --order reversed  # reversed graph order (verification)
"""
import os, sys, json, hashlib, time, argparse, tempfile, shutil
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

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
BOOT_B = 2000
BOOT_SEED = 20261103
TOL_PRED = 1e-10
TOL_METRIC = 1e-6


def sha256_file(p):
    if not os.path.exists(p):
        return "MISSING"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_hash(arr):
    """SHA256 of a numpy array's raw bytes (deterministic)."""
    return hashlib.sha256(arr.tobytes()).hexdigest()


def generate_win_b(seed):
    """Generate ONE Win and ONE b for a seed. Independent of graph order."""
    rng = np.random.default_rng(seed)
    n = 2048
    Win = rng.normal(0, 0.5, (n, 1))
    b = rng.normal(0, 0.01, n)
    return Win, b


def load_shared_assets():
    """Load data, scaler, graphs, lags, pairs."""
    z = np.load(os.path.join(ROOT, "silverbox_snls.npz"))
    U = 1e3 * (z["V1"] - z["V1"].mean())
    Y = 1e3 * (z["V2"] - z["V2"].mean())
    u_tr, y_tr = U[40650:105711], Y[40650:105711]
    u_te, y_te = U[105711:127399], Y[105711:127399]

    mc7 = ESNFreeRun.load(os.path.join(ROOT, "correction_v1/models/esn_malecns_s7.npz"))
    u_mean, u_scale = float(mc7.scaler_u.mean_[0]), float(mc7.scaler_u.scale_[0])
    u_tr_s = (u_tr - u_mean) / u_scale
    u_te_s = (u_te - u_mean) / u_scale

    # Graphs
    cache_dir = os.path.join(OUT, "results", "graph_cache")
    graphs = {}
    mc_raw = load_npz_graph(os.path.join(ROOT, "malecns_top2048.npz"))
    mc_norm = normalize_graph(mc_raw, target_radius=0.9, log_compress=True)
    graphs["malecns"] = mc_norm.W.astype(np.float64).tocsr()
    for g in GRAPH_SEEDS:
        path = os.path.join(cache_dir, f"surr_{g}.npz")
        zc = np.load(path)
        graphs[f"surr_{g}"] = sp.csr_matrix(
            (zc["data"], zc["indices"], zc["indptr"]), shape=tuple(zc["shape"]))

    import csv
    K = [int(r["lag_k"]) for r in csv.DictReader(
        open(os.path.join(OUT, "results", "LAG_SELECTION.csv")))
        if r["selected"] == "True"]
    pair_rows = list(csv.DictReader(open(os.path.join(OUT, "results", "MATCHED_PAIRS.csv"))))
    pairs = [(int(r["a_local"]), int(r["b_local"])) for r in pair_rows]

    return {
        "u_tr": u_tr, "y_tr": y_tr, "u_te": u_te, "y_te": y_te,
        "u_tr_s": u_tr_s, "u_te_s": u_te_s,
        "u_mean": u_mean, "u_scale": u_scale,
        "graphs": graphs, "K": K, "pairs": pairs,
    }


def compute_combo(W, Win, b, u_tr_s, u_te_s, y_tr, y_te, K, pairs):
    """Compute H1/H2/H3 for one (graph, shared-Win/b) combo."""
    n = W.shape[0]
    esn = ESNFreeRun(W, Win, b, leak=0.5)

    # Train
    H = esn._advance(u_tr_s, np.zeros(n))
    rd = Ridge(alpha=1.0).fit(H[WARMUP:], y_tr[WARMUP:])
    h0 = H[-1]

    # Test
    H_te = esn._advance(u_te_s, h0)
    y_pred = rd.predict(H_te)
    n_te = len(y_te)

    # H3: full-segment RMSE (trim first 50)
    rmse_h3 = float(np.sqrt(np.mean((y_pred[N_INIT:] - y_te[N_INIT:]) ** 2)))

    # H2: pair errors
    valid_pairs = [(a, bp) for a, bp in pairs if a < n_te and bp < n_te]
    assert len(valid_pairs) == len(pairs), \
        f"Pair validation: {len(valid_pairs)}/{len(pairs)} valid"
    pe = np.array([
        (y_pred[a] - y_pred[bp]) - (y_te[a] - y_te[bp])
        for a, bp in valid_pairs
    ])
    rmse_h2 = float(np.sqrt(np.mean(pe ** 2)))

    # H1: per-lag gains
    h1 = {}
    for k in K:
        # Train: t >= k (warmup already applied to H)
        tr_idx = np.arange(len(u_tr_s))
        tr_v = tr_idx >= k
        # Test: t >= max(50, k)  [Config D correction]
        te_idx = np.arange(n_te)
        te_v = te_idx >= max(N_INIT, k)

        if tr_v.sum() < 100 or te_v.sum() < 50:
            continue

        yt_tr = u_tr_s[tr_idx[tr_v] - k]
        yt_te = u_te_s[te_idx[te_v] - k]

        # Baseline: u_t only
        Xb_tr = u_tr_s[tr_v].reshape(-1, 1)
        Xb_te = u_te_s[te_v].reshape(-1, 1)
        rb = Ridge(alpha=1.0).fit(Xb_tr, yt_tr)
        mse_b = float(np.mean((rb.predict(Xb_te) - yt_te) ** 2))

        # State: [u_t, h_t]
        Xs_tr = np.column_stack([u_tr_s[tr_v], H[tr_v]])
        Xs_te = np.column_stack([u_te_s[te_v], H_te[te_v]])
        rs = Ridge(alpha=1.0).fit(Xs_tr, yt_tr)
        mse_s = float(np.mean((rs.predict(Xs_te) - yt_te) ** 2))

        gain = mse_b - mse_s
        h1[str(k)] = {
            "mse_base": mse_b, "mse_state": mse_s, "gain": gain,
            "gain_frac": gain / max(mse_b, 1e-12) if mse_b > 0 else float("nan"),
            "n_train": int(tr_v.sum()), "n_test": int(te_v.sum()),
        }

    # H1 nonlinear sensitivity: polynomial degree 3 baseline
    h1_nonlin = {}
    for k in K:
        tr_idx = np.arange(len(u_tr_s))
        tr_v = tr_idx >= k
        te_idx = np.arange(n_te)
        te_v = te_idx >= max(N_INIT, k)
        if tr_v.sum() < 100 or te_v.sum() < 50:
            continue

        yt_tr = u_tr_s[tr_idx[tr_v] - k]
        yt_te = u_te_s[te_idx[te_v] - k]

        # Poly degree 3 of u_t
        pf = PolynomialFeatures(degree=3, include_bias=True)
        Xp_tr = pf.fit_transform(u_tr_s[tr_v].reshape(-1, 1))
        Xp_te = pf.transform(u_te_s[te_v].reshape(-1, 1))
        rp = Ridge(alpha=1.0).fit(Xp_tr, yt_tr)
        mse_poly = float(np.mean((rp.predict(Xp_te) - yt_te) ** 2))

        # Poly + state
        Xps_te = np.column_stack([Xp_te, H_te[te_v]])
        Xps_tr = np.column_stack([Xp_tr, H[tr_v]])
        rps = Ridge(alpha=1.0).fit(Xps_tr, yt_tr)
        mse_pols = float(np.mean((rps.predict(Xps_te) - yt_te) ** 2))

        gain_nl = mse_poly - mse_pols
        h1_nonlin[str(k)] = {
            "mse_poly": mse_poly, "mse_poly_state": mse_pols,
            "gain_nonlin": gain_nl,
            "gain_frac_nonlin": gain_nl / max(mse_poly, 1e-12) if mse_poly > 0 else float("nan"),
        }

    agg = float(np.mean([v["gain"] for v in h1.values()])) if h1 else float("nan")
    agg_nl = float(np.mean([v["gain_nonlin"] for v in h1_nonlin.values()])) if h1_nonlin else float("nan")

    return {
        "rmse_h3": rmse_h3, "rmse_h2": rmse_h2,
        "h1": h1, "h1_agg": agg,
        "h1_nonlin": h1_nonlin, "h1_agg_nonlin": agg_nl,
        "n_pairs_valid": len(valid_pairs),
    }


def atomic_write_json(data, path):
    """Write JSON atomically (temp file + rename)."""
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--order", choices=["normal", "reversed"], default="normal")
    args = parser.parse_args()

    t0 = time.time()
    if args.verify:
        seeds = [7]
        print("=== CONFIG D VERIFICATION (seed 7, 3 graphs) ===")
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s] if args.seeds else SEEDS
        print(f"=== Config D: seeds={seeds}, order={args.order} ===")

    A = load_shared_assets()
    u_tr_s, u_te_s = A["u_tr_s"], A["u_te_s"]
    y_tr, y_te = A["y_tr"], A["y_te"]
    K, pairs, graphs = A["K"], A["pairs"], A["graphs"]

    sys.stdout.write(f"K={len(K)} lags, pairs={len(pairs)}, graphs={len(graphs)}/21\n")
    sys.stdout.write(f"Scaler: u_mean={A['u_mean']:.4f}, u_scale={A['u_scale']:.4f}\n")
    sys.stdout.flush()

    # Graph order
    gnames = ["malecns"] + [f"surr_{g}" for g in GRAPH_SEEDS]
    if args.order == "reversed":
        gnames = list(reversed(gnames))
    if args.verify:
        gnames = ["malecns", "surr_7000", "surr_7001"]
        if args.order == "reversed":
            gnames = list(reversed(gnames))

    # Checkpoint
    ckpt_path = os.path.join(FOUT, "results", "config_d_checkpoint.json")
    ckpt = json.load(open(ckpt_path)) if os.path.exists(ckpt_path) else {}
    sys.stdout.write(f"Checkpoint: {len(ckpt)} combos\n")
    sys.stdout.flush()

    results = {}
    for s in seeds:
        results[s] = {}
        # Generate ONE Win/b for this seed
        Win, b = generate_win_b(s)
        win_sha = array_hash(Win)
        b_sha = array_hash(b)
        sys.stdout.write(f"Seed {s}: Win_sha={win_sha[:12]} b_sha={b_sha[:12]}\n")
        sys.stdout.flush()

        # Save Win/b
        wb_path = os.path.join(FOUT, "results", f"winb_seed{s}.npz")
        if not os.path.exists(wb_path):
            os.makedirs(os.path.dirname(wb_path), exist_ok=True)
            np.savez(wb_path, Win=Win, b=b)

        for gname in gnames:
            combo_key = f"s{s}_{gname}"
            if combo_key in ckpt:
                results[s][gname] = ckpt[combo_key]
                continue

            W = graphs[gname]
            t_c = time.time()
            r = compute_combo(W, Win, b, u_tr_s, u_te_s, y_tr, y_te, K, pairs)
            results[s][gname] = r
            ckpt[combo_key] = r
            atomic_write_json(ckpt, ckpt_path)

            sys.stdout.write(
                f"  {gname}: H3={r['rmse_h3']:.2f} H2={r['rmse_h2']:.2f} "
                f"H1agg={r['h1_agg']:.4f} H1nl={r['h1_agg_nonlin']:.4f} "
                f"({time.time()-t_c:.0f}s) [{len(ckpt)}/210]\n")
            sys.stdout.flush()

        # Per-seed summary
        mc = results[s].get("malecns")
        surrs = [results[s].get(f"surr_{g}") for g in GRAPH_SEEDS]
        surrs = [x for x in surrs if x]
        if mc and surrs:
            d1 = mc["h1_agg"] - np.mean([x["h1_agg"] for x in surrs])
            d1n = mc["h1_agg_nonlin"] - np.mean([x["h1_agg_nonlin"] for x in surrs])
            d2 = mc["rmse_h2"] - np.mean([x["rmse_h2"] for x in surrs])
            d3 = mc["rmse_h3"] - np.mean([x["rmse_h3"] for x in surrs])
            sys.stdout.write(
                f"  SEED {s}: dH1={d1:+.4f} dH1nl={d1n:+.4f} "
                f"dH2={d2:+.3f} dH3={d3:+.3f}\n")
            sys.stdout.flush()

    if not args.verify:
        out = {
            "config": "D (paired Win/b per seed, H1 t>=max(50,k))",
            "seeds": seeds, "K": K, "n_pairs": len(pairs),
            "results": {str(s): results[s] for s in seeds},
            "runtime_s": round(time.time() - t0, 1),
        }
        atomic_write_json(out, os.path.join(FOUT, "results", "CONFIG_D_RESULTS.json"))
    sys.stdout.write(f"Done. {time.time()-t0:.0f}s\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
