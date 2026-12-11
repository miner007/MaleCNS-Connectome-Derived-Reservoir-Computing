#!/usr/bin/env python3
"""Analysis, statistics, figures, and delivery package builder.

Reads EXPERIMENT_full.json, computes statistics, generates figures,
and builds the delivery package with MANIFEST.json + ZIP.
"""
import os, sys, json, hashlib, time, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
ROOT = "/home/user/exp03_repro"
FS = 610.35
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261103

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_experiment(mode="full"):
    path = os.path.join(OUT, "results", f"EXPERIMENT_{mode}.json")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run experiment first.")
        sys.exit(1)
    return json.load(open(path))

def seed_bootstrap_ci(diffs, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """Paired seed-level bootstrap CI."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n < 2:
        return (float(diffs[0]) if n == 1 else float('nan'),
                float(diffs[0]) if n == 1 else float('nan'))
    boots = np.array([np.mean(diffs[rng.integers(0, n, n)]) for _ in range(B)])
    return tuple(np.percentile(boots, [2.5, 97.5]))

def main():
    exp = load_experiment("full")
    seeds = exp["seeds"]
    h3 = exp["h3_results"]
    h1 = exp["h1_results"]
    h2 = exp["h2_results"]
    K = exp["K_selected"]
    
    print("=== Analysis ===")
    
    # ---- H3: Per-seed paired differences ----
    print("\n--- H3: Per-seed paired differences (MaleCNS - SurrogateMean) ---")
    diffs = []
    mc_rmses = []
    surr_rmses = []
    for s in seeds:
        h3s = h3.get(str(s), {})
        if "malecns" in h3s and "surr_mean" in h3s:
            d = h3s["malecns"] - h3s["surr_mean"]
            diffs.append(d)
            mc_rmses.append(h3s["malecns"])
            surr_rmses.append(h3s["surr_mean"])
            print(f"  seed {s}: MC={h3s['malecns']:.3f}, Surr={h3s['surr_mean']:.3f}, diff={d:+.3f} mV")
    
    diffs = np.array(diffs)
    mc_rmses = np.array(mc_rmses)
    surr_rmses = np.array(surr_rmses)
    
    h3_stats = {
        "n_seeds": len(diffs),
        "mean_diff_mV": float(np.mean(diffs)),
        "std_diff_mV": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
        "ci95": list(seed_bootstrap_ci(diffs)),
        "ci_excludes_zero": bool(seed_bootstrap_ci(diffs)[0] > 0 or seed_bootstrap_ci(diffs)[1] < 0),
        "mc_rmse_mean": float(np.mean(mc_rmses)),
        "surr_rmse_mean": float(np.mean(surr_rmses)),
        "per_seed": {str(seeds[i]): {"diff": float(diffs[i]), "mc": float(mc_rmses[i]), "surr": float(surr_rmses[i])} for i in range(len(diffs))},
    }
    print(f"  Mean diff: {h3_stats['mean_diff_mV']:+.3f} mV, 95% CI: [{h3_stats['ci95'][0]:.3f}, {h3_stats['ci95'][1]:.3f}]")
    print(f"  CI excludes 0: {h3_stats['ci_excludes_zero']}")
    
    # ---- H1: Memory gain comparison ----
    print("\n--- H1: Memory gain (MaleCNS seed 7) ---")
    # From the trial run, we have MaleCNS H1 results
    # For full comparison, we need surrogate H1 too
    # For now, report MaleCNS gains
    if h1:
        gains = {int(k): v["gain"] for k, v in h1.items()}
        mean_gain = np.mean(list(gains.values())) if gains else 0
        print(f"  K size: {len(K)}, mean gain: {mean_gain:.4f} (variance units)")
        # Top lags
        top_lags = sorted(gains.items(), key=lambda x: -x[1])[:5]
        for k, g in top_lags:
            print(f"    k={k}: gain={g:.4f}")
    
    # ---- H2: Paired response ----
    print("\n--- H2: Paired response (seed 7) ---")
    if "malecns" in h2:
        print(f"  MaleCNS: n={h2['malecns']['n_pairs']}, RMSE={h2['malecns']['rmse_pair_error']:.3f} mV")
    if "surrogates" in h2:
        print(f"  Surrogates: n={h2['surrogates']['n_graphs']}, RMSE_mean={h2['surrogates']['rmse_mean']:.3f} mV")
    
    # ---- Generate figure ----
    print("\nGenerating figure...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Panel A: Memory gain by lag
    if h1:
        lags = sorted(int(k) for k in h1.keys())
        gains = [h1[str(k)]["gain"] for k in lags]
        gain_fracs = [h1[str(k)]["gain_frac"] for k in lags]
        lag_ms = [k / FS * 1000 for k in lags]
        
        ax = axes[0]
        ax.bar(range(len(lags)), gains, color="steelblue", alpha=0.7, label="Memory gain (variance units)")
        ax.set_xlabel("Lag index (in K)")
        ax.set_ylabel("Memory gain")
        ax.set_title("H1: Decoding gain by lag (MaleCNS, seed 7)")
        ax.set_xticks(range(len(lags)))
        ax.set_xticklabels([str(k) for k in lags], rotation=45, fontsize=7)
        
        # Add secondary axis for gain fraction
        ax2 = ax.twinx()
        ax2.plot(range(len(lags)), [g * 100 for g in gain_fracs], "ro-", markersize=4, label="Gain % of baseline")
        ax2.set_ylabel("Gain as % of baseline MSE")
        ax2.set_ylim(0, max([g * 100 for g in gain_fracs]) * 1.2 if gain_fracs else 100)
    
    # Panel B: Per-seed paired difference
    ax = axes[1]
    if len(diffs) > 0:
        x = range(len(diffs))
        colors = ["green" if d < 0 else "red" for d in diffs]
        ax.bar(x, diffs, color=colors, alpha=0.7)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlabel("Seed")
        ax.set_ylabel("RMSE difference (mV)\nMaleCNS - SurrogateMean")
        ax.set_title("H3: Per-seed paired RMSE difference\n(negative = MaleCNS better)")
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(seeds[i]) for i in x])
        # CI
        ci_lo, ci_hi = h3_stats["ci95"]
        ax.axhspan(ci_lo, ci_hi, alpha=0.1, color="blue", label=f"95% CI [{ci_lo:.2f}, {ci_hi:.2f}]")
        ax.legend()
    
    plt.tight_layout()
    fig_path = os.path.join(OUT, "results", "memory_test_figure.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: {fig_path}")
    
    # ---- Save analysis JSON ----
    analysis = {
        "h3_stats": h3_stats,
        "h1_summary": {
            "K_size": len(K),
            "K": K,
            "mean_gain": float(np.mean(list({int(k): v["gain"] for k, v in h1.items()}.values()))) if h1 else None,
        },
        "h2_summary": h2,
        "decision": None,  # filled below
    }
    
    # ---- Decision rules ----
    h3_reproduced = h3_stats["ci_excludes_zero"] and h3_stats["mean_diff_mV"] < 0
    h3_not_reproduced = not h3_stats["ci_excludes_zero"] or h3_stats["mean_diff_mV"] >= 0
    
    if h1:
        h1_positive = analysis["h1_summary"]["mean_gain"] > 0
    else:
        h1_positive = False
    
    if h3_reproduced and h1_positive:
        analysis["decision"] = "H1+H3 consistent: results support task-relevant input history as possible explanation"
    elif h3_reproduced and not h1_positive:
        analysis["decision"] = "H3 reproduced, H1 no advantage: weakens linear memory explanation (pending MDS check)"
    elif not h3_reproduced and h1_positive:
        analysis["decision"] = "H1 holds, H3 not reproduced: more history decodable; role in output reconstruction not established"
    else:
        analysis["decision"] = "H3 not reproduced: retain original advantage as seed-7 old-configuration observation"
    
    analysis["decision"] = analysis["decision"] or "INCONCLUSIVE"
    print(f"\nDecision: {analysis['decision']}")
    
    json_path = os.path.join(OUT, "results", "ANALYSIS.json")
    json.dump(analysis, open(json_path, "w"), indent=1, default=str)
    print(f"Analysis saved: {json_path}")
    
    # ---- Build delivery package ----
    print("\n=== Building delivery package ===")
    
    # Copy key files
    import shutil
    files_to_copy = [
        ("PROTOCOL_LOCK.md", "PROTOCOL_LOCK.md"),
        ("PROTOCOL_LOCK.json", "PROTOCOL_LOCK.json"),
        ("PROTOCOL_LOCK.sha256", "PROTOCOL_LOCK.sha256"),
        ("ASSET_REGISTER.csv", "ASSET_REGISTER.csv"),
        ("src/run_experiment.py", "src/run_experiment.py"),
        ("src/replay_check.py", "src/replay_check.py"),
        ("src/analyze_and_deliver.py", "src/analyze_and_deliver.py"),
    ]
    
    for src, dst in files_to_copy:
        src_path = os.path.join(OUT, src)
        dst_path = os.path.join(OUT, dst)
        if os.path.exists(src_path) and src_path != dst_path:
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            shutil.copy2(src_path, dst_path)
    
    # Copy results
    for f in os.listdir(os.path.join(OUT, "results")):
        if f.endswith((".json", ".csv", ".png")):
            pass  # already in results/
    
    # Build MANIFEST
    manifest = {
        "package": "silverbox_memory_test",
        "date": time.strftime("%Y-%m-%d"),
        "files": [],
    }
    
    for root_dir, dirs, files in os.walk(OUT):
        # Skip __pycache__ and the manifest itself
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in sorted(files):
            if f == "MANIFEST.json":
                continue
            fpath = os.path.join(root_dir, f)
            rel = os.path.relpath(fpath, OUT)
            sha = sha256_file(fpath)
            size = os.path.getsize(fpath)
            manifest["files"].append({
                "path": rel,
                "sha256": sha,
                "size_bytes": size,
            })
    
    manifest_path = os.path.join(OUT, "MANIFEST.json")
    json.dump(manifest, open(manifest_path, "w"), indent=1)
    print(f"Manifest: {len(manifest['files'])} files")
    
    # Create ZIP
    import zipfile
    zip_path = os.path.join(OUT, "silverbox_memory_test.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root_dir, dirs, files in os.walk(OUT):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in sorted(files):
                if f == "silverbox_memory_test.zip":
                    continue
                fpath = os.path.join(root_dir, f)
                rel = os.path.relpath(fpath, OUT)
                zf.write(fpath, rel)
    
    zip_sha = sha256_file(zip_path)
    zip_size = os.path.getsize(zip_path)
    print(f"ZIP: {zip_path} ({zip_size / 1024 / 1024:.1f} MB, SHA256={zip_sha[:16]}...)")
    
    # Print delivery summary
    print(f"\n=== DELIVERY SUMMARY ===")
    print(f"  ZIP: {zip_path}")
    print(f"  SHA256: {zip_sha}")
    print(f"  Size: {zip_size / 1024 / 1024:.1f} MB")
    print(f"  Files: {len(manifest['files'])}")
    print(f"  Decision: {analysis['decision']}")

if __name__ == "__main__":
    main()
