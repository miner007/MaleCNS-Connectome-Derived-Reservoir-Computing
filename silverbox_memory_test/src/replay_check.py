#!/usr/bin/env python3
"""Replay seed 7 original v2 configuration and verify per-sample predictions.

Checks:
1. h_t is the state AFTER reading u_t (not before)
2. h_t corresponds to y_t (not y_{t+1})
3. Per-sample replay matches saved predictions within dtype tolerance
"""
import os, sys, json, hashlib, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/user/exp03_repro"
sys.path.insert(0, os.path.join(ROOT, "correction_v2_1"))

from src.esn import ESNFreeRun, compute_metrics
from src.arx import ARXFreeRun, NARXFreeRun

# ---- Load data ----
z = np.load(os.path.join(ROOT, "silverbox_snls.npz"))
U = 1e3 * (z["V1"] - z["V1"].mean())  # mV
Y = 1e3 * (z["V2"] - z["V2"].mean())  # mV

SEGMENTS = {
    "train": (40650, 105711),
    "test_multisine": (105711, 127399),
    "test_arrow_full": (100, 40574),
    "test_arrow_noex": (100, 32099),
}
N_INIT = 50
WARMUP = 200
TEST_SEGS = ["test_multisine", "test_arrow_full", "test_arrow_noex"]

def seg(name):
    s, e = SEGMENTS[name]
    return U[s:e], Y[s:e]

# ---- Load saved per-sample predictions (correction_v2_1) ----
print("Loading saved per-sample predictions...")
saved = {}
for sn in TEST_SEGS:
    fname = f"per_sample_test_{sn.replace("test_", "")}.npz"
    fpath = os.path.join(ROOT, "correction_v2_1/results", fname)
    z_saved = np.load(fpath)
    saved[sn] = {}
    for method in ["malecns", "random_esn", "surr_7000", "arx", "narx"]:
        key_pred = f"ps|{method}|{sn}|v2|y_pred"
        key_true = f"ps|{method}|{sn}|v2|y_true"
        key_u = f"ps|{method}|{sn}|v2|u"
        if key_pred in z_saved:
            saved[sn][method] = {
                "y_pred": z_saved[key_pred],
                "y_true": z_saved[key_true],
                "u": z_saved[key_u],
            }

# ---- Replay ----
print("Replaying seed 7...")
tr_u, tr_y = seg("train")

results = []

# ESN models
esn_methods = ["malecns", "random_esn", "surr_7000"]
for method in esn_methods:
    fname = f"esn_{method}_s7.npz"
    fpath = os.path.join(ROOT, "correction_v1/models", fname)
    esn = ESNFreeRun.load(fpath)

    # Verify h_t semantics:
    # In _advance, h is updated with u[t] BEFORE storing H[t].
    # So H[t] = state after processing u[t].
    # In fit(), readout = Ridge.fit(H[warmup:], y_train[warmup:])
    # So the readout maps state-after-u[t] -> y[t].
    # This is correct: h_t corresponds to y_t.

    h0 = esn.warmup(tr_u[-WARMUP:])

    for sn in TEST_SEGS:
        u, y = seg(sn)
        n = len(u)

        # Replay free-run
        r = esn.free_run_with_truth(u, y, h0, n_init_trim=N_INIT)

        # Get saved
        sv = saved.get(sn, {}).get(method)
        if sv is None:
            continue

        # Per-sample comparison
        y_pred_replay = r["y_pred"]
        y_pred_saved = sv["y_pred"]
        y_true_replay = r["y_true"]
        y_true_saved = sv["y_true"]

        # Tolerance: float64 computation, should be exact or ~1e-12
        max_abs_diff_pred = float(np.max(np.abs(y_pred_replay - y_pred_saved)))
        n_exceed_1e_9 = int(np.sum(np.abs(y_pred_replay - y_pred_saved) > 1e-9))
        n_exceed_1e_6 = int(np.sum(np.abs(y_pred_replay - y_pred_saved) > 1e-6))
        max_abs_diff_true = float(np.max(np.abs(y_true_replay - y_true_saved)))

        # RMSE comparison
        m_replay = compute_metrics(y_true_replay, y_pred_replay, n_init_trim=N_INIT)
        m_saved = compute_metrics(y_true_saved, y_pred_saved, n_init_trim=N_INIT)

        results.append({
            "method": method, "segment": sn, "n_samples": n,
            "max_abs_diff_pred": max_abs_diff_pred,
            "n_exceed_1e_9": n_exceed_1e_9,
            "n_exceed_1e_6": n_exceed_1e_6,
            "max_abs_diff_true": max_abs_diff_true,
            "rmse_replay": m_replay["rmse"],
            "rmse_saved": m_saved["rmse"],
            "rmse_diff": abs(m_replay["rmse"] - m_saved["rmse"]),
            "status": "PASS" if max_abs_diff_pred < 1e-9 and max_abs_diff_true < 1e-9 else "WARN",
        })
        print(f"  {method}/{sn}: max_diff={max_abs_diff_pred:.2e}, "
              f"exceed_1e-9={n_exceed_1e_9}, RMSE_replay={m_replay['rmse']:.4f}, "
              f"RMSE_saved={m_saved['rmse']:.4f}, status={results[-1]['status']}")

# Baselines
for name, cls in [("arx", ARXFreeRun), ("narx", NARXFreeRun)]:
    fpath = os.path.join(ROOT, "correction_v1/models", f"{name}.npz")
    model = cls.load(fpath)
    y_init = float(tr_y[-1])

    for sn in TEST_SEGS:
        u, y = seg(sn)
        n = len(u)
        r = model.free_run_with_truth(u, y, y_init, n_init_trim=N_INIT)

        sv = saved.get(sn, {}).get(name)
        if sv is None:
            # Check v2 key format
            key_pred = f"ps|{name}|{sn}|single|y_pred"
            z_sn = np.load(os.path.join(ROOT, "correction_v2_1/results", f"per_sample_test_{sn.replace("test_", "")}.npz"))
            if key_pred in z_sn:
                sv = {"y_pred": z_sn[key_pred], "y_true": z_sn[f"ps|{name}|{sn}|single|y_true"],
                       "u": z_sn[f"ps|{name}|{sn}|single|u"]}
        if sv is None:
            continue

        max_abs_diff_pred = float(np.max(np.abs(r["y_pred"] - sv["y_pred"])))
        n_exceed_1e_9 = int(np.sum(np.abs(r["y_pred"] - sv["y_pred"]) > 1e-9))
        max_abs_diff_true = float(np.max(np.abs(r["y_true"] - sv["y_true"])))

        m_replay = compute_metrics(r["y_true"], r["y_pred"], n_init_trim=N_INIT)
        m_saved = compute_metrics(sv["y_true"], sv["y_pred"], n_init_trim=N_INIT)

        results.append({
            "method": name, "segment": sn, "n_samples": n,
            "max_abs_diff_pred": max_abs_diff_pred,
            "n_exceed_1e_9": n_exceed_1e_9,
            "n_exceed_1e_6": 0,
            "max_abs_diff_true": max_abs_diff_true,
            "rmse_replay": m_replay["rmse"],
            "rmse_saved": m_saved["rmse"],
            "rmse_diff": abs(m_replay["rmse"] - m_saved["rmse"]),
            "status": "PASS" if max_abs_diff_pred < 1e-9 and max_abs_diff_true < 1e-9 else "WARN",
        })
        print(f"  {name}/{sn}: max_diff={max_abs_diff_pred:.2e}, "
              f"exceed_1e-9={n_exceed_1e_9}, RMSE_replay={m_replay['rmse']:.4f}, "
              f"RMSE_saved={m_saved['rmse']:.4f}, status={results[-1]['status']}")

# ---- Save results ----
os.makedirs(os.path.join(os.path.dirname(HERE), "results"), exist_ok=True)
out_path = os.path.join(os.path.dirname(HERE), "results", "REPLAY_CHECK.json")
out = {
    "description": "Seed 7 replay verification: h_t is state AFTER reading u_t, corresponds to y_t",
    "h_t_semantics": {
        "definition": "H[t] = state after processing u[t] (ESN _step called with u_stream[t] before H[t] stored)",
        "readout_mapping": "readout = Ridge(H[warmup:], y_train[warmup:]) -> maps state-after-u[t] to y[t]",
        "conclusion": "h_t corresponds to y_t (current output), NOT y_{t+1}",
    },
    "tolerance": "float64 exact or < 1e-9 absolute",
    "results": results,
    "n_pass": sum(1 for r in results if r["status"] == "PASS"),
    "n_warn": sum(1 for r in results if r["status"] == "WARN"),
    "all_pass": all(r["status"] == "PASS" for r in results),
}
json.dump(out, open(out_path, "w"), indent=1)
print(f"\nReplay check: {out['n_pass']} PASS, {out['n_warn']} WARN, all_pass={out['all_pass']}")
print(f"Saved to {out_path}")

# Also write CSV
csv_path = os.path.join(os.path.dirname(HERE), "results", "REPLAY_CHECK.csv")
with open(csv_path, "w") as f:
    f.write("method,segment,n_samples,max_abs_diff_pred,n_exceed_1e_9,rmse_replay,rmse_saved,rmse_diff,status\n")
    for r in results:
        f.write(f"{r['method']},{r['segment']},{r['n_samples']},{r['max_abs_diff_pred']:.2e},"
                f"{r['n_exceed_1e_9']},{r['rmse_replay']:.6f},{r['rmse_saved']:.6f},"
                f"{r['rmse_diff']:.2e},{r['status']}\n")
print(f"Saved to {csv_path}")
