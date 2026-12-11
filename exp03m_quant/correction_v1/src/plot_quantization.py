#!/usr/bin/env python3
"""Figure: Relative increase in MAE under eight-bit inputs by prediction
horizon (MaleCNS, random ESN, ridge ARX) (left), and theoretical payload
(right).

Data source: correction_v1/results/corrected_summary.json
  - Left panel:  per-method degradation_pct for H1/H5/H10 at 8-bit
    (MaleCNS, random_esn, ridge_arx). Surrogate degradation is NOT plotted
    here; it is reported in the Discussion text.
  - Right panel: payload bytes for float64 / 12-bit / 8-bit / 4-bit
    (16,372 updates x 2 channels, tight-packed, theoretical).

Outputs:
  figures/quantization_horizon_payload.png  (and .pdf, .svg)
  figures/quantization_horizon_payload_data.csv
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "corrected_summary.json"
OUT = ROOT / "figures"

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": False, "axes.axisbelow": True,
    "svg.fonttype": "none", "pdf.fonttype": 42,
}

# --- colour / marker scheme (3 methods, consistent across both panels) ---
METHODS = [
    ("malecns",     "MaleCNS",       "#1f77b4", "o"),
    ("random_esn",  "Random ESN",    "#ff7f0e", "s"),
    ("ridge_arx",   "Ridge ARX",     "#2ca02c", "^"),
]
HORIZONS = ["H1_8bit", "H5_8bit", "H10_8bit"]
H_LABELS = ["H1", "H5", "H10"]


def load():
    with open(SUMMARY) as f:
        return json.load(f)


def left_panel(summary, ax):
    """Relative MAE increase (%) by horizon for 3 methods."""
    primary = summary["primary"]
    x = np.arange(len(HORIZONS))
    width = 0.25
    for i, (key, label, color, marker) in enumerate(METHODS):
        pcts = [primary[h][key]["degradation_pct"] for h in HORIZONS]
        offset = (i - 1) * width
        ax.bar(x + offset, pcts, width=width, label=label,
               color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
        # value label on top of each bar
        for xi, v in zip(x + offset, pcts):
            ax.annotate(f"{v:.0f}%", (xi, v),
                        textcoords="offset points", xytext=(0, 2),
                        ha="center", va="bottom", fontsize=7, color=color)
    ax.set_xticks(x, H_LABELS)
    ax.set_ylabel("Relative MAE increase (%)")
    ax.set_title("Relative MAE increase under 8-bit input", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")


def right_panel(summary, ax):
    """Theoretical tight-packed payload (bytes, 2 channels)."""
    payloads = summary["payload"]
    # keep only the 4 conditions of interest, in display order
    order = ["float64", "12-bit", "8-bit", "4-bit"]
    sel = [p for p in payloads if p["condition"] in order]
    sel.sort(key=lambda p: order.index(p["condition"]))
    labels = [p["condition"] for p in sel]
    bytes_total = [p["bytes_total_2ch"] for p in sel]
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"]
    bars = ax.bar(labels, bytes_total, color=colors, alpha=0.85,
                  edgecolor="white", linewidth=0.5)
    for bar, b in zip(bars, bytes_total):
        ax.annotate(f"{b:,}", (bar.get_x() + bar.get_width() / 2, b),
                    textcoords="offset points", xytext=(0, 2),
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Theoretical payload (bytes, 2 ch)")
    ax.set_title("Tight-packed payload (16,372 updates)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k" if v >= 1000 else f"{v:.0f}"))


def main():
    summary = load()
    OUT.mkdir(parents=True, exist_ok=True)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    with plt.rc_context(STYLE):
        left_panel(summary, ax_l)
        right_panel(summary, ax_r)
    fig.tight_layout(w_pad=2.0)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"quantization_horizon_payload.{ext}", dpi=450)
    plt.close(fig)
    print(f"Figure written to {OUT}/quantization_horizon_payload.{{png,pdf,svg}}")

    # companion data CSV (left panel)
    primary = summary["primary"]
    rows = []
    for h_key, h_lab in zip(HORIZONS, H_LABELS):
        for key, label, _, _ in METHODS:
            rows.append({"horizon": h_lab, "method": label,
                         "mae_8bit_V": primary[h_key][key]["mae_V"],
                         "mae_unquant_V": primary[h_key][key]["mae_unquant_V"],
                         "degradation_abs_V": primary[h_key][key]["degradation_abs_V"],
                         "degradation_pct": primary[h_key][key]["degradation_pct"]})
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT / "quantization_horizon_payload_data.csv", index=False)
    print(f"Data CSV written to {OUT}/quantization_horizon_payload_data.csv")


if __name__ == "__main__":
    main()
