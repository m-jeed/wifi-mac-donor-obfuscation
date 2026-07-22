#!/usr/bin/env python3
"""
Regenerate Figure 11 (Pareto frontier: privacy vs. defender cost) with a
log-scale cost axis, Palatino fonts, larger markers, and annotated Nash
equilibrium configurations.

Privacy per configuration = 1 - max over classifiers of fold-mean balanced
accuracy (from metrics.json values collected in pairing_aware_metrics.csv).
Defender cost = mean injection gap: delta for the synthetic methods, and
the mean donor-stream gap (8.999 s, from Table 2 durations/packet counts)
for donor, matching the original figure exactly.

Run from v3/:
    python make_fig11_pareto.py --csv pairing_aware_metrics.csv \
        --outdir results/paper_figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino Linotype", "Palatino", "TeX Gyre Pagella",
                   "URW Palladio L", "P052", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# Donor mean injection gap: mean over devices of (donor trace duration /
# donor packet count), Table 2. (1784/459 + 1605/50 + 1820/630907 +
# 1807/218551) / 4 = 8.999 s.
DONOR_GAP = ((1784 / 459) + (1605 / 50) + (1820 / 630907)
             + (1807 / 218551)) / 4

STYLE = {  # method -> (label, color, marker)
    "fixed":       ("Fixed",       "#C0504D", "o"),
    "exponential": ("Exponential", "#4F81BD", "s"),
    "uniform":     ("Uniform",     "#6E9A54", "^"),
    "donor":       ("Donor",       "#8064A2", "D"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="pairing_aware_metrics.csv")
    ap.add_argument("--outdir", default="results/paper_figures")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["w"] = df.scenario.str.extract(r"w(\d+)_").astype(int)
    df["delta"] = df.scenario.str.extract(r"_d([\d.]+)$").astype(float)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    # Synthetic methods: one point per (method, window, delta); x = delta.
    for m in ("fixed", "exponential", "uniform"):
        label, color, marker = STYLE[m]
        sub = df[df.method == m]
        pts = (sub.groupby(["w", "delta"]).bal_acc_metrics_json.max()
               .reset_index())
        ax.scatter(pts.delta, 1 - pts.bal_acc_metrics_json, s=42,
                   color=color, marker=marker, alpha=0.65,
                   edgecolors="black", linewidths=0.5, label=label,
                   zorder=3)

    # Donor: six unique configurations (delta-independent, take d5.0
    # slice); all share the same cost.
    label, color, marker = STYLE["donor"]
    don = df[(df.method == "donor") & (df.delta == 5.0)]
    dpts = don.groupby("w").bal_acc_metrics_json.max().reset_index()
    ax.scatter([DONOR_GAP] * len(dpts), 1 - dpts.bal_acc_metrics_json,
               s=70, color=color, marker=marker, alpha=0.9,
               edgecolors="black", linewidths=0.7, label=label, zorder=4)

    # Annotate the two Nash-equilibrium configurations.
    for w, dy in ((60, 0.0), (10, 0.0)):
        acc = float(dpts.loc[dpts.w == w, "bal_acc_metrics_json"].iloc[0])
        y = 1 - acc
        ax.annotate(f"Donor $w={w}$ s (NE)", xy=(DONOR_GAP, y),
                    xytext=(DONOR_GAP * 0.13, y + 0.012 + dy),
                    fontsize=10, ha="right", va="center",
                    arrowprops=dict(arrowstyle="-", color="#666666",
                                    linewidth=0.8, shrinkA=2, shrinkB=3))

    ax.set_xscale("log")
    ax.set_xlim(6e-5, 25)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xticklabels(["0.0001", "0.001", "0.01", "0.1", "1", "10"])
    ax.set_ylim(-0.02, 0.80)
    ax.set_xlabel("Defender cost (mean injection gap, s; log scale)")
    ax.set_ylabel("Privacy (1 $-$ best-attacker balanced accuracy)")
    ax.grid(True, which="both", linewidth=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9,
              edgecolor="#CCCCCC")

    fig.tight_layout()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out / f"F5_pareto_frontier.{ext}", dpi=300,
                    bbox_inches="tight")
    print(f"Wrote F5_pareto_frontier.[pdf|png|svg] to {out}")


if __name__ == "__main__":
    main()
