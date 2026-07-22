#!/usr/bin/env python3
"""
Regenerate Figure 5 (metric comparison, 4 panels) with Palatino fonts and
a readable legend.

Run from v3/:
    python make_fig5_metric_comparison.py --root results \
        --outdir results/paper_figures

Reads metrics.json (or falls back to cv_fold_results.csv) for each
scenario/classifier under results/classification/. Output overwrites
F8_metric_comparison_4panel.[pdf|png].
"""
import argparse
import json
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
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 10,
})

# (panel title, scenario path). Third panel matches the manuscript's
# current caption (delta = 0.1); donor is delta-independent, so swap the
# path to donor/w30_d5.0 only if you also change the caption to 5.0.
SCENARIOS = [
    ("Baseline (w=30 s)", "classification/baseline/w30_baseline"),
    ("Donor (w=10 s, $\\delta$=5.0)", "classification/donor/w10_d5.0"),
    ("Donor (w=30 s, $\\delta$=0.1)", "classification/donor/w30_d0.1"),
    ("Donor (w=60 s, $\\delta$=5.0)", "classification/donor/w60_d5.0"),
]
CLASSIFIERS = [("rf", "Random Forest"), ("xgb", "XGBoost"), ("knn", "KNN"),
               ("svmrbf", "SVM-RBF"), ("logreg", "Logistic Regression"),
               ("mlp", "MLP"), ("gnb", "Gaussian NB"),
               ("extratrees", "Extra-Trees")]
METRICS = [("accuracy", "Accuracy", "#4878A8"),
           ("balanced_accuracy", "Balanced Accuracy", "#C4645C"),
           ("macro_f1", "Macro-F1", "#7A9A5A")]


def find_value(d, metric):
    """Robustly pull (mean, std) for a metric from a metrics.json dict."""
    aliases = {
        "accuracy": ["accuracy", "acc", "plain_accuracy"],
        "balanced_accuracy": ["balanced_accuracy", "bal_acc",
                              "balanced_acc"],
        "macro_f1": ["macro_f1", "f1_macro", "macro-f1", "macrof1"],
    }[metric]
    keys = {k.lower(): k for k in d.keys()}

    def get(*cands):
        for c in cands:
            if c in keys:
                v = d[keys[c]]
                if isinstance(v, (int, float)):
                    return float(v)
        return None

    mean = None
    std = None
    for a in aliases:
        if mean is None:
            mean = get(a + "_mean", a)
        if std is None:
            std = get(a + "_std", a + "_stdev", a + "_sd")
    # nested dicts like {"balanced_accuracy": {"mean": .., "std": ..}}
    if mean is None:
        for a in aliases:
            if a in keys and isinstance(d[keys[a]], dict):
                sub = d[keys[a]]
                mean = sub.get("mean")
                std = sub.get("std", sub.get("stdev"))
                break
    return mean, std


def from_cv_csv(path, metric):
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    cand = None
    if metric == "balanced_accuracy":
        cand = next((c for lc, c in cols.items() if "balanced" in lc), None)
    elif metric == "macro_f1":
        cand = next((c for lc, c in cols.items()
                     if "f1" in lc and "macro" in lc), None) \
            or next((c for lc, c in cols.items() if "f1" in lc), None)
    else:
        cand = next((c for lc, c in cols.items()
                     if "accuracy" in lc and "balanced" not in lc), None)
    if cand is None:
        return None, None
    return float(df[cand].mean()), float(df[cand].std())


def load_cell(scen_dir, clf, metric):
    mj = scen_dir / clf / "metrics.json"
    if mj.exists():
        with open(mj) as f:
            d = json.load(f)
        mean, std = find_value(d, metric)
        if mean is not None:
            return mean, (std or 0.0)
    csv = scen_dir / clf / "cv_fold_results.csv"
    if csv.exists():
        mean, std = from_cv_csv(csv, metric)
        if mean is not None:
            return mean, (std or 0.0)
    return np.nan, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results",
                    help="directory containing classification/")
    ap.add_argument("--outdir", default="results/paper_figures")
    args = ap.parse_args()
    root = Path(args.root)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharey=True)
    x = np.arange(len(CLASSIFIERS))
    width = 0.26
    handles = None

    for ax, (title, rel) in zip(axes.flat, SCENARIOS):
        scen_dir = root / rel
        if not scen_dir.exists():
            print(f"WARNING: {scen_dir} not found, panel left empty")
            ax.set_title(title)
            continue
        bars = []
        for k, (mkey, mlabel, color) in enumerate(METRICS):
            means, stds = [], []
            for clf, _ in CLASSIFIERS:
                m, s = load_cell(scen_dir, clf, mkey)
                means.append(m)
                stds.append(s)
            b = ax.bar(x + (k - 1) * width, means, width, yerr=stds,
                       capsize=2, error_kw={"linewidth": 0.8},
                       label=mlabel, color=color,
                       edgecolor="black", linewidth=0.4)
            bars.append(b)
        handles = bars
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in CLASSIFIERS],
                           rotation=35, ha="right")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linewidth=0.4, color="#DDDDDD")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Score")

    fig.legend(handles=[h[0] for h in handles],
               labels=[m[1] for m in METRICS],
               loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"F8_metric_comparison_4panel.{ext}", dpi=300,
                    bbox_inches="tight")
    print(f"Wrote F8_metric_comparison_4panel.[pdf|png] to {out}")


if __name__ == "__main__":
    main()
