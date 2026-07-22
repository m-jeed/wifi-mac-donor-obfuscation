#!/usr/bin/env python
# coding: utf-8
"""
04_aggregate_and_plot.py
------------------------
Aggregates classification results. Produces paper tables (T1-T5) and figures (F1-F5).

Usage:
    python 04_aggregate_and_plot.py --results-dir results/classification \\
        --costs-dir data --tables-dir results/paper_tables --figures-dir results/paper_figures

Requires: numpy, pandas, matplotlib
"""

import os, sys, csv, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm as mpl_cm

FEATURE_DEFINITIONS = [
    ("total_packets",  "n = |P|, count of packets in window",              "count",   "size"),
    ("total_bytes",    "Sum s_i, sum of packet lengths",                   "bytes",   "size"),
    ("unique_sizes",   "|{s_i}|, count of distinct packet sizes",          "count",   "size"),
    ("avg_pkt_size",   "(1/n) Sum s_i, mean packet length",               "bytes",   "size"),
    ("std_pkt_size",   "sqrt((1/n) Sum (s_i - mean)^2)",                  "bytes",   "size"),
    ("max_pkt_size",   "max(s_i), maximum packet length",                  "bytes",   "size"),
    ("mode_pkt_size",  "argmax_v |{i: s_i=v}|, most frequent size",       "bytes",   "size"),
    ("var_pkt_size",   "(1/n) Sum (s_i - mean)^2, variance of sizes",     "bytes^2", "size"),
    ("var_size_freq",  "Var of size-frequency counts",                      "count^2", "size"),
    ("mean_iat",       "Mean inter-arrival time",                           "seconds", "timing"),
    ("median_iat",     "Median IAT",                                        "seconds", "timing"),
    ("var_iat",        "Variance of IATs",                                  "s^2",     "timing"),
    ("std_iat",        "Std dev of IATs",                                   "seconds", "timing"),
    ("skew_iat",       "Skewness of IATs",                                  "-",       "timing"),
    ("kurt_iat",       "Excess kurtosis of IATs",                           "-",       "timing"),
    ("min_iat",        "Minimum IAT",                                       "seconds", "timing"),
    ("max_iat",        "Maximum IAT",                                       "seconds", "timing"),
    ("bytes_per_sec",  "total_bytes / window_duration",                     "bytes/s", "rate"),
]

MODEL_NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "knn": "KNN",
               "svmrbf": "SVM-RBF", "logreg": "Logistic Regression",
               "mlp": "MLP", "gnb": "Gaussian NB", "extratrees": "Extra-Trees"}
METHODS = ["baseline", "fixed", "exponential", "uniform", "donor"]
MODELS = ["rf", "xgb", "knn", "svmrbf", "logreg", "mlp", "gnb", "extratrees"]

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 10})


def load_all_results(results_dir):
    records = []
    for method in METHODS:
        method_dir = os.path.join(results_dir, method)
        if not os.path.isdir(method_dir): continue
        for scenario_name in os.listdir(method_dir):
            scenario_dir = os.path.join(method_dir, scenario_name)
            if not os.path.isdir(scenario_dir): continue
            parts = scenario_name.split("_")
            window = int(parts[0].replace("w", ""))
            delta = 0.0 if method == "baseline" else float(parts[1].replace("d", ""))
            for model_key in MODELS:
                metrics_path = os.path.join(scenario_dir, model_key, "metrics.json")
                if not os.path.exists(metrics_path): continue
                with open(metrics_path) as fh: metrics = json.load(fh)
                records.append({
                    "method": method, "window": window, "delta": delta,
                    "model_key": model_key, "model_name": MODEL_NAMES.get(model_key, model_key),
                    "accuracy_mean": metrics.get("accuracy_mean", 0),
                    "accuracy_std": metrics.get("accuracy_std", 0),
                    "balanced_accuracy_mean": metrics.get("balanced_accuracy_mean", 0),
                    "balanced_accuracy_std": metrics.get("balanced_accuracy_std", 0),
                    "macro_f1_mean": metrics.get("macro_f1_mean", 0),
                    "macro_f1_std": metrics.get("macro_f1_std", 0),
                    "mean_train_time_s": metrics.get("mean_train_time_s", 0),
                    "per_class": metrics.get("per_class", {}),
                    "confusion_matrix": metrics.get("confusion_matrix", []),
                    "feature_importance": metrics.get("feature_importance", []),
                    "n_samples": metrics.get("n_samples", 0),
                    "class_names": metrics.get("class_names", []),
                    "class_distribution": metrics.get("class_distribution", {}),
                })
    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} result records")
    return df


# ── Tables ──

def generate_T1(tables_dir):
    path = os.path.join(tables_dir, "T1_feature_definitions.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Feature", "Mathematical Definition", "Unit", "Category"])
        for row in FEATURE_DEFINITIONS: w.writerow(row)
    print(f"  T1: {path}")

def generate_T2(tables_dir, costs_dir):
    path = os.path.join(tables_dir, "T2_zero_window_prevalence.csv")
    rows = []
    for method in METHODS:
        method_dir = os.path.join(costs_dir, method)
        if not os.path.isdir(method_dir): continue
        for scenario_name in sorted(os.listdir(method_dir)):
            zw_path = os.path.join(method_dir, scenario_name, "zero_windows.json")
            if not os.path.exists(zw_path): continue
            with open(zw_path) as fh: zw = json.load(fh)
            for device, info in zw.get("per_device", {}).items():
                rows.append({"method": zw.get("method"), "window_s": zw.get("window_sec"),
                             "delta": zw.get("delta"), "device": device,
                             "total_windows": info.get("total_windows", 0),
                             "zero_windows": info.get("zero_windows", 0),
                             "zero_pct": info.get("zero_pct", 0)})
    if rows: pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  T2: {path} ({len(rows)} rows)")

def generate_T3(tables_dir, df):
    path = os.path.join(tables_dir, "T3_class_balance.csv")
    rows = []
    for (method, window, delta), grp in df.groupby(["method", "window", "delta"]):
        first = grp.iloc[0]
        dist = first.get("class_distribution", {})
        total = sum(dist.values()) if dist else first.get("n_samples", 0)
        for cls, count in dist.items():
            rows.append({"method": method, "window_s": window, "delta": delta,
                         "device": cls, "n_windows": count,
                         "proportion": round(count/total, 4) if total > 0 else 0})
    if rows: pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  T3: {path}")

def generate_T4(tables_dir):
    path = os.path.join(tables_dir, "T4_model_specifications.csv")
    specs = [
        ("Random Forest","Classical Ensemble","n_estimators=200, max_depth=None, min_samples_leaf=2","O(n*m*log(n)*T)","Widely used baseline ensemble; robust to overfitting."),
        ("XGBoost","Gradient Boosting","n_estimators=200, max_depth=6, lr=0.1, subsample=0.8","O(n*m*d*T)","State-of-the-art gradient boosting; top performer on tabular data."),
        ("KNN","Instance-Based","k=5, weights=distance, metric=minkowski","O(n*m)/query","Non-parametric; captures local decision boundaries."),
        ("SVM-RBF","Kernel Method","kernel=rbf, C=10.0, gamma=scale","O(n^2*m)-O(n^3)","Powerful nonlinear classifier via RBF kernel."),
        ("Logistic Regression","Linear Model","C=1.0, solver=lbfgs, max_iter=1000","O(n*m*C)","Linear baseline; tests linear separability."),
        ("MLP","Neural Network","layers=(128,64), relu, early_stopping","O(n*m*h*L*E)","Feedforward NN; tests deep nonlinear representations."),
        ("Gaussian NB","Probabilistic","(no hyperparameters)","O(n*m)","Naive Bayes; extremely fast baseline."),
        ("Extra-Trees","Randomized Ensemble","n_estimators=200, max_depth=None, min_samples_leaf=2","O(n*m*T)","More randomized than RF; often lower variance."),
    ]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Model","Family","Hyperparameters","Complexity","Attacker Rationale"])
        for row in specs: w.writerow(row)
    print(f"  T4: {path}")

def generate_T5(tables_dir, df):
    path = os.path.join(tables_dir, "T5_classifier_regime_bridge.csv")
    rows = []
    for (method, window, delta), grp in df.groupby(["method", "window", "delta"]):
        top3 = grp.nlargest(3, "balanced_accuracy_mean")
        for rank, (_, row) in enumerate(top3.iterrows(), 1):
            rows.append({"method": method, "window_s": window, "delta": delta, "rank": rank,
                         "model": row["model_name"],
                         "balanced_accuracy": f"{row['balanced_accuracy_mean']:.4f}+/-{row['balanced_accuracy_std']:.4f}",
                         "macro_f1": f"{row['macro_f1_mean']:.4f}+/-{row['macro_f1_std']:.4f}"})
    if rows: pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  T5: {path}")


# ── Figures (pure matplotlib, no seaborn) ──

def _heatmap(ax, data, row_labels, col_labels, title, cmap="RdYlGn_r", vmin=0, vmax=1, fmt=".3f"):
    """Draw a heatmap with annotated values using pure matplotlib."""
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_yticks(range(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(row_labels, fontsize=8)
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            val = data[i, j]
            color = "white" if val > (vmin + vmax) / 2 else "black"
            ax.text(j, i, f"{val:{fmt}}", ha="center", va="center", fontsize=6, color=color)
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.8)

def generate_F1(figures_dir, df):
    baseline = df[df["method"] == "baseline"]
    if baseline.empty: print("  F1: No baseline data"); return
    max_win = baseline["window"].max()
    bl = baseline[baseline["window"] == max_win]
    target_models = ["rf", "xgb", "svmrbf", "mlp"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, mkey in zip(axes.flat, target_models):
        row = bl[bl["model_key"] == mkey]
        if row.empty: ax.set_visible(False); continue
        row = row.iloc[0]
        cm_data = np.array(row["confusion_matrix"], dtype=float)
        classes = row["class_names"]
        cm_norm = cm_data / cm_data.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)
        _heatmap(ax, cm_norm, classes, classes,
                 f"{MODEL_NAMES[mkey]}\n(Bal.Acc: {row['balanced_accuracy_mean']:.3f})",
                 cmap="Blues")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.suptitle(f"Baseline Confusion Matrices (window={max_win}s)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    for ext in ["pdf", "png"]: fig.savefig(os.path.join(figures_dir, f"F1_baseline_confusion.{ext}"))
    plt.close(); print("  F1: Saved")

def generate_F2(figures_dir, df):
    obf = df[df["method"] != "baseline"]
    if obf.empty: print("  F2: No data"); return
    for method in ["fixed", "exponential", "uniform", "donor"]:
        mdf = obf[obf["method"] == method].copy()
        if mdf.empty: continue
        mdf["regime"] = mdf.apply(lambda r: f"w{r['window']}_d{r['delta']}", axis=1)
        pivot = mdf.pivot_table(index="model_name", columns="regime", values="balanced_accuracy_mean", aggfunc="mean")
        def sort_key(col):
            parts = col.split("_"); return (int(parts[0].replace("w","")), float(parts[1].replace("d","")))
        pivot = pivot[sorted(pivot.columns, key=sort_key)]
        fig, ax = plt.subplots(figsize=(max(16, len(pivot.columns)*0.5), 6))
        _heatmap(ax, pivot.values, pivot.index.tolist(), pivot.columns.tolist(),
                 f"Attacker Performance — {method.title()} Method", cmap="RdYlGn_r")
        ax.set_xlabel("Defender Configuration"); ax.set_ylabel("Attacker Classifier")
        plt.tight_layout()
        for ext in ["pdf","png","svg"]: fig.savefig(os.path.join(figures_dir, f"F2_heatmap_{method}.{ext}"))
        plt.close()
    print("  F2: Saved")

def generate_F3(figures_dir, df):
    obf = df[df["method"] != "baseline"]
    if obf.empty: print("  F3: No data"); return
    for model_key in ["rf", "xgb"]:
        mdf = obf[obf["model_key"] == model_key]
        if mdf.empty: continue
        deltas = sorted(mdf["delta"].unique())
        n_cols = min(4, len(deltas)); n_rows = int(np.ceil(len(deltas)/n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows), sharex=True, sharey=True, squeeze=False)
        colors = {"fixed": "#e41a1c", "exponential": "#377eb8", "uniform": "#4daf4a", "donor": "#984ea3"}
        for idx, d in enumerate(deltas):
            ax = axes[idx//n_cols][idx%n_cols]
            ddf = mdf[mdf["delta"] == d]
            for method in ["fixed","exponential","uniform","donor"]:
                sub = ddf[ddf["method"]==method].sort_values("window")
                if sub.empty: continue
                ax.plot(sub["window"], sub["balanced_accuracy_mean"], marker="o",
                        label=method.title(), linewidth=1.5, color=colors[method])
                ax.fill_between(sub["window"],
                                sub["balanced_accuracy_mean"]-sub["balanced_accuracy_std"],
                                sub["balanced_accuracy_mean"]+sub["balanced_accuracy_std"], alpha=0.15, color=colors[method])
            ax.set_title(f"delta={d}s", fontsize=10); ax.set_ylim(0, 1.05)
            ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
            ax.set_xlabel("Window (s)"); ax.set_ylabel("Balanced Accuracy")
        for idx in range(len(deltas), n_rows*n_cols): axes[idx//n_cols][idx%n_cols].set_visible(False)
        fig.suptitle(f"Window x Method Interaction ({MODEL_NAMES[model_key]})", fontsize=13, fontweight="bold")
        plt.tight_layout()
        for ext in ["pdf","png","svg"]: fig.savefig(os.path.join(figures_dir, f"F3_interaction_{model_key}.{ext}"))
        plt.close()
    print("  F3: Saved")

def generate_F4(figures_dir, df):
    all_data = []
    for _, row in df.iterrows():
        for device, metrics in row.get("per_class", {}).items():
            all_data.append({"device": device, "method": row["method"], "recall": metrics.get("recall_mean", 0)})
    if not all_data: print("  F4: No data"); return
    pdf = pd.DataFrame(all_data)
    devices = sorted(pdf["device"].unique())
    fig, axes = plt.subplots(1, len(devices), figsize=(4*len(devices), 5), sharey=True)
    if len(devices) == 1: axes = [axes]
    for ax, dev in zip(axes, devices):
        obf_data = pdf[(pdf["device"]==dev) & (pdf["method"]!="baseline")]["recall"].values
        bl_data = pdf[(pdf["device"]==dev) & (pdf["method"]=="baseline")]["recall"].values
        if len(obf_data) > 0: ax.violinplot([obf_data], positions=[0], showmeans=True, showmedians=True)
        if len(bl_data) > 0:
            ax.axhline(bl_data.mean(), color="red", linestyle="--", label=f"Baseline: {bl_data.mean():.3f}")
            ax.legend(fontsize=8)
        ax.set_title(dev, fontsize=12, fontweight="bold")
        ax.set_ylabel("Recall" if ax==axes[0] else ""); ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([]); ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("Per-Device Recall Distribution Across Obfuscation Regimes", fontsize=13, fontweight="bold")
    plt.tight_layout()
    for ext in ["pdf","png","svg"]: fig.savefig(os.path.join(figures_dir, f"F4_per_device_recall.{ext}"))
    plt.close(); print("  F4: Saved")

def generate_F5(figures_dir, df, costs_dir):
    obf = df[df["method"] != "baseline"]
    if obf.empty: print("  F5: No data"); return
    cost_map = {}
    for method in ["fixed","exponential","uniform","donor"]:
        method_dir = os.path.join(costs_dir, method)
        if not os.path.isdir(method_dir): continue
        for sn in os.listdir(method_dir):
            cp = os.path.join(method_dir, sn, "defender_costs.json")
            if not os.path.exists(cp): continue
            with open(cp) as fh: data = json.load(fh)
            pd_dev = data.get("per_device", {})
            avg_gap = np.mean([v.get("mean_injection_gap",0) for v in pd_dev.values()]) if pd_dev else 0
            cost_map[(method, sn)] = avg_gap
    plot_data = []
    for _, row in obf.iterrows():
        sid = f"w{row['window']}_d{row['delta']}"
        cost = cost_map.get((row["method"], sid), 0)
        plot_data.append({"method": row["method"], "privacy": 1-row["balanced_accuracy_mean"], "cost": cost})
    pdf = pd.DataFrame(plot_data)
    pareto_df = pdf.groupby(["method","cost"]).agg(privacy=("privacy","min")).reset_index()

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = {"fixed":"#e41a1c","exponential":"#377eb8","uniform":"#4daf4a","donor":"#984ea3"}
    markers = {"fixed":"o","exponential":"s","uniform":"^","donor":"D"}
    for method in ["fixed","exponential","uniform","donor"]:
        mdf = pareto_df[pareto_df["method"]==method]
        if mdf.empty: continue
        ax.scatter(mdf["cost"], mdf["privacy"], c=colors[method], marker=markers[method],
                   label=method.title(), alpha=0.7, s=40, edgecolors="black", linewidth=0.5)
    ax.set_xlabel("Defender Cost (mean injection gap, s)", fontsize=11)
    ax.set_ylabel("Privacy (1 - Balanced Accuracy)", fontsize=11)
    ax.set_title("Pareto Frontier: Privacy vs. Defender Cost", fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    for ext in ["pdf","png","svg"]: fig.savefig(os.path.join(figures_dir, f"F5_pareto_frontier.{ext}"))
    plt.close(); print("  F5: Saved")


def export_payoff_matrix(df, tables_dir):
    rows = []
    for _, r in df.iterrows():
        label = f"baseline_w{r['window']}" if r["method"]=="baseline" else f"{r['method']}_w{r['window']}_d{r['delta']}"
        rows.append({"defender_config": label, "model_key": r["model_key"],
                      "balanced_accuracy_mean": r["balanced_accuracy_mean"],
                      "balanced_accuracy_std": r["balanced_accuracy_std"]})
    rdf = pd.DataFrame(rows)
    pivot = rdf.pivot_table(index="defender_config", columns="model_key", values="balanced_accuracy_mean", aggfunc="mean")
    pivot_std = rdf.pivot_table(index="defender_config", columns="model_key", values="balanced_accuracy_std", aggfunc="mean")
    pivot.to_csv(os.path.join(tables_dir, "payoff_matrix.csv"))
    pivot_std.to_csv(os.path.join(tables_dir, "payoff_matrix_std.csv"))
    print(f"  Payoff matrix: {pivot.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--costs-dir", required=True)
    parser.add_argument("--tables-dir", required=True)
    parser.add_argument("--figures-dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.tables_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    df = load_all_results(args.results_dir)
    if df.empty: print("ERROR: No results found!"); sys.exit(1)

    print("\nGenerating tables...")
    generate_T1(args.tables_dir); generate_T2(args.tables_dir, args.costs_dir)
    generate_T3(args.tables_dir, df); generate_T4(args.tables_dir)
    generate_T5(args.tables_dir, df)

    print("\nExporting payoff matrix...")
    export_payoff_matrix(df, args.tables_dir)

    print("\nGenerating figures...")
    generate_F1(args.figures_dir, df); generate_F2(args.figures_dir, df)
    generate_F3(args.figures_dir, df); generate_F4(args.figures_dir, df)
    generate_F5(args.figures_dir, df, args.costs_dir)

    print("\nDone!")

if __name__ == "__main__":
    main()
