#!/usr/bin/env python
"""Generate ROC curves for baseline vs donor defense."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino Linotype", "Palatino", "TeX Gyre Pagella",
                   "URW Palladio L", "P052", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 12,
    "legend.fontsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
})



from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

FEATURE_COLS = [
    "total_packets","total_bytes","unique_sizes","avg_pkt_size","std_pkt_size",
    "max_pkt_size","mode_pkt_size","var_pkt_size","var_size_freq","mean_iat",
    "median_iat","var_iat","std_iat","skew_iat","kurt_iat","min_iat","max_iat","bytes_per_sec"]

MODELS = {
    "rf": ("Random Forest", lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=1), False),
    "knn": ("KNN", lambda: KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=1), True),
    "logreg": ("Logistic Regression", lambda: LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42), True),
    "mlp": ("MLP", lambda: MLPClassifier(hidden_layer_sizes=(128,64), max_iter=500, early_stopping=True, random_state=42), True),
    "gnb": ("Gaussian NB", lambda: GaussianNB(), False),
    "extratrees": ("Extra-Trees", lambda: ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=1), False),
}
if HAS_XGB:
    MODELS["xgb"] = ("XGBoost", lambda: XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=1, eval_metric="mlogloss"), False)

SCENARIOS = {
    "Baseline (w=30s)": "v3/data/baseline/w30_baseline/features.csv",
    "Donor (w=60s, δ=5.0)": "v3/data/donor/w60_d5.0/features.csv",
}

fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(8*len(SCENARIOS), 7))
if len(SCENARIOS) == 1: axes = [axes]

for ax, (scenario_name, csv_path) in zip(axes, SCENARIOS.items()):
    df = pd.read_csv(csv_path)
    X = np.nan_to_num(df[FEATURE_COLS].values.astype(np.float64))
    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)
    classes = le.classes_
    n_classes = len(classes)
    y_bin = label_binarize(y, classes=range(n_classes))

    groups = df["group_id"].values if "group_id" in df.columns else None
    n_groups = len(np.unique(groups)) if groups is not None else 0
    if n_groups >= 10:
        cv = GroupKFold(n_splits=10)
        splits = list(cv.split(X, y, groups))
    else:
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        splits = list(cv.split(X, y))

    for model_key, (model_name, constructor, needs_scaler) in MODELS.items():
        y_score_all = np.zeros((len(y), n_classes))
        y_true_all = np.zeros(len(y), dtype=int)

        for train_idx, test_idx in splits:
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            if needs_scaler:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)
            clf = constructor()
            clf.fit(X_train, y_train)
            if hasattr(clf, "predict_proba"):
                y_score_all[test_idx] = clf.predict_proba(X_test)
            else:
                # fallback: one-hot predictions
                pred = clf.predict(X_test)
                for i, p in enumerate(pred):
                    y_score_all[test_idx[i], p] = 1.0
            y_true_all[test_idx] = y_test

        # Macro-average ROC
        fpr_grid = np.linspace(0, 1, 200)
        tpr_interp = []
        for c in range(n_classes):
            fpr_c, tpr_c, _ = roc_curve(y_bin[:, c], y_score_all[:, c])
            tpr_interp.append(np.interp(fpr_grid, fpr_c, tpr_c))
        mean_tpr = np.mean(tpr_interp, axis=0)
        macro_auc = auc(fpr_grid, mean_tpr)

        ax.plot(fpr_grid, mean_tpr, label=f"{model_name} (AUC={macro_auc:.3f})", linewidth=1.5)

    ax.plot([0,1], [0,1], 'k--', alpha=0.3, linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(scenario_name, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10.5, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

plt.tight_layout()
fig.savefig("v3/results/paper_figures/F6_roc_curves.png", dpi=300)
fig.savefig("v3/results/paper_figures/F6_roc_curves.pdf")
fig.savefig("v3/results/paper_figures/F6_roc_curves.svg", format="svg")
print("Saved ROC curves")
