#!/usr/bin/env python
# coding: utf-8
"""
03_classify.py
--------------
Unified classification pipeline. One classifier per invocation, 10-fold CV.

All models use n_jobs=1 to respect Stokes ulimit -u = 100.

Usage:
    python 03_classify.py --features data/fixed/w10_d0.1/features.csv \\
        --model rf --output-dir results/classification \\
        --scenario-id w10_d0.1 --method fixed

Requires: numpy, pandas, scikit-learn, scipy
Optional: xgboost (if not installed, xgb model is unavailable)
"""

import os, sys, json, csv, argparse, warnings
import time as time_mod
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

N_FOLDS = 10
RANDOM_STATE = 42

FEATURE_COLS = [
    "total_packets", "total_bytes", "unique_sizes",
    "avg_pkt_size", "std_pkt_size", "max_pkt_size", "mode_pkt_size",
    "var_pkt_size", "var_size_freq",
    "mean_iat", "median_iat", "var_iat", "std_iat",
    "skew_iat", "kurt_iat", "min_iat", "max_iat",
    "bytes_per_sec",
]

# n_jobs=1 everywhere — Stokes ulimit -u = 100
MODEL_SPECS = {
    "rf": {
        "name": "Random Forest", "family": "Classical Ensemble",
        "constructor": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=1),
        "needs_scaler": False,
    },
    "xgb": {
        "name": "XGBoost", "family": "Gradient Boosting Ensemble",
        "constructor": lambda: XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, n_jobs=1,
            eval_metric="mlogloss") if HAS_XGB else None,
        "needs_scaler": False,
    },
    "knn": {
        "name": "KNN", "family": "Instance-Based",
        "constructor": lambda: KNeighborsClassifier(
            n_neighbors=5, weights="distance", metric="minkowski", n_jobs=1),
        "needs_scaler": True,
    },
    "svmrbf": {
        "name": "SVM-RBF", "family": "Kernel Method",
        "constructor": lambda: SVC(kernel="rbf", C=10.0, gamma="scale",
                                    random_state=RANDOM_STATE, probability=False),
        "needs_scaler": True,
    },
    "logreg": {
        "name": "Logistic Regression", "family": "Linear Model",
        "constructor": lambda: LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            random_state=RANDOM_STATE, n_jobs=1),
        "needs_scaler": True,
    },
    "mlp": {
        "name": "MLP", "family": "Neural Network",
        "constructor": lambda: MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu",
            max_iter=500, early_stopping=True, validation_fraction=0.1,
            random_state=RANDOM_STATE),
        "needs_scaler": True,
    },
    "gnb": {
        "name": "Gaussian NB", "family": "Probabilistic",
        "constructor": lambda: GaussianNB(),
        "needs_scaler": False,
    },
    "extratrees": {
        "name": "Extra-Trees", "family": "Randomized Ensemble",
        "constructor": lambda: ExtraTreesClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=1),
        "needs_scaler": False,
    },
}

MODEL_HYPERPARAMS = {
    "rf": "n_estimators=200, max_depth=None, min_samples_leaf=2",
    "xgb": "n_estimators=200, max_depth=6, lr=0.1, subsample=0.8",
    "knn": "k=5, weights=distance, metric=minkowski",
    "svmrbf": "kernel=rbf, C=10.0, gamma=scale",
    "logreg": "C=1.0, solver=lbfgs, max_iter=1000",
    "mlp": "layers=(128,64), activation=relu, early_stopping=True",
    "gnb": "(no hyperparameters)",
    "extratrees": "n_estimators=200, max_depth=None, min_samples_leaf=2",
}


def load_features(csv_path):
    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURE_COLS + ["label"] if c not in df.columns]
    if missing: raise ValueError(f"Missing columns: {missing}")
    X = df[FEATURE_COLS].values.astype(np.float64)
    y = df["label"].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    groups = df["group_id"].values if "group_id" in df.columns else None
    return X, y, groups


def select_cv_strategy(y, groups, n_folds):
    if groups is not None:
        n_groups = len(np.unique(groups))
        if n_groups >= n_folds:
            print(f"  Using GroupKFold (k={n_folds}, {n_groups} groups)")
            return GroupKFold(n_splits=n_folds), "GroupKFold"
        else:
            print(f"  Too few groups ({n_groups}), falling back to StratifiedKFold")
    print(f"  Using StratifiedKFold (k={n_folds})")
    return StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE), "StratifiedKFold"


def run_classification(X, y, groups, model_key):
    spec = MODEL_SPECS[model_key]
    print(f"\n  Model: {spec['name']} ({model_key})")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_.tolist()
    n_classes = len(class_names)

    cv, cv_strategy = select_cv_strategy(y, groups, N_FOLDS)
    splits = list(cv.split(X, y_encoded, groups) if cv_strategy == "GroupKFold"
                  else cv.split(X, y_encoded))

    fold_results, all_y_true, all_y_pred = [], [], []
    feature_importances = np.zeros(len(FEATURE_COLS))
    total_train_time = 0.0

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

        if spec["needs_scaler"]:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        clf = spec["constructor"]()
        t_start = time_mod.time()
        clf.fit(X_train, y_train)
        t_train = time_mod.time() - t_start
        total_train_time += t_train

        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=range(n_classes), average=None, zero_division=0)

        fold_results.append({
            "fold": fold_idx, "accuracy": round(acc, 6),
            "balanced_accuracy": round(bal_acc, 6),
            "macro_f1": round(float(np.mean(f1)), 6),
            "train_time_s": round(t_train, 4),
            "n_train": len(train_idx), "n_test": len(test_idx),
            "per_class_precision": [round(p, 6) for p in prec],
            "per_class_recall": [round(r, 6) for r in rec],
            "per_class_f1": [round(f, 6) for f in f1],
        })
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        if hasattr(clf, "feature_importances_"):
            feature_importances += clf.feature_importances_
        elif hasattr(clf, "coef_"):
            feature_importances += np.mean(np.abs(clf.coef_), axis=0)

    accs = [f["accuracy"] for f in fold_results]
    bal_accs = [f["balanced_accuracy"] for f in fold_results]
    macro_f1s = [f["macro_f1"] for f in fold_results]

    per_class_prec = np.array([f["per_class_precision"] for f in fold_results])
    per_class_rec = np.array([f["per_class_recall"] for f in fold_results])
    per_class_f1 = np.array([f["per_class_f1"] for f in fold_results])

    cm = confusion_matrix(all_y_true, all_y_pred, labels=range(n_classes))

    if np.sum(feature_importances) > 0:
        feature_importances /= len(splits)
    fi_order = np.argsort(feature_importances)[::-1]
    fi_ranked = [{"feature": FEATURE_COLS[i], "importance": round(float(feature_importances[i]), 6)} for i in fi_order]

    results = {
        "model_key": model_key, "model_name": spec["name"],
        "model_family": spec["family"],
        "hyperparameters": MODEL_HYPERPARAMS[model_key],
        "cv_strategy": cv_strategy, "n_folds": len(splits),
        "class_names": class_names, "n_samples": len(y),
        "class_distribution": {cn: int(np.sum(y == cn)) for cn in class_names},
        "accuracy_mean": round(float(np.mean(accs)), 6),
        "accuracy_std": round(float(np.std(accs)), 6),
        "balanced_accuracy_mean": round(float(np.mean(bal_accs)), 6),
        "balanced_accuracy_std": round(float(np.std(bal_accs)), 6),
        "macro_f1_mean": round(float(np.mean(macro_f1s)), 6),
        "macro_f1_std": round(float(np.std(macro_f1s)), 6),
        "per_class": {
            class_names[c]: {
                "precision_mean": round(float(np.mean(per_class_prec[:, c])), 6),
                "precision_std": round(float(np.std(per_class_prec[:, c])), 6),
                "recall_mean": round(float(np.mean(per_class_rec[:, c])), 6),
                "recall_std": round(float(np.std(per_class_rec[:, c])), 6),
                "f1_mean": round(float(np.mean(per_class_f1[:, c])), 6),
                "f1_std": round(float(np.std(per_class_f1[:, c])), 6),
            } for c in range(n_classes)
        },
        "confusion_matrix": cm.tolist(),
        "feature_importance": fi_ranked,
        "total_train_time_s": round(total_train_time, 4),
        "mean_train_time_s": round(total_train_time / len(splits), 4),
        "fold_results": fold_results,
    }

    print(f"    Accuracy:          {results['accuracy_mean']:.4f} +/- {results['accuracy_std']:.4f}")
    print(f"    Balanced Accuracy: {results['balanced_accuracy_mean']:.4f} +/- {results['balanced_accuracy_std']:.4f}")
    print(f"    Macro F1:          {results['macro_f1_mean']:.4f} +/- {results['macro_f1_std']:.4f}")
    print(f"    Train time:        {results['total_train_time_s']:.2f}s total")
    return results


def save_results(results, output_dir, method, scenario_id, model_key):
    result_dir = os.path.join(output_dir, method, scenario_id, model_key)
    os.makedirs(result_dir, exist_ok=True)
    with open(os.path.join(result_dir, "metrics.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    cm = np.array(results["confusion_matrix"])
    with open(os.path.join(result_dir, "confusion_matrix.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([""] + results["class_names"])
        for i, cn in enumerate(results["class_names"]):
            w.writerow([cn] + cm[i].tolist())
    fold_cols = ["fold","accuracy","balanced_accuracy","macro_f1","train_time_s","n_train","n_test"]
    with open(os.path.join(result_dir, "cv_fold_results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fold_cols, extrasaction="ignore")
        w.writeheader()
        for fr in results["fold_results"]: w.writerow(fr)
    print(f"  Results saved to: {result_dir}")


def main():
    parser = argparse.ArgumentParser(description="Classify one (scenario x model) pair")
    parser.add_argument("--features", required=True)
    parser.add_argument("--model", required=True, choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()

    if args.model == "xgb" and not HAS_XGB:
        print("ERROR: xgboost not installed. Install with: pip install xgboost")
        sys.exit(1)

    print(f"Loading features from {args.features}")
    X, y, groups = load_features(args.features)
    print(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"  Classes: {np.unique(y).tolist()}")

    results = run_classification(X, y, groups, args.model)
    results["scenario_id"] = args.scenario_id
    results["method"] = args.method
    results["features_path"] = args.features

    save_results(results, args.output_dir, args.method, args.scenario_id, args.model)

if __name__ == "__main__":
    main()
