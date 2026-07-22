#!/usr/bin/env python3
"""
Pairing-aware attacker metrics from existing confusion matrices.

Computes, for every scenario/classifier under classification/:
  1. bal_acc_unaware   : pairing-unaware 4-class balanced accuracy (from CM)
  2. bal_acc_relabel   : oracle-relabeling balanced accuracy (best of the 24
                         label permutations; models a pairing-aware attacker
                         who inverts the stable identity swap)
  3. bal_acc_pair      : pair-membership balanced accuracy on the 2-superclass
                         problem {Bulb,Plug} vs {Camera,Doorbell}
  4. bal_acc_within_*  : within-pair balanced accuracy for each pair,
                         conditional on windows whose prediction stayed
                         inside the true pair

No retraining required. Run from the results root:
    python pairing_aware_metrics.py --root . --out pairing_aware_metrics.csv

Requires: pandas, numpy (both in the gt_mimicry env).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = {
    "idle": ("Bulb", "Plug"),
    "active": ("Camera", "Doorbell"),
}


def load_cm(path: Path):
    """Load a confusion matrix CSV robustly.

    Handles: labeled rows/columns or bare numeric grids; raw counts or
    row-normalized recall values. Returns (labels, row-normalized matrix,
    counts matrix or None).
    """
    df = pd.read_csv(path, index_col=0)
    # If the first column was actually data (no label index), reload bare.
    if not all(isinstance(i, str) for i in df.index):
        df = pd.read_csv(path, header=None)
        labels = [f"class{i}" for i in range(len(df))]
        mat = df.to_numpy(dtype=float)
    else:
        labels = [str(c) for c in df.columns]
        mat = df.to_numpy(dtype=float)

    row_sums = mat.sum(axis=1)
    if np.allclose(row_sums, 1.0, atol=0.02):
        # Already row-normalized (recall). Counts unavailable.
        return labels, mat, None
    norm = np.divide(mat, row_sums[:, None],
                     out=np.zeros_like(mat), where=row_sums[:, None] > 0)
    return labels, norm, mat


def balanced_accuracy(norm: np.ndarray) -> float:
    return float(np.mean(np.diag(norm)))


def best_relabeling(norm: np.ndarray):
    """Best balanced accuracy over all permutations of predicted labels."""
    n = norm.shape[0]
    best, best_perm = -1.0, None
    for perm in itertools.permutations(range(n)):
        acc = float(np.mean([norm[i, perm[i]] for i in range(n)]))
        if acc > best:
            best, best_perm = acc, perm
    return best, best_perm


def pair_metrics(labels, norm):
    """Pair-membership and within-pair balanced accuracies.

    Uses the row-normalized matrix; each row of `norm` gives, for a true
    class, the distribution of predictions. Superclass recall for a true
    class = sum of predictions falling anywhere inside its own pair.
    """
    idx = {lab: i for i, lab in enumerate(labels)}
    for members in PAIRS.values():
        for m in members:
            if m not in idx:
                return None  # unexpected labels; caller reports and skips

    # Pair-membership balanced accuracy (2 superclasses).
    superclass_recalls = []
    for members in PAIRS.values():
        cols = [idx[m] for m in members]
        for m in members:
            superclass_recalls.append(norm[idx[m], cols].sum())
    bal_pair = float(np.mean(superclass_recalls))

    # Within-pair balanced accuracy per pair, conditional on staying in-pair.
    within = {}
    for name, (a, b) in PAIRS.items():
        recalls = []
        for true, other in ((a, b), (b, a)):
            in_pair = norm[idx[true], idx[true]] + norm[idx[true], idx[other]]
            recalls.append(norm[idx[true], idx[true]] / in_pair
                           if in_pair > 0 else np.nan)
        within[name] = float(np.nanmean(recalls))

    # Within-pair under oracle relabeling (attacker may swap the two
    # in-pair labels if the swap recovers more).
    within_rel = {}
    for name, (a, b) in PAIRS.items():
        direct, swapped = [], []
        for true, other in ((a, b), (b, a)):
            in_pair = norm[idx[true], idx[true]] + norm[idx[true], idx[other]]
            if in_pair > 0:
                direct.append(norm[idx[true], idx[true]] / in_pair)
                swapped.append(norm[idx[true], idx[other]] / in_pair)
        within_rel[name] = float(max(np.mean(direct), np.mean(swapped))) \
            if direct else np.nan
    return bal_pair, within, within_rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".",
                    help="results root containing classification/")
    ap.add_argument("--out", default="pairing_aware_metrics.csv")
    args = ap.parse_args()

    rows = []
    root = Path(args.root) / "classification"
    for cm_path in sorted(root.rglob("confusion_matrix.csv")):
        clf = cm_path.parent.name
        scenario = cm_path.parent.parent.name       # e.g. w60_d5.0
        method = cm_path.parent.parent.parent.name  # e.g. donor
        try:
            labels, norm, _ = load_cm(cm_path)
        except Exception as e:
            print(f"SKIP {cm_path}: {e}")
            continue

        bal_unaware = balanced_accuracy(norm)
        bal_relabel, perm = best_relabeling(norm)
        pm = pair_metrics(labels, norm)
        if pm is None:
            print(f"SKIP {cm_path}: unexpected labels {labels}")
            continue
        bal_pair, within, within_rel = pm

        # Cross-check against metrics.json when present.
        mj = cm_path.parent / "metrics.json"
        bal_json = None
        if mj.exists():
            try:
                with open(mj) as f:
                    j = json.load(f)
                for k in ("balanced_accuracy", "balanced_accuracy_mean",
                          "bal_acc", "bal_acc_mean"):
                    if k in j:
                        bal_json = float(j[k])
                        break
            except Exception:
                pass

        perm_str = "->".join(labels[p] for p in perm)
        rows.append({
            "method": method, "scenario": scenario, "classifier": clf,
            "bal_acc_unaware_cm": round(bal_unaware, 4),
            "bal_acc_metrics_json": bal_json,
            "bal_acc_relabel": round(bal_relabel, 4),
            "relabel_perm": perm_str,
            "bal_acc_pair_membership": round(bal_pair, 4),
            "bal_acc_within_idle": round(within["idle"], 4),
            "bal_acc_within_active": round(within["active"], 4),
            "bal_acc_within_idle_relabel": round(within_rel["idle"], 4),
            "bal_acc_within_active_relabel": round(within_rel["active"], 4),
        })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")

    if len(df) == 0:
        print(f"No confusion_matrix.csv found under {root}.")
        print("Hint: --root must be the directory that directly contains "
              "classification/ (e.g. --root results when run from v3/).")
        return

    donor = df[(df.method == "donor") & (df.scenario.str.endswith("_d5.0"))]
    if len(donor):
        cols = ["scenario", "classifier", "bal_acc_unaware_cm",
                "bal_acc_relabel", "bal_acc_pair_membership",
                "bal_acc_within_idle", "bal_acc_within_active"]
        print("\nDonor (d5.0 slice = all unique donor configurations):")
        print(donor[cols].to_string(index=False))


if __name__ == "__main__":
    main()
