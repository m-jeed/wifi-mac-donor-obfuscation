#!/usr/bin/env python
# coding: utf-8
"""
05_game_theory_analysis.py
--------------------------
Game-theoretic analysis for the IoT fingerprinting game.

Model: Finite two-player zero-sum game in normal form.
  - Defender (D): chooses obfuscation configuration (193 strategies)
  - Attacker (A): chooses classifier (8 strategies)
  - Payoff u(d, a) = balanced accuracy (attacker wants high, defender wants low)

Analysis:
  1. Pure-strategy Nash equilibrium (saddle point check)
  2. Mixed-strategy NE via linear programming
  3. Robustness analysis using CV standard deviations
  4. Attacker/defender costs and net utilities
  5. Pareto frontier for defender (privacy vs. latency)

Usage:
    python 05_game_theory_analysis.py \\
        --payoff-matrix /path/to/payoff_matrix.csv \\
        --payoff-std /path/to/payoff_matrix_std.csv \\
        --costs-dir /path/to/simulation/output \\
        --results-dir /path/to/classification/results \\
        --output-dir /path/to/results/game_theory

Requires: numpy, pandas, scipy
"""

import os
import sys
import json
import csv
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linprog


# ─────────────────────────── Configuration ───────────────────────────

# Net utility parameters
LAMBDA_DEFENDER = 1.0  # Weight on defender cost in utility function


# ──────────────────── Payoff Matrix Loading ──────────────────────────

def load_payoff_matrix(csv_path):
    """
    Load payoff matrix from CSV.
    Returns (matrix, row_labels, col_labels).
    Matrix[i,j] = attacker's balanced accuracy for (defender_i, attacker_j).
    """
    df = pd.read_csv(csv_path, index_col=0)
    matrix = df.values.astype(np.float64)
    row_labels = df.index.tolist()      # defender strategies
    col_labels = df.columns.tolist()    # attacker strategies
    return matrix, row_labels, col_labels


# ────────────────── Pure Strategy Analysis ───────────────────────────

def find_saddle_point(M):
    """
    Check for pure-strategy Nash equilibrium (saddle point).

    A saddle point exists at (i*, j*) if:
      M[i*, j*] = max over i of (min over j of M[i,j])  [maximin]
                = min over j of (max over i of M[i,j])  [minimax]

    Returns (i*, j*, value) or None if no saddle point.
    """
    n_rows, n_cols = M.shape

    # Maximin: defender minimizes attacker's max accuracy
    # From attacker's perspective: maximin = max_i min_j M[i,j]
    row_mins = M.min(axis=1)  # min over columns for each row
    maximin_val = row_mins.max()
    maximin_row = row_mins.argmax()

    # Minimax: min_j max_i M[i,j]
    col_maxs = M.max(axis=0)  # max over rows for each column
    minimax_val = col_maxs.min()
    minimax_col = col_maxs.argmin()

    print(f"  Maximin (attacker): {maximin_val:.6f} at row {maximin_row}")
    print(f"  Minimax (defender): {minimax_val:.6f} at col {minimax_col}")

    if np.isclose(maximin_val, minimax_val, atol=1e-6):
        print(f"  → Saddle point found! Value = {maximin_val:.6f}")
        # Find the exact saddle point(s)
        saddle_points = []
        for i in range(n_rows):
            for j in range(n_cols):
                if (np.isclose(M[i, j], maximin_val, atol=1e-6) and
                    M[i, j] == M[i, :].min() and
                    M[i, j] == M[:, j].max()):
                    saddle_points.append((i, j))
        return saddle_points, maximin_val
    else:
        print(f"  → No saddle point (gap = {minimax_val - maximin_val:.6f})")
        return None, (maximin_val, minimax_val)


# ────────────────── Mixed Strategy NE via LP ─────────────────────────

def solve_mixed_ne_attacker(M):
    """
    Solve for attacker's mixed strategy NE using linear programming.

    The attacker maximizes the game value v subject to:
      For each defender strategy i: Σ_j p_j * M[i,j] >= v
      Σ_j p_j = 1, p_j >= 0

    Reformulated as LP (minimize -v):
      min -v
      s.t. M @ p >= v * 1  →  M @ p - v * 1 >= 0
           Σ p_j = 1
           p_j >= 0, v free

    Decision variables: [p_1, ..., p_n, v]
    """
    n_def, n_att = M.shape

    # Variables: [p_1, ..., p_{n_att}, v]
    # Objective: minimize -v → c = [0, ..., 0, -1]
    c = np.zeros(n_att + 1)
    c[-1] = -1  # minimize -v

    # Inequality constraints: M @ p - v >= 0 → -M @ p + v <= 0
    A_ub = np.zeros((n_def, n_att + 1))
    A_ub[:, :n_att] = -M  # -M @ p
    A_ub[:, -1] = 1       # + v
    b_ub = np.zeros(n_def)

    # Equality: Σ p_j = 1
    A_eq = np.zeros((1, n_att + 1))
    A_eq[0, :n_att] = 1
    b_eq = np.array([1.0])

    # Bounds: p_j in [0, 1], v unbounded
    bounds = [(0, 1)] * n_att + [(None, None)]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds, method="highs")

    if result.success:
        p = result.x[:n_att]
        v = result.x[-1]
        # Clean small negatives
        p = np.maximum(p, 0)
        p /= p.sum()
        return p, v
    else:
        print(f"  WARNING: LP failed for attacker: {result.message}")
        return None, None


def solve_mixed_ne_defender(M):
    """
    Solve for defender's mixed strategy NE.

    The defender minimizes v (the max accuracy the attacker can achieve):
      min v
      s.t. For each attacker strategy j: Σ_i q_i * M[i,j] <= v
           Σ_i q_i = 1, q_i >= 0

    Decision variables: [q_1, ..., q_m, v]
    """
    n_def, n_att = M.shape

    # Variables: [q_1, ..., q_{n_def}, v]
    c = np.zeros(n_def + 1)
    c[-1] = 1  # minimize v

    # Inequality: Σ_i q_i * M[i,j] <= v → M.T @ q - v <= 0
    A_ub = np.zeros((n_att, n_def + 1))
    A_ub[:, :n_def] = M.T   # M.T @ q
    A_ub[:, -1] = -1         # - v
    b_ub = np.zeros(n_att)

    # Equality: Σ q_i = 1
    A_eq = np.zeros((1, n_def + 1))
    A_eq[0, :n_def] = 1
    b_eq = np.array([1.0])

    bounds = [(0, 1)] * n_def + [(None, None)]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds, method="highs")

    if result.success:
        q = result.x[:n_def]
        v = result.x[-1]
        q = np.maximum(q, 0)
        q /= q.sum()
        return q, v
    else:
        print(f"  WARNING: LP failed for defender: {result.message}")
        return None, None


# ───────────────── Robustness & Cost Analysis ────────────────────────

def robustness_analysis(M, M_std, row_labels, col_labels):
    """
    Check whether the NE is robust: are neighboring cells within
    one standard deviation of the equilibrium value?
    """
    # Find the minimax cell
    col_maxs = M.max(axis=0)
    minimax_col = col_maxs.argmin()
    minimax_row = M[:, minimax_col].argmax()
    v_star = M[minimax_row, minimax_col]
    v_std = M_std[minimax_row, minimax_col] if M_std is not None else 0

    # Check how many cells are within 1 std of v*
    if M_std is not None:
        within_1std = np.sum(np.abs(M - v_star) <= M_std)
        within_2std = np.sum(np.abs(M - v_star) <= 2 * M_std)
    else:
        within_1std = within_2std = 0

    # Find the range of values in the minimax column and maximin row
    col_range = M[:, minimax_col].max() - M[:, minimax_col].min()
    row_range = M[minimax_row, :].max() - M[minimax_row, :].min()

    return {
        "minimax_cell": {
            "row": row_labels[minimax_row],
            "col": col_labels[minimax_col],
            "value": round(float(v_star), 6),
            "std": round(float(v_std), 6),
        },
        "cells_within_1std": int(within_1std),
        "cells_within_2std": int(within_2std),
        "total_cells": int(M.size),
        "minimax_col_range": round(float(col_range), 6),
        "maximin_row_range": round(float(row_range), 6),
    }


def load_attacker_costs(results_dir, col_labels):
    """Load mean training time per classifier (normalized to [0,1])."""
    times = {}

    # Walk through all metrics.json to collect training times per model
    for root, dirs, files in os.walk(results_dir):
        for f in files:
            if f == "metrics.json":
                with open(os.path.join(root, f)) as fh:
                    data = json.load(fh)
                mk = data.get("model_key", "")
                t = data.get("mean_train_time_s", 0)
                times.setdefault(mk, []).append(t)

    # Average across all scenarios
    avg_times = {mk: np.mean(ts) for mk, ts in times.items()}

    # Normalize to [0, 1]
    max_t = max(avg_times.values()) if avg_times else 1
    norm_times = {mk: t / max_t for mk, t in avg_times.items()}

    costs = [norm_times.get(mk, 0) for mk in col_labels]
    return np.array(costs), avg_times


def load_defender_costs(costs_dir, row_labels):
    """Load mean injection gap per defender configuration."""
    cost_map = {}

    for method in ["baseline", "fixed", "exponential", "uniform", "donor"]:
        method_dir = os.path.join(costs_dir, method)
        if not os.path.isdir(method_dir):
            continue
        for scenario_name in os.listdir(method_dir):
            cost_path = os.path.join(method_dir, scenario_name,
                                     "defender_costs.json")
            if not os.path.exists(cost_path):
                continue
            with open(cost_path) as fh:
                data = json.load(fh)

            per_dev = data.get("per_device", {})
            if per_dev:
                avg_gap = np.mean([v.get("mean_injection_gap", 0)
                                   for v in per_dev.values()])
            else:
                avg_gap = 0

            if method == "baseline":
                key = f"baseline_w{data.get('window_sec', '')}"
            else:
                key = f"{method}_w{data.get('window_sec', '')}_d{data.get('delta', '')}"
            cost_map[key] = avg_gap

    costs = [cost_map.get(label, 0) for label in row_labels]
    return np.array(costs)


# ──────────────── Net Utilities & Pareto ─────────────────────────────

def compute_net_utilities(M, attacker_costs, defender_costs, lam=LAMBDA_DEFENDER):
    """
    Compute net utility matrices.
      U_A[i,j] = M[i,j] - C_A[j]        (attacker utility)
      U_D[i,j] = (1 - M[i,j]) - λ·C_D[i]  (defender utility)
    """
    n_def, n_att = M.shape

    # Broadcast costs
    C_A = attacker_costs[np.newaxis, :]  # shape (1, n_att)
    C_D = defender_costs[:, np.newaxis]  # shape (n_def, 1)

    U_A = M - C_A
    U_D = (1 - M) - lam * C_D

    return U_A, U_D


def compute_pareto_frontier(M, defender_costs, row_labels):
    """
    Find Pareto-optimal defender strategies.
    Criteria: maximize privacy (= 1 - max_j M[i,j]) while minimizing cost.
    """
    # Worst-case accuracy per defender strategy (best attacker)
    worst_case_acc = M.max(axis=1)
    privacy = 1 - worst_case_acc

    points = list(zip(defender_costs, privacy, row_labels))

    # Pareto: not dominated by any other point
    # (lower cost AND higher privacy dominates)
    pareto = []
    for i, (c_i, p_i, l_i) in enumerate(points):
        dominated = False
        for j, (c_j, p_j, l_j) in enumerate(points):
            if i != j and c_j <= c_i and p_j >= p_i and (c_j < c_i or p_j > p_i):
                dominated = True
                break
        if not dominated:
            pareto.append({"cost": c_i, "privacy": p_i, "config": l_i})

    pareto.sort(key=lambda x: x["cost"])
    return pareto


# ─────────────────────────── Main ────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Game-theoretic analysis")
    parser.add_argument("--payoff-matrix", required=True,
                        help="Path to payoff_matrix.csv")
    parser.add_argument("--payoff-std", default=None,
                        help="Path to payoff_matrix_std.csv")
    parser.add_argument("--costs-dir", required=True,
                        help="Root of simulation output (for defender costs)")
    parser.add_argument("--results-dir", required=True,
                        help="Root of classification results (for attacker costs)")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for game theory results")
    parser.add_argument("--lambda-def", type=float, default=LAMBDA_DEFENDER,
                        help="Weight on defender cost (default: 1.0)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load payoff matrix
    print("Loading payoff matrix...")
    M, row_labels, col_labels = load_payoff_matrix(args.payoff_matrix)
    print(f"  Shape: {M.shape} ({len(row_labels)} defender × {len(col_labels)} attacker)")

    M_std = None
    if args.payoff_std and os.path.exists(args.payoff_std):
        M_std_df = pd.read_csv(args.payoff_std, index_col=0)
        M_std = M_std_df.values.astype(np.float64)

    # ── 1. Pure-strategy NE ──
    print("\n1. Pure-Strategy Nash Equilibrium Check")
    saddle, saddle_val = find_saddle_point(M)

    # ── 2. Mixed-strategy NE ──
    print("\n2. Mixed-Strategy Nash Equilibrium")
    p_att, v_att = solve_mixed_ne_attacker(M)
    q_def, v_def = solve_mixed_ne_defender(M)

    if p_att is not None:
        print(f"  Attacker mixed NE value: {v_att:.6f}")
        active_att = [(col_labels[j], round(float(p_att[j]), 4))
                      for j in range(len(p_att)) if p_att[j] > 0.01]
        print(f"  Active attacker strategies: {active_att}")

    if q_def is not None:
        print(f"  Defender mixed NE value: {v_def:.6f}")
        active_def = [(row_labels[i], round(float(q_def[i]), 4))
                      for i in range(len(q_def)) if q_def[i] > 0.01]
        print(f"  Active defender strategies ({len(active_def)}): "
              f"{active_def[:10]}...")

    # ── 3. Robustness ──
    print("\n3. Robustness Analysis")
    robust = robustness_analysis(M, M_std, row_labels, col_labels)
    print(f"  Minimax cell: {robust['minimax_cell']}")
    print(f"  Cells within 1 std: {robust['cells_within_1std']}/{robust['total_cells']}")

    # ── 4. Costs ──
    print("\n4. Loading Costs")
    att_costs, att_raw_times = load_attacker_costs(args.results_dir, col_labels)
    def_costs = load_defender_costs(args.costs_dir, row_labels)
    print(f"  Attacker costs (norm): {dict(zip(col_labels, np.round(att_costs, 3)))}")
    print(f"  Attacker times (raw): {att_raw_times}")

    # ── 5. Net utilities ──
    print("\n5. Net Utilities")
    U_A, U_D = compute_net_utilities(M, att_costs, def_costs, args.lambda_def)

    # Best net utility for defender (minimax on U_A, or maximin on U_D)
    def_best_idx = U_D.max(axis=1).argmax()  # row maximizing worst-case U_D
    print(f"  Best defender config (max min U_D): {row_labels[def_best_idx]}")
    print(f"    U_D range: {U_D[def_best_idx].min():.4f} to {U_D[def_best_idx].max():.4f}")

    # ── 6. Pareto frontier ──
    print("\n6. Pareto Frontier")
    pareto = compute_pareto_frontier(M, def_costs, row_labels)
    print(f"  Pareto-optimal configs: {len(pareto)}")
    for p in pareto[:10]:
        print(f"    {p['config']}: privacy={p['privacy']:.4f}, cost={p['cost']:.6f}")

    # ── 7. Baseline comparison ──
    print("\n7. Baseline Comparison")
    baseline_rows = [i for i, l in enumerate(row_labels) if l.startswith("baseline")]
    if baseline_rows:
        baseline_acc = M[baseline_rows].mean(axis=0)  # avg baseline across windows
        print(f"  Baseline accuracy per classifier: "
              f"{dict(zip(col_labels, np.round(baseline_acc, 4)))}")

        # Accuracy reduction: (baseline - obfuscated) per classifier
        obf_rows = [i for i in range(len(row_labels)) if i not in baseline_rows]
        if obf_rows:
            obf_best = M[obf_rows].max(axis=0)  # best obf for each classifier
            obf_worst = M[obf_rows].min(axis=0)  # worst obf
            reduction_best = baseline_acc - obf_worst
            reduction_worst = baseline_acc - obf_best
            print(f"  Max accuracy reduction per classifier: "
                  f"{dict(zip(col_labels, np.round(reduction_best, 4)))}")

    # ── Save results ──
    print("\nSaving results...")

    ne_results = {
        "pure_strategy": {
            "saddle_points": [{"row": row_labels[s[0]], "col": col_labels[s[1]]}
                              for s in saddle] if saddle else None,
            "value": round(float(saddle_val), 6) if isinstance(saddle_val, float)
                     else [round(float(v), 6) for v in saddle_val],
        },
        "mixed_strategy": {
            "attacker": {
                "strategy": {col_labels[j]: round(float(p_att[j]), 6)
                             for j in range(len(p_att)) if p_att[j] > 1e-6}
                if p_att is not None else None,
                "game_value": round(float(v_att), 6) if v_att is not None else None,
            },
            "defender": {
                "strategy": {row_labels[i]: round(float(q_def[i]), 6)
                             for i in range(len(q_def)) if q_def[i] > 1e-6}
                if q_def is not None else None,
                "game_value": round(float(v_def), 6) if v_def is not None else None,
            },
        },
        "robustness": robust,
        "costs": {
            "attacker_normalized": {col_labels[j]: round(float(att_costs[j]), 4)
                                    for j in range(len(col_labels))},
            "attacker_raw_times_s": {k: round(v, 4) for k, v in att_raw_times.items()},
            "defender_lambda": args.lambda_def,
        },
    }

    with open(os.path.join(args.output_dir, "nash_equilibrium.json"), "w") as fh:
        json.dump(ne_results, fh, indent=2)

    # Pareto frontier
    pareto_df = pd.DataFrame(pareto)
    pareto_df.to_csv(os.path.join(args.output_dir, "pareto_frontier.csv"),
                     index=False)

    # Copy payoff matrix
    payoff_df = pd.DataFrame(M, index=row_labels, columns=col_labels)
    payoff_df.to_csv(os.path.join(args.output_dir, "payoff_matrix.csv"))

    print(f"\nAll results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
