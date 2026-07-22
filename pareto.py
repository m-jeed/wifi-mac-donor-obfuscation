#!/usr/bin/env python
# coding: utf-8

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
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

import sys
import json
import csv
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linprog

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ─────────────────────────── Configuration ───────────────────────────

# Net utility parameters
LAMBDA_DEFENDER = 1.0  # Weight on defender cost in utility function


# ───────────────────── Publication Figure Style ─────────────────────

FONT_CANDIDATES = [
    "Times New Roman",
    "Nimbus Roman",
    "TeX Gyre Termes",
    "Liberation Serif",
    "DejaVu Serif",
]

available_fonts = {font.name for font in font_manager.fontManager.ttflist}
PUBLICATION_FONT = next(
    (name for name in FONT_CANDIDATES if name in available_fonts),
    "DejaVu Serif",
)

print(f"Using publication font: {PUBLICATION_FONT}")

# Sized for a two-column journal figure. The manuscript caption should carry
# the descriptive title; the figure itself remains visually economical.
plt.rcParams.update({
    "font.family": PUBLICATION_FONT,
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.25,
    "lines.markersize": 5.0,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "mathtext.fontset": "dejavuserif",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "savefig.facecolor": "white",
})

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
    Check for a pure-strategy Nash equilibrium.

    Rows are defender strategies; the defender minimizes the payoff.
    Columns are attacker strategies; the attacker maximizes the payoff.

    A saddle point exists when:

        min_i max_j M[i, j] = max_j min_i M[i, j]

    Returns (saddle_points, value) when one exists. Otherwise returns
    (None, (attacker_maximin, defender_minimax)).
    """
    n_rows, n_cols = M.shape

    # Defender chooses the row minimizing the attacker's best response.
    row_maxs = M.max(axis=1)
    defender_minimax_value = row_maxs.min()
    defender_row = row_maxs.argmin()

    # Attacker chooses the column maximizing its worst-case payoff.
    col_mins = M.min(axis=0)
    attacker_maximin_value = col_mins.max()
    attacker_col = col_mins.argmax()

    print(
        f"  Attacker maximin: {attacker_maximin_value:.6f} "
        f"at column {attacker_col}"
    )
    print(
        f"  Defender minimax: {defender_minimax_value:.6f} "
        f"at row {defender_row}"
    )

    if np.isclose(
        attacker_maximin_value,
        defender_minimax_value,
        atol=1e-6,
    ):
        game_value = defender_minimax_value
        saddle_points = []

        for i in range(n_rows):
            for j in range(n_cols):
                if (
                    np.isclose(M[i, j], game_value, atol=1e-6)
                    and np.isclose(M[i, j], M[i, :].max(), atol=1e-6)
                    and np.isclose(M[i, j], M[:, j].min(), atol=1e-6)
                ):
                    saddle_points.append((i, j))

        print(f"  → Saddle point found! Value = {game_value:.6f}")
        return saddle_points, game_value

    gap = defender_minimax_value - attacker_maximin_value
    print(f"  → No saddle point (gap = {gap:.6f})")

    return None, (
        attacker_maximin_value,
        defender_minimax_value,
    )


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

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="interior-point",
        options={
            "presolve": True,
            "tol": 1e-9,
            "maxiter": 5000,
            "cholesky": False,
            "sym_pos": False,
            "lstsq": True,
        },
    )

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

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="interior-point",
        options={
            "presolve": True,
            "tol": 1e-9,
            "maxiter": 5000,
            "cholesky": False,
            "sym_pos": False,
            "lstsq": True,
        },
    )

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
    # Defender minimax row: select the strategy minimizing the
    # attacker's best-response balanced accuracy.
    row_maxs = M.max(axis=1)
    minimax_row = row_maxs.argmin()

    # Attacker's best response against the selected defender strategy.
    minimax_col = M[minimax_row, :].argmax()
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




def plot_pareto_frontier(M, defender_costs, row_labels, pareto, output_dir):
    """
    Generate a journal-ready Pareto figure.

    Design choices:
      * colorblind-safe colors plus distinct marker shapes;
      * no in-figure title (the manuscript caption supplies it);
      * a full-range panel and, only when useful, a separate low-cost panel;
      * Pareto points highlighted with black outer rings;
      * percentage-formatted privacy axis;
      * vector PDF/SVG plus 600-dpi PNG/TIFF exports.

    The plotted privacy metric is the defender's worst-case privacy:

        privacy(d) = 1 - max_a balanced_accuracy(d, a)

    Lower x-values and higher y-values are therefore preferred, provided that
    ``defender_costs`` is genuinely a cost to be minimized.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    M = np.asarray(M, dtype=float)
    costs = np.asarray(defender_costs, dtype=float)

    if M.ndim != 2:
        raise ValueError("M must be a two-dimensional payoff matrix.")
    if M.shape[0] != len(row_labels):
        raise ValueError("The number of row labels must equal M.shape[0].")
    if costs.shape[0] != M.shape[0]:
        raise ValueError("defender_costs must contain one value per defender strategy.")

    worst_case_accuracy = np.nanmax(M, axis=1)
    privacy = 1.0 - worst_case_accuracy

    def method_from_label(label):
        label_lower = str(label).strip().lower()
        if label_lower.startswith("fixed"):
            return "Fixed"
        if label_lower.startswith("exponential"):
            return "Exponential"
        if label_lower.startswith("uniform"):
            return "Uniform"
        if label_lower.startswith("donor"):
            return "Donor"
        if label_lower.startswith("baseline"):
            return "Baseline"
        return "Other"

    methods = np.asarray([method_from_label(label) for label in row_labels])

    # Okabe-Ito-derived palette: distinguishable under common color-vision
    # deficiencies, with marker redundancy for grayscale reproduction.
    style_map = {
        "Fixed": {
            "marker": "o",
            "color": "#D55E00",
            "label": "Fixed-rate",
        },
        "Exponential": {
            "marker": "s",
            "color": "#0072B2",
            "label": "Exponential",
        },
        "Uniform": {
            "marker": "^",
            "color": "#009E73",
            "label": "Uniform",
        },
        "Donor": {
            "marker": "D",
            "color": "#CC79A7",
            "label": "Donor mimicry",
        },
        "Baseline": {
            "marker": "X",
            "color": "#222222",
            "label": "Baseline",
        },
        "Other": {
            "marker": "P",
            "color": "#8A8A8A",
            "label": "Other",
        },
    }
    method_order = [
        "Fixed",
        "Exponential",
        "Uniform",
        "Donor",
        "Baseline",
        "Other",
    ]

    finite_mask = np.isfinite(costs) & np.isfinite(privacy)
    if not np.any(finite_mask):
        raise ValueError("No finite cost/privacy pairs are available for plotting.")

    # A zero cost for an obfuscation strategy often indicates a failed label
    # match in load_defender_costs(), not a genuinely cost-free defense.
    unexpected_zero = finite_mask & (costs == 0) & (methods != "Baseline")
    if np.any(unexpected_zero):
        bad_labels = [
            str(row_labels[i]) for i in np.flatnonzero(unexpected_zero)[:8]
        ]
        suffix = " ..." if np.sum(unexpected_zero) > 8 else ""
        print(
            "  WARNING: zero defender cost found for "
            f"{np.sum(unexpected_zero)} non-baseline strategies. "
            "Verify the cost-label mapping before publication. Examples: "
            + ", ".join(bad_labels)
            + suffix
        )

    # Deduplicate Pareto coordinates so the line does not double back or draw
    # vertical artifacts when several configurations share the same point.
    frontier_pairs = []
    seen_pairs = set()
    for point in pareto or []:
        try:
            c = float(point["cost"])
            p = float(point["privacy"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (np.isfinite(c) and np.isfinite(p)):
            continue
        key = (round(c, 12), round(p, 12))
        if key not in seen_pairs:
            seen_pairs.add(key)
            frontier_pairs.append((c, p))

    frontier_pairs.sort(key=lambda item: (item[0], item[1]))
    if frontier_pairs:
        frontier_costs = np.asarray([item[0] for item in frontier_pairs])
        frontier_privacy = np.asarray([item[1] for item in frontier_pairs])
    else:
        frontier_costs = np.asarray([], dtype=float)
        frontier_privacy = np.asarray([], dtype=float)

    finite_costs = costs[finite_mask]
    finite_privacy = privacy[finite_mask]

    # Use a second panel only when the cost distribution is sufficiently
    # right-skewed and enough observations occupy the low-cost region.
    positive_costs = finite_costs[finite_costs > 0]
    use_zoom = False
    zoom_max = None
    if positive_costs.size >= 8:
        candidate = float(np.quantile(positive_costs, 0.60))
        low_count = int(np.sum(finite_costs <= candidate))
        full_span = float(np.max(finite_costs) - np.min(finite_costs))
        low_span = max(candidate - float(np.min(finite_costs)), np.finfo(float).eps)
        use_zoom = (
            candidate < 0.78 * float(np.max(finite_costs))
            and full_span / low_span >= 2.75
            and low_count >= max(12, int(0.25 * finite_costs.size))
        )
        if use_zoom:
            zoom_max = candidate

    if use_zoom:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(7.20, 3.55),
            sharey=True,
            gridspec_kw={"width_ratios": [1.35, 1.0]},
        )
        axes = np.atleast_1d(axes)
    else:
        fig, ax = plt.subplots(figsize=(4.85, 3.45))
        axes = np.asarray([ax])

    y_range = float(np.max(finite_privacy) - np.min(finite_privacy))
    y_pad = max(0.018, 0.08 * y_range)
    y_min = max(0.0, float(np.min(finite_privacy)) - y_pad)
    y_max = min(1.0, float(np.max(finite_privacy)) + y_pad)
    if np.isclose(y_min, y_max):
        y_min = max(0.0, y_min - 0.05)
        y_max = min(1.0, y_max + 0.05)

    def draw_panel(ax, x_limit=None, panel_label=None):
        # Frontier line is placed behind the observations.
        if frontier_costs.size:
            ax.plot(
                frontier_costs,
                frontier_privacy,
                color="#111111",
                linewidth=1.35,
                zorder=2,
                clip_on=True,
            )

        for method in method_order:
            mask = finite_mask & (methods == method)
            if x_limit is not None:
                mask &= costs <= x_limit
            if not np.any(mask):
                continue

            style = style_map[method]
            marker_size = 34 if method == "Baseline" else 26
            point_alpha = 0.90 if method == "Baseline" else 0.72

            ax.scatter(
                costs[mask],
                privacy[mask],
                s=marker_size,
                marker=style["marker"],
                facecolor=style["color"],
                edgecolor="white",
                linewidth=0.35,
                alpha=point_alpha,
                zorder=3,
            )

        # Outer rings identify Pareto-optimal coordinates without obscuring
        # the method-specific marker or color beneath them.
        if frontier_costs.size:
            ring_mask = np.ones(frontier_costs.shape, dtype=bool)
            if x_limit is not None:
                ring_mask &= frontier_costs <= x_limit
            ax.scatter(
                frontier_costs[ring_mask],
                frontier_privacy[ring_mask],
                s=58,
                marker="o",
                facecolors="none",
                edgecolors="#111111",
                linewidths=0.85,
                zorder=4,
            )

        ax.set_ylim(y_min, y_max)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))

        ax.grid(
            axis="y",
            which="major",
            color="#D9D9D9",
            linewidth=0.55,
            linestyle="-",
            zorder=0,
        )
        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.75)
        ax.spines["bottom"].set_linewidth(0.75)
        ax.tick_params(direction="out", pad=2.5)

        if x_limit is not None:
            x_left = max(0.0, float(np.min(finite_costs)))
            x_pad = max(0.02 * x_limit, 0.015)
            ax.set_xlim(x_left - x_pad, x_limit + x_pad)
        else:
            ax.margins(x=0.035)

        if panel_label:
            ax.text(
                0.015,
                0.985,
                panel_label,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9.0,
                fontweight="bold",
            )

    draw_panel(axes[0], panel_label="(a)" if use_zoom else None)
    axes[0].set_ylabel(
        "Worst-case privacy (1 − maximum BA)",
        labelpad=6,
    )

    if use_zoom:
        draw_panel(axes[1], x_limit=zoom_max, panel_label="(b)")
        axes[1].tick_params(labelleft=False)
        fig.supxlabel("Mean injection gap (s)", y=0.055, fontsize=9.0)
    else:
        axes[0].set_xlabel("Mean injection gap (s)", labelpad=5)

    legend_handles = []
    for method in method_order:
        if not np.any(methods[finite_mask] == method):
            continue
        style = style_map[method]
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=style["marker"],
                linestyle="none",
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.35,
                markersize=5.7,
                label=style["label"],
            )
        )

    if frontier_costs.size:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="-",
                color="#111111",
                markerfacecolor="none",
                markeredgecolor="#111111",
                markeredgewidth=0.85,
                linewidth=1.25,
                markersize=6.2,
                label="Pareto-optimal",
            )
        )

    ncol = min(3, max(1, len(legend_handles)))
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=ncol,
        frameon=False,
        columnspacing=1.15,
        handletextpad=0.45,
        borderaxespad=0.0,
    )

    if use_zoom:
        fig.subplots_adjust(
            left=0.105,
            right=0.985,
            bottom=0.19,
            top=0.80,
            wspace=0.12,
        )
    else:
        fig.subplots_adjust(
            left=0.16,
            right=0.985,
            bottom=0.17,
            top=0.79,
        )

    base = os.path.join(output_dir, "F5_pareto_frontier_publication")
    png_path = base + ".png"
    pdf_path = base + ".pdf"
    svg_path = base + ".svg"
    tiff_path = base + ".tiff"

    save_kwargs = {
        "bbox_inches": "tight",
        "pad_inches": 0.02,
        "facecolor": "white",
    }
    fig.savefig(png_path, dpi=600, **save_kwargs)
    fig.savefig(pdf_path, **save_kwargs)
    fig.savefig(svg_path, **save_kwargs)

    try:
        fig.savefig(
            tiff_path,
            dpi=600,
            pil_kwargs={"compression": "tiff_lzw"},
            **save_kwargs,
        )
    except (TypeError, ValueError, OSError) as exc:
        # Some Matplotlib/Pillow builds do not expose TIFF compression.
        print(f"  TIFF export skipped: {exc}")
        tiff_path = None

    plt.close(fig)

    print("\nPublication figure saved:")
    print(f"  {png_path}")
    print(f"  {pdf_path}")
    print(f"  {svg_path}")
    if tiff_path is not None:
        print(f"  {tiff_path}")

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
    parser.add_argument("--figure-dir", default=None,
                        help="Directory for publication figures; defaults to output-dir")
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
    def_best_idx = U_D.min(axis=1).argmax()  # row maximizing worst-case U_D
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

    figure_dir = args.figure_dir if args.figure_dir else args.output_dir
    plot_pareto_frontier(
        M=M,
        defender_costs=def_costs,
        row_labels=row_labels,
        pareto=pareto,
        output_dir=figure_dir,
    )

    # Copy payoff matrix
    payoff_df = pd.DataFrame(M, index=row_labels, columns=col_labels)
    payoff_df.to_csv(os.path.join(args.output_dir, "payoff_matrix.csv"))

    print(f"\nAll results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
