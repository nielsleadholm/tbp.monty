# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Side-by-side analysis of Main, Offspring Control, and AAP benchmark runs.

Compares all available systems side-by-side across benchmarks where every system
has valid (non-NaN) results, anchoring each metric/suite at ``0`` for the
top-performing mean so it is immediately clear which system leads and how far
others fall below (for higher-is-better metrics) or rise above (for
lower-is-better metrics).

Default systems loaded from ``--results-dir`` (ignoring ``backup/``):
  1. ``Main``: ``main_v18.csv``
  2. ``Control``: ``offspring_hyps_v18_simplified_implementation.csv``
  3. ``AAP``: ``null_obs_v18_simplified_implementation.csv``

Metrics that are only present (with non-NaN values) in newer CSVs (such as
``overall/avg_rotation_error_mlh`` and ``overall/percent_symmetry_detected``)
are automatically compared across the systems that report them, with ``N/A``
shown for runs without those metrics.

Generates four figures plus CSV summary tables in ``--output-dir``:
  - ``01_overall_vs_best.png``: Overall mean across all matched benchmarks,
    anchored at ``0`` for the top-performing system per metric.
  - ``02_suite_breakdown_vs_best.png``: Mean performance per benchmark suite,
    anchored at ``0`` for the top-performing system within each suite.
  - ``03_per_benchmark_distributions.png``: Distribution of per-benchmark gaps
    relative to each benchmark's best system across all systems.
  - ``04_ycb_per_benchmark_table.png``: Side-by-side visual matrix of raw
    Accuracy, Matching Steps, Rotation Error, and Timeout MLH Rate on all YCB
    benchmarks (including runs with a missing/in-flight condition clearly
    marked N/A).

Usage:
    .venv/bin/python tools/AAP_scripts/analyze_benchmark_results.py \
        --results-dir ../results/AAP_analysis/aws_results \
        --output-dir ../results/AAP_analysis/script_outputs/v18_analysis
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

# ---------------------------------------------------------------------------
# Styling & constants
# ---------------------------------------------------------------------------

# Official TBP Scientific Notation Palette
TBP_BLUE = "#00a0df"
TBP_PINK = "#f737bd"
TBP_PURPLE = "#5d11bf"
TBP_GREEN = "#008e42"
TBP_GOLD = "#ffbe31"
TBP_RED = "#ff0000"

DEFAULT_SYSTEMS: list[tuple[str, str]] = [
    ("Main", "main_v18.csv"),
    ("Offspring Only", "offspring_hyps_v18_simplified_implementation.csv"),
    ("AAP", "null_obs_v18_simplified_implementation.csv"),
]

SYSTEM_COLORS = {
    "Main": "#64748B",  # neutral slate gray
    "Offspring Only": TBP_PINK,  # TBP pink (Control / no AAP)
    "AAP": TBP_BLUE,  # TBP blue (With Absent Attended Percepts)
}

CATEGORY_ORDER = ["YCB-10sim", "YCB-77", "YCB-10dist", "Unsupervised", "COWS"]

CATEGORY_COLORS = {
    "YCB-10sim": TBP_PINK,
    "YCB-77": TBP_PURPLE,
    "YCB-10dist": TBP_BLUE,
    "Unsupervised": TBP_GREEN,
    "COWS": TBP_GOLD,
}

METRIC_SPECS: list[dict[str, object]] = [
    {
        "col": "overall/percent_correct",
        "title": "Accuracy",
        "unit": "%",
        "raw_unit": "%",
        "direction": "higher",
        "fmt": "{:.2f}",
        "scale": 1.0,
    },
    {
        "col": "overall/avg_num_monty_matching_steps",
        "title": "Matching Steps",
        "unit": "steps",
        "raw_unit": "",
        "direction": "lower",
        "fmt": "{:.2f}",
        "scale": 1.0,
    },
    {
        "col": "overall/avg_rotation_error",
        "title": "Rotation Error (Reported)",
        "unit": "°",
        "raw_unit": "°",
        "direction": "lower",
        "fmt": "{:.2f}",
        "scale": 1.0,
    },
    {
        "col": "overall/avg_rotation_error_mlh",
        "title": "MLH Rotation Error",
        "unit": "°",
        "raw_unit": "°",
        "direction": "lower",
        "fmt": "{:.2f}",
        "scale": 1.0,
    },
    {
        "col": "overall/percent_symmetry_detected",
        "title": "Symmetry Detected",
        "unit": "pp",
        "raw_unit": "%",
        "direction": "lower",
        "fmt": "{:.2f}",
        "scale": 1.0,
    },
    {
        "col": "overall/percent_used_mlh_after_timeout",
        "title": "Used MLH %",
        "unit": "pp",
        "raw_unit": "%",
        "direction": "lower",
        "fmt": "{:.2f}",
        "scale": 1.0,
    },
    {
        "col": "overall/avg_goal_success",
        "title": "Goal Success Rate",
        "unit": "pp",
        "raw_unit": "%",
        "direction": "higher",
        "fmt": "{:.1f}",
        "scale": 100.0,
    },
    {
        "col": "overall/avg_episode_run_time",
        "title": "Episode Runtime",
        "unit": "s",
        "raw_unit": "s",
        "direction": "lower",
        "fmt": "{:.1f}",
        "scale": 1.0,
    },
]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.5,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.color": "#000000",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


# ---------------------------------------------------------------------------
# Data loading & normalization
# ---------------------------------------------------------------------------


def canonical_benchmark_name(raw_name: str) -> str:
    """Normalize W&B run names across conditions.

    Returns:
        Canonical benchmark name with hash and
        ``_no_absent_attended_percept`` / ``_no_null_obs`` suffixes stripped.
    """
    name = re.sub(r"_[a-z0-9]{8}$", "", raw_name.strip())
    return re.sub(r"_(?:no_absent_attended_percept|no_null_obs)$", "", name)


def categorize_benchmark(name: str) -> str:
    """Assign each benchmark to a high-level suite.

    Returns:
        Suite name string.
    """
    if "cows" in name:
        return "COWS"
    if "unsupervised" in name:
        return "Unsupervised"
    if "77obj" in name:
        return "YCB-77"
    if "10simobj" in name:
        return "YCB-10sim"
    return "YCB-10dist"


def short_benchmark_label(name: str) -> str:
    """Create a concise, readable label for per-benchmark displays.

    Returns:
        Abbreviated benchmark label.
    """
    s = name
    replacements = [
        ("base_config_", "base_"),
        ("base_infer_cows_", "cows_base_"),
        ("randrot_noise_infer_cows_", "cows_rr_noise_"),
        ("randrot_noise_", "rr_noise_"),
        ("randomrot_rawnoise_", "rr_rawnoise_"),
        ("randrot_", "rr_"),
        ("unsupervised_inference_distinctobj_", "unsup_10dist_"),
        ("10distinctobj", "10dist"),
        ("compositional_random_locs", "comp_randloc"),
        ("monolithic_random_locs", "mono_randloc"),
        ("compositional", "comp"),
        ("monolithic", "mono"),
        ("_surf_agent", "_surf"),
        ("_dist_agent", "_dist"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def load_systems(
    results_dir: Path, systems: list[tuple[str, str]]
) -> tuple[dict[str, pd.DataFrame], list[str], dict[str, list[str]]]:
    """Load CSVs for all systems, returning cleaned frames and common benchmarks.

    Returns:
        Tuple of ``(cleaned_dfs, common_benchmarks, failed_runs)``.

    Raises:
        FileNotFoundError: If any configured CSV is missing from ``results_dir``.
    """
    cleaned: dict[str, pd.DataFrame] = {}
    failed_runs: dict[str, list[str]] = {}

    for label, filename in systems:
        path = results_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected CSV not found: {path}")
        df = pd.read_csv(path).copy()
        df["benchmark"] = df["Name"].map(canonical_benchmark_name)
        invalid = df["overall/percent_correct"].isna()
        failed_runs[label] = df.loc[invalid, "benchmark"].tolist()
        df = (
            df.loc[~invalid]
            .drop_duplicates(subset=["benchmark"])
            .set_index("benchmark")
        )
        cleaned[label] = df

    common = sorted(set.intersection(*(set(d.index) for d in cleaned.values())))
    cat_rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    common.sort(key=lambda b: (cat_rank[categorize_benchmark(b)], b))
    return cleaned, common, failed_runs


def _delta_from_best(
    values: np.ndarray, direction: str
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute signed delta from the best value (0 = best).

    - ``higher``: ``val - max(vals) <= 0`` (others fall below 0).
    - ``lower``:  ``val - min(vals) >= 0`` (others rise above 0).

    Returns:
        Tuple of ``(deltas, best_value, is_best_mask)``.
    """
    best = (
        float(np.nanmax(values)) if direction == "higher" else float(np.nanmin(values))
    )
    deltas = values - best
    is_best = np.isclose(deltas, 0.0, atol=1e-9)
    return deltas, best, is_best


def _systems_with_metric(
    cleaned: dict[str, pd.DataFrame], sys_names: list[str], col: str
) -> list[str]:
    """Return the subset of systems with at least one non-NaN value for ``col``."""
    return [
        s
        for s in sys_names
        if col in cleaned[s].columns and bool(cleaned[s][col].notna().any())
    ]


def _valid_benchmarks_for_metric(
    cleaned: dict[str, pd.DataFrame],
    benchmarks: list[str],
    active_sys: list[str],
    col: str,
) -> list[str]:
    """Return benchmarks where every system in ``active_sys`` has a non-NaN ``col``."""
    if not active_sys:
        return []
    return [
        b
        for b in benchmarks
        if all(
            b in cleaned[s].index and pd.notna(cleaned[s].loc[b, col])
            for s in active_sys
        )
    ]


# ---------------------------------------------------------------------------
# Plot 1: Overall Side-by-Side Comparison (0 = Top-Performing Mean)
# ---------------------------------------------------------------------------


def plot_overall_vs_best(
    cleaned: dict[str, pd.DataFrame],
    common: list[str],
    output_dir: Path,
) -> Path:
    """Plot overall mean across all matched benchmarks anchored at 0 = best.

    Returns:
        Path to saved figure.
    """
    sys_names = list(cleaned.keys())
    fig, axes = plt.subplots(2, 4, figsize=(20.0, 9.5), dpi=200)

    for ax, spec in zip(axes.flat, METRIC_SPECS, strict=True):
        col = str(spec["col"])
        scale = float(spec["scale"])
        direction = str(spec["direction"])
        unit = str(spec["unit"])

        active_sys = _systems_with_metric(cleaned, sys_names, col)
        valid_b = _valid_benchmarks_for_metric(cleaned, common, active_sys, col)

        means = np.full(len(sys_names), np.nan)
        for idx, s in enumerate(sys_names):
            if s in active_sys and valid_b:
                means[idx] = float(cleaned[s].loc[valid_b, col].mean()) * scale

        deltas, _, is_best = _delta_from_best(means, direction)

        x = np.arange(len(sys_names))
        colors = [SYSTEM_COLORS.get(s, "#555555") for s in sys_names]
        bar_vals = np.where(np.isnan(deltas), 0.0, deltas)
        ax.bar(
            x,
            bar_vals,
            width=0.56,
            color=colors,
            alpha=0.80,
            edgecolor="none",
            zorder=3,
        )
        ax.axhline(0.0, color="#000000", linewidth=1.2, zorder=4)

        finite_deltas = deltas[~np.isnan(deltas)]
        max_abs = float(np.max(np.abs(finite_deltas))) if len(finite_deltas) else 1.0
        if max_abs < 1e-9:
            max_abs = 1.0
        if direction == "higher":
            ax.set_ylim(-max_abs * 1.25, max_abs * 0.25)
            arrow_txt = "higher is better"
        else:
            ax.set_ylim(-max_abs * 0.25, max_abs * 1.25)
            arrow_txt = "lower is better"

        for idx, (val, best_flag) in enumerate(zip(means, is_best, strict=True)):
            if np.isnan(val):
                y_off = -8 if direction == "higher" else 8
                va = "top" if direction == "higher" else "bottom"
                ax.annotate(
                    "N/A",
                    xy=(idx, 0.0),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=9.0,
                    color="#64748B",
                )
            elif best_flag:
                ax.scatter(
                    [idx],
                    [0.0],
                    marker="*",
                    s=200,
                    color=colors[idx],
                    edgecolors="#000000",
                    linewidths=0.9,
                    zorder=6,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(sys_names, fontsize=10.5)
        ax.tick_params(axis="y", labelsize=10)
        ax.set_ylabel(f"Diff from Best Mean ({unit})", fontsize=10.5)
        ax.set_title(
            f"{spec['title']} (n={len(valid_b)})\n({arrow_txt})",
            fontsize=11.0,
            pad=8,
        )

    star_handle = mlines.Line2D(
        [],
        [],
        color="none",
        marker="*",
        markerfacecolor="#FFFFFF",
        markeredgecolor="#000000",
        markersize=10.0,
        label="Best System Mean (0)",
    )
    fig.legend(
        handles=[star_handle],
        loc="lower center",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        f"Overall System Comparison Across {len(common)} Matched Benchmarks "
        "(0 = Best Mean)",
        fontsize=13.5,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.94])
    out = output_dir / "01_overall_vs_best.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Plot 2: Benchmark Suite Breakdown (0 = Best System Within Each Suite)
# ---------------------------------------------------------------------------


def plot_suite_breakdown_vs_best(
    cleaned: dict[str, pd.DataFrame],
    common: list[str],
    output_dir: Path,
) -> Path:
    """Plot side-by-side mean gap from best system within each benchmark suite.

    Returns:
        Path to saved figure.
    """
    sys_names = list(cleaned.keys())
    selected_specs = [
        METRIC_SPECS[0],  # Accuracy
        METRIC_SPECS[1],  # Matching Steps
        METRIC_SPECS[2],  # Rotation Error (Reported)
        METRIC_SPECS[3],  # MLH Rotation Error
        METRIC_SPECS[4],  # Symmetry Detected
        METRIC_SPECS[6],  # Goal Success Rate
    ]
    active_cats = [
        c for c in CATEGORY_ORDER if any(categorize_benchmark(b) == c for b in common)
    ]
    groups = ["All"] + active_cats
    bar_w = 0.78 / len(sys_names)

    fig, axes = plt.subplots(2, 3, figsize=(20.0, 10.2), dpi=200)

    for ax, spec in zip(axes.flat, selected_specs, strict=True):
        col = str(spec["col"])
        scale = float(spec["scale"])
        direction = str(spec["direction"])
        unit = str(spec["unit"])

        active_sys = _systems_with_metric(cleaned, sys_names, col)
        x = np.arange(len(groups))
        all_deltas: list[float] = []
        group_counts: list[int] = []

        # Precompute per-group deltas
        group_deltas = np.full((len(groups), len(sys_names)), np.nan)
        group_is_best = np.zeros((len(groups), len(sys_names)), dtype=bool)

        for g_idx, g in enumerate(groups):
            b_list = (
                common
                if g == "All"
                else [b for b in common if categorize_benchmark(b) == g]
            )
            valid_b = _valid_benchmarks_for_metric(cleaned, b_list, active_sys, col)
            group_counts.append(len(valid_b))
            if not valid_b:
                continue
            means = np.full(len(sys_names), np.nan)
            for s_idx, s in enumerate(sys_names):
                if s in active_sys:
                    means[s_idx] = float(cleaned[s].loc[valid_b, col].mean()) * scale
            deltas, _, is_best = _delta_from_best(means, direction)
            group_deltas[g_idx] = deltas
            group_is_best[g_idx] = is_best
            all_deltas.extend(deltas[~np.isnan(deltas)].tolist())

        # Draw grouped bars
        for s_idx, s_name in enumerate(sys_names):
            offsets = x + (s_idx - (len(sys_names) - 1) / 2.0) * bar_w
            vals = group_deltas[:, s_idx]
            ax.bar(
                offsets,
                vals,
                width=bar_w * 0.9,
                color=SYSTEM_COLORS.get(s_name, "#555555"),
                alpha=0.80,
                edgecolor="none",
                label=s_name,
                zorder=3,
            )
            for bx, dv, best_flag in zip(
                offsets, vals, group_is_best[:, s_idx], strict=True
            ):
                if np.isnan(dv):
                    continue
                if best_flag:
                    ax.scatter(
                        [bx],
                        [0.0],
                        marker="*",
                        s=115,
                        color=SYSTEM_COLORS.get(s_name, "#555555"),
                        edgecolors="#000000",
                        linewidths=0.7,
                        zorder=6,
                    )

        ax.axhline(0.0, color="#000000", linewidth=1.2, zorder=4)
        ax.axvline(0.5, color="#CBD5E1", linestyle="--", linewidth=1.0, alpha=0.9)

        max_abs = max((abs(v) for v in all_deltas), default=1.0)
        if max_abs < 1e-9:
            max_abs = 1.0
        if direction == "higher":
            ax.set_ylim(-max_abs * 1.22, max_abs * 0.22)
            arrow_txt = "higher is better"
        else:
            ax.set_ylim(-max_abs * 0.22, max_abs * 1.22)
            arrow_txt = "lower is better"

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{g}\n(n={n_g})" for g, n_g in zip(groups, group_counts, strict=True)],
            fontsize=9.5,
        )
        ax.tick_params(axis="y", labelsize=10)
        ax.set_ylabel(f"Mean Diff from Suite Best ({unit})", fontsize=10.5)
        ax.set_title(
            f"{spec['title']} by Suite ({arrow_txt})",
            fontsize=11.5,
            pad=8,
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    star_handle = mlines.Line2D(
        [],
        [],
        color="none",
        marker="*",
        markerfacecolor="#FFFFFF",
        markeredgecolor="#000000",
        markersize=9.5,
        label="Suite Best (0)",
    )
    fig.legend(
        handles=handles + [star_handle],
        labels=labels + ["Suite Best (0)"],
        loc="lower center",
        ncol=len(sys_names) + 1,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=9.8,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Mean Performance Gap Relative to Suite Best Across Benchmark Suites",
        fontsize=13.5,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.94])
    out = output_dir / "02_suite_breakdown_vs_best.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Plot 3: Distribution of Per-Benchmark Gaps Relative to Each Benchmark's Best
# ---------------------------------------------------------------------------


def plot_per_benchmark_distributions(
    cleaned: dict[str, pd.DataFrame],
    common: list[str],
    output_dir: Path,
) -> Path:
    """Plot per-benchmark gap distributions relative to each benchmark's best.

    Returns:
        Path to saved figure.
    """
    sys_names = list(cleaned.keys())
    selected_specs = [
        METRIC_SPECS[0],  # Accuracy
        METRIC_SPECS[1],  # Matching Steps
        METRIC_SPECS[2],  # Rotation Error (Reported)
        METRIC_SPECS[5],  # Timeout MLH Rate
    ]
    fig, axes = plt.subplots(1, len(selected_specs), figsize=(17.0, 5.0), dpi=200)
    rng = np.random.default_rng(42)

    for ax, spec in zip(axes.flat, selected_specs, strict=True):
        col = str(spec["col"])
        scale = float(spec["scale"])
        direction = str(spec["direction"])
        unit = str(spec["unit"])

        active_sys = _systems_with_metric(cleaned, sys_names, col)
        valid_b = _valid_benchmarks_for_metric(cleaned, common, active_sys, col)
        mat = pd.DataFrame(
            {s: cleaned[s].loc[valid_b, col].astype(float) * scale for s in active_sys},
            index=valid_b,
        )
        best_per_b = mat.max(axis=1) if direction == "higher" else mat.min(axis=1)
        gaps = mat.sub(best_per_b, axis=0)

        all_vals = gaps.to_numpy().ravel()
        max_abs = float(np.nanmax(np.abs(all_vals))) if len(all_vals) else 1.0
        if max_abs < 1e-9:
            max_abs = 1.0

        for idx, s_name in enumerate(sys_names):
            if s_name not in active_sys or not valid_b:
                ax.annotate(
                    "N/A",
                    xy=(idx, 0.0),
                    xytext=(0, -8 if direction == "higher" else 8),
                    textcoords="offset points",
                    ha="center",
                    va="top" if direction == "higher" else "bottom",
                    fontsize=9.0,
                    color="#64748B",
                )
                continue
            vals = gaps[s_name].to_numpy()
            sys_color = SYSTEM_COLORS.get(s_name, "#555555")
            bp = ax.boxplot(
                [vals],
                positions=[idx],
                widths=0.46,
                patch_artist=True,
                showfliers=False,
                zorder=2,
                medianprops={
                    "color": "#000000",
                    "linewidth": 0.5,
                    "linestyle": "-",
                    "alpha": 0.5,
                },
                whiskerprops={"color": "#64748B", "linewidth": 0.9},
                capprops={"color": "#64748B", "linewidth": 0.9},
            )
            bp["boxes"][0].set_facecolor(sys_color)
            bp["boxes"][0].set_alpha(0.22)
            bp["boxes"][0].set_edgecolor(sys_color)
            bp["boxes"][0].set_linewidth(1.1)

            jitter = rng.uniform(-0.15, 0.15, size=len(vals))
            ax.scatter(
                idx + jitter,
                vals,
                color=sys_color,
                s=28,
                alpha=0.55,
                edgecolors="white",
                linewidths=0.4,
                zorder=4,
            )

            mean_v = float(np.mean(vals))
            ax.scatter(
                [idx],
                [mean_v],
                marker="D",
                s=48,
                color="white",
                edgecolors="#000000",
                linewidths=1.5,
                zorder=6,
            )

        ax.axhline(0.0, color="#000000", linewidth=1.2, zorder=1)
        if direction == "higher":
            ax.set_ylim(-max_abs * 1.15, max_abs * 0.18)
        else:
            ax.set_ylim(-max_abs * 0.18, max_abs * 1.15)

        ax.set_xlim(-0.55, len(sys_names) - 0.45)
        ax.set_xticks(range(len(sys_names)))
        ax.set_xticklabels(sys_names, fontsize=11.0)
        ax.tick_params(axis="y", labelsize=10.0)
        ax.set_ylabel(f"Gap vs. Benchmark Best ({unit})", fontsize=11.0)
        ax.set_title(
            f"{spec['title']}",
            fontsize=11.5,
            pad=8,
        )

    stat_handles = [
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="D",
            markerfacecolor="white",
            markeredgecolor="#000000",
            markeredgewidth=1.5,
            markersize=6.5,
            label="Mean Gap",
        ),
    ]
    fig.legend(
        handles=stat_handles,
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Per-Benchmark Distribution of Gaps Relative to Each Benchmark's Best System",
        fontsize=13.5,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.93])
    out = output_dir / "03_per_benchmark_distributions.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Plot 4: Side-by-Side YCB Per-Benchmark Heatmap Matrix (including partial runs)
# ---------------------------------------------------------------------------


def plot_ycb_per_benchmark_matrix(
    cleaned: dict[str, pd.DataFrame],
    output_dir: Path,
) -> Path:
    """Visual heatmap table of Accuracy, Steps, Rotation Error, and Timeout MLH Rate.

    Uses discrete TBP colors per row after rounding to the displayed precision:
    ``TBP_GREEN`` for best (including ties), red for worst, and
    ``TBP_GOLD`` for intermediate values.

    Returns:
        Path to saved figure.
    """
    sys_names = list(cleaned.keys())
    all_b = sorted(set.union(*(set(d.index) for d in cleaned.values())))
    ycb_b = [
        b
        for b in all_b
        if any(tok in b for tok in ("10simobj", "77obj", "10distinctobj"))
        and "5lms" not in b
        and sum(b in cleaned[s].index for s in sys_names) >= len(sys_names) - 1
    ]
    cat_rank = {"YCB-10sim": 0, "YCB-77": 1, "YCB-10dist": 2}
    ycb_b.sort(key=lambda b: (cat_rank[categorize_benchmark(b)], b))

    panels = [
        (
            "overall/percent_correct",
            "Accuracy (%)",
            "higher",
            "{:.1f}",
        ),
        (
            "overall/avg_num_monty_matching_steps",
            "Matching Steps",
            "lower",
            "{:.1f}",
        ),
        (
            "overall/avg_rotation_error",
            "Rotation Error (°)",
            "lower",
            "{:.1f}",
        ),
        (
            "overall/percent_used_mlh_after_timeout",
            "Used MLH %",
            "lower",
            "{:.1f}",
        ),
    ]

    cmap = ListedColormap([TBP_RED, TBP_GOLD, TBP_GREEN])
    cmap.set_bad("#E9ECEF")
    norm_bins = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, axes = plt.subplots(
        1, len(panels), figsize=(18.0, max(7.5, 0.48 * len(ycb_b) + 2.2)), dpi=200
    )

    for ax_idx, (ax, (col, title, direction, fmt)) in enumerate(
        zip(axes, panels, strict=True)
    ):
        raw = np.full((len(ycb_b), len(sys_names)), np.nan)
        rounded = np.full((len(ycb_b), len(sys_names)), np.nan)
        tier = np.full((len(ycb_b), len(sys_names)), np.nan)

        for r_i, b in enumerate(ycb_b):
            for c_i, s in enumerate(sys_names):
                if b in cleaned[s].index and col in cleaned[s].columns:
                    val = float(cleaned[s].loc[b, col])
                    if not np.isnan(val):
                        raw[r_i, c_i] = val
                        rounded[r_i, c_i] = float(fmt.format(val))
            row = rounded[r_i]
            valid = ~np.isnan(row)
            if valid.any():
                rmin, rmax = float(np.nanmin(row)), float(np.nanmax(row))
                best_v = rmax if direction == "higher" else rmin
                worst_v = rmin if direction == "higher" else rmax
                for c_i in range(len(sys_names)):
                    if np.isnan(row[c_i]):
                        continue
                    if np.isclose(row[c_i], best_v, atol=1e-9):
                        tier[r_i, c_i] = 2.0  # best (TBP_GREEN), including all-way ties
                    elif np.isclose(row[c_i], worst_v, atol=1e-9):
                        tier[r_i, c_i] = 0.0  # worst (TBP_PINK)
                    else:
                        tier[r_i, c_i] = 1.0  # middle (TBP_GOLD)

        ax.imshow(tier, cmap=cmap, norm=norm_bins, aspect="auto", alpha=0.45)

        for r_i in range(len(ycb_b)):
            for c_i in range(len(sys_names)):
                val = raw[r_i, c_i]
                if np.isnan(val):
                    ax.text(
                        c_i,
                        r_i,
                        "N/A",
                        ha="center",
                        va="center",
                        fontsize=9.0,
                        color="#64748B",
                    )
                else:
                    is_best = tier[r_i, c_i] == 2.0
                    ax.text(
                        c_i,
                        r_i,
                        fmt.format(val),
                        ha="center",
                        va="center",
                        fontsize=9.2,
                        color="#000000" if is_best else "#222222",
                    )

        # Horizontal category dividers
        for r_i in range(1, len(ycb_b)):
            if categorize_benchmark(ycb_b[r_i]) != categorize_benchmark(ycb_b[r_i - 1]):
                ax.axhline(r_i - 0.5, color="#000000", linewidth=1.3)

        ax.set_xticks(range(len(sys_names)))
        ax.set_xticklabels(sys_names, fontsize=10.0)
        ax.xaxis.tick_top()
        ax.tick_params(top=False, bottom=False, left=False)
        ax.set_title(title, fontsize=11.0, pad=26)

        if ax_idx == 0:
            ax.set_yticks(range(len(ycb_b)))
            ax.set_yticklabels([short_benchmark_label(b) for b in ycb_b], fontsize=9.5)
            for tick, b in zip(ax.get_yticklabels(), ycb_b, strict=True):
                tick.set_color(CATEGORY_COLORS[categorize_benchmark(b)])
        else:
            ax.set_yticks(range(len(ycb_b)))
            ax.set_yticklabels([])

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#cccccc")
            spine.set_linewidth(1.0)

    fig.suptitle(
        "Per-Benchmark Raw Results Across YCB Runs "
        "(Green = Best, Gold = Middle, Red = Worst)",
        fontsize=13.5,
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.94])
    out = output_dir / "04_ycb_per_benchmark_table.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Summary CSV export & console printout
# ---------------------------------------------------------------------------


def build_summary_table(
    cleaned: dict[str, pd.DataFrame], common: list[str]
) -> pd.DataFrame:
    """Build summary table of means and deltas-from-best across all suites.

    Returns:
        DataFrame with group, metric, best system, and per-system means and deltas.
    """
    sys_names = list(cleaned.keys())
    rows = []
    for grp_name in ["All"] + CATEGORY_ORDER:
        b_list = (
            common
            if grp_name == "All"
            else [b for b in common if categorize_benchmark(b) == grp_name]
        )
        for spec in METRIC_SPECS:
            col = str(spec["col"])
            scale = float(spec["scale"])
            direction = str(spec["direction"])
            active_sys = _systems_with_metric(cleaned, sys_names, col)
            valid_b = _valid_benchmarks_for_metric(cleaned, b_list, active_sys, col)
            if not valid_b:
                continue
            means = np.full(len(sys_names), np.nan)
            for idx, s in enumerate(sys_names):
                if s in active_sys:
                    means[idx] = float(cleaned[s].loc[valid_b, col].mean()) * scale
            deltas, best_val, is_best = _delta_from_best(means, direction)
            best_systems = [
                s for s, flag in zip(sys_names, is_best, strict=True) if flag
            ]
            rec: dict[str, object] = {
                "group": grp_name,
                "metric": spec["title"],
                "direction": direction,
                "n": len(valid_b),
                "best_system": ", ".join(best_systems),
                "best_mean": best_val,
            }
            for s, m, d in zip(sys_names, means, deltas, strict=True):
                rec[f"{s}_mean"] = m
                rec[f"{s}_vs_best"] = d
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "results"
        / "AAP_analysis"
        / "aws_results",
        help="Directory containing the benchmark CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "results"
        / "AAP_analysis"
        / "script_outputs"
        / "v18_analysis",
        help="Directory where plots and summary CSVs will be saved.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cleaned, common, failed_runs = load_systems(args.results_dir, DEFAULT_SYSTEMS)
    sys_names = list(cleaned.keys())

    print(
        f"Matched benchmarks present with valid data in ALL {len(sys_names)} systems: "
        f"{len(common)}"
    )
    for cat in CATEGORY_ORDER:
        print(
            f"  - {cat:14s}: {sum(categorize_benchmark(b) == cat for b in common)}"
        )

    print("\nFailed / NaN runs in individual CSVs:")
    for s, bad in failed_runs.items():
        if bad:
            print(f"  - {s:12s}: {', '.join(bad)}")

    outputs = [
        plot_overall_vs_best(cleaned, common, args.output_dir),
        plot_suite_breakdown_vs_best(cleaned, common, args.output_dir),
        plot_per_benchmark_distributions(cleaned, common, args.output_dir),
        plot_ycb_per_benchmark_matrix(cleaned, args.output_dir),
    ]

    summary_df = build_summary_table(cleaned, common)
    summary_csv = args.output_dir / "summary_vs_best.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\nSaved figures:")
    for p in outputs:
        print(f"  - {p}")
    print(f"Saved summary table:\n  - {summary_csv}")

    print(
        f"\n=== Overall Mean & Delta from Best "
        f"(All {len(common)} Matched Benchmarks) ==="
    )
    overall = summary_df[summary_df["group"] == "All"][
        ["metric", "n", "best_system"]
        + [f"{s}_mean" for s in sys_names]
        + [f"{s}_vs_best" for s in sys_names]
    ]
    print(overall.to_string(index=False, float_format=lambda x: f"{x:7.2f}"))


if __name__ == "__main__":
    main()
