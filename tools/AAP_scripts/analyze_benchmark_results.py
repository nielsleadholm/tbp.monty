# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Side-by-side analysis of Main, Offspring Control, and Null Obs benchmark runs.

Compares all available systems side-by-side across benchmarks where every system
has valid (non-NaN) results, anchoring each metric/suite at ``0`` for the
top-performing mean so it is immediately clear which system leads and how far
others fall below (for higher-is-better metrics) or rise above (for
lower-is-better metrics).

Default systems loaded from ``--results-dir`` (ignoring ``backup/``):
  1. ``Main``: ``recent_main.csv``
  2. ``Control v16``: ``v16_offspring_control_new_metrics.csv``
  3. ``Null v16``: ``v16_null_obs_new_metrics.csv``

Metrics that are only present in newer CSVs (such as
``overall/avg_rotation_error_mlh`` and ``overall/percent_symmetry_detected``)
are automatically compared across the systems that report them, with ``N/A``
shown for older runs.

Generates four figures plus CSV summary tables in ``--output-dir``:
  - ``01_overall_vs_best.png``: Overall mean across all matched benchmarks,
    anchored at ``0`` for the top-performing system per metric.
  - ``02_suite_breakdown_vs_best.png``: Mean performance per benchmark suite,
    anchored at ``0`` for the top-performing system within each suite.
  - ``03_per_benchmark_distributions.png``: Distribution of per-benchmark gaps
    relative to each benchmark's best system across all systems.
  - ``04_ycb_per_benchmark_table.png``: Side-by-side visual matrix of raw
    Accuracy, Matching Steps, Rotation Error, MLH Rotation Error, and Symmetry
    Detected (%) on all YCB benchmarks (including runs with a missing/in-flight
    condition clearly marked N/A).

Usage:
    .venv/bin/python tools/AAP_scripts/analyze_benchmark_results.py \
        --results-dir ../results/AAP_analysis/aws_results \
        --output-dir ../results/AAP_analysis/script_outputs/v16_analysis
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Styling & constants
# ---------------------------------------------------------------------------

DEFAULT_SYSTEMS: list[tuple[str, str]] = [
    ("Main", "recent_main.csv"),
    ("Control v16", "v16_offspring_control_new_metrics.csv"),
    ("Null v16", "v16_null_obs_new_metrics.csv"),
]

SYSTEM_COLORS = {
    "Main": "#6C757D",         # neutral slate gray
    "Control v16": "#457B9D",  # steel blue
    "Null v16": "#2A9D8F",     # teal
}

CATEGORY_ORDER = ["YCB-10sim", "YCB-77", "YCB-10dist", "Unsupervised", "COWS"]

CATEGORY_COLORS = {
    "YCB-10sim": "#E63946",     # crimson red
    "YCB-77": "#1D3557",        # deep navy
    "YCB-10dist": "#2A9D8F",    # teal
    "Unsupervised": "#9B5DE5",  # purple
    "COWS": "#E9A825",          # amber
}

METRIC_SPECS: list[dict[str, object]] = [
    {
        "col": "overall/percent_correct",
        "title": "Accuracy",
        "unit": "pp",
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
        "title": "Timeout MLH Rate",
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
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "text.color": "#222222",
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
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
    """Return the subset of systems whose CSV contains ``col``."""
    return [s for s in sys_names if col in cleaned[s].columns]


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
        raw_unit = str(spec["raw_unit"])
        fmt = str(spec["fmt"])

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
            width=0.58,
            color=colors,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.axhline(0.0, color="#222222", linewidth=1.3, zorder=4)

        # Compute clean y-limits so labels and star markers have breathing room
        finite_deltas = deltas[~np.isnan(deltas)]
        max_abs = float(np.max(np.abs(finite_deltas))) if len(finite_deltas) else 1.0
        if max_abs < 1e-9:
            max_abs = 1.0
        if direction == "higher":
            ax.set_ylim(-max_abs * 1.38, max_abs * 0.38)
            ax.axhspan(0.0, max_abs * 0.38, color="#2A9D8F", alpha=0.07, zorder=0)
            arrow_txt = "↑ higher is better  (0 = best; others fall below)"
        else:
            ax.set_ylim(-max_abs * 0.34, max_abs * 1.38)
            ax.axhspan(-max_abs * 0.34, 0.0, color="#2A9D8F", alpha=0.07, zorder=0)
            arrow_txt = "↓ lower is better  (0 = best; others rise above)"

        for idx, (val, d, best_flag) in enumerate(
            zip(means, deltas, is_best, strict=True)
        ):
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
                    fontsize=8.2,
                    style="italic",
                    color="#777777",
                )
                continue
            raw_str = f"{fmt.format(val)}{raw_unit}"
            if best_flag:
                ax.scatter(
                    [idx],
                    [0.0],
                    marker="*",
                    s=240,
                    color="#F4A261",
                    edgecolors="#222222",
                    linewidths=0.9,
                    zorder=6,
                )
                y_off = 10 if direction == "higher" else -12
                va = "bottom" if direction == "higher" else "top"
                ax.annotate(
                    f"BEST (0)\n{raw_str}",
                    xy=(idx, 0.0),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=8.1,
                    fontweight="bold",
                    color="#111111",
                )
            else:
                va = "top" if direction == "higher" else "bottom"
                y_off = -5 if direction == "higher" else 5
                delta_lbl = (
                    f"{d:+.2f}{unit}\n({raw_str})"
                    if unit in ("°", "s")
                    else f"{d:+.2f} {unit}\n({raw_str})"
                )
                ax.annotate(
                    delta_lbl,
                    xy=(idx, d),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=7.8,
                    color="#222222",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(sys_names, fontsize=9.0, fontweight="bold")
        ax.set_ylabel(f"Diff from Best Mean ({unit})", fontsize=9.2)
        ax.set_title(
            f"{spec['title']}  (n={len(valid_b)})\n{arrow_txt}",
            fontsize=10.3,
            fontweight="bold",
            pad=8,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    fig.suptitle(
        f"Overall System Comparison Across All {len(common)} Matched Benchmarks\n"
        "0 Line = Best-Performing System Mean in Each Metric",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.93])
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
                alpha=0.88,
                edgecolor="white",
                linewidth=0.5,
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
                        s=105,
                        color=SYSTEM_COLORS.get(s_name, "#555555"),
                        edgecolors="#111111",
                        linewidths=0.7,
                        zorder=6,
                    )
                else:
                    va = "top" if direction == "higher" else "bottom"
                    y_off = -3 if direction == "higher" else 3
                    ax.annotate(
                        f"{dv:+.1f}",
                        xy=(bx, dv),
                        xytext=(0, y_off),
                        textcoords="offset points",
                        ha="center",
                        va=va,
                        fontsize=6.8,
                        rotation=90 if len(sys_names) >= 5 else 0,
                        color="#222222",
                    )

        ax.axhline(0.0, color="#222222", linewidth=1.2, zorder=4)
        ax.axvline(0.5, color="#AAAAAA", linestyle="--", linewidth=0.9, alpha=0.75)

        max_abs = max((abs(v) for v in all_deltas), default=1.0)
        if max_abs < 1e-9:
            max_abs = 1.0
        if direction == "higher":
            ax.set_ylim(-max_abs * 1.38, max_abs * 0.22)
            ax.axhspan(0.0, max_abs * 0.22, color="#2A9D8F", alpha=0.06, zorder=0)
            arrow_txt = "↑ higher is better (★ on 0 = suite best)"
        else:
            ax.set_ylim(-max_abs * 0.22, max_abs * 1.38)
            ax.axhspan(-max_abs * 0.22, 0.0, color="#2A9D8F", alpha=0.06, zorder=0)
            arrow_txt = "↓ lower is better (★ on 0 = suite best)"

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{g}\n(n={n_g})" for g, n_g in zip(groups, group_counts, strict=True)],
            fontsize=8.5,
        )
        ax.set_ylabel(f"Mean Diff from Suite Best ({unit})", fontsize=9.2)
        ax.set_title(
            f"{spec['title']} by Suite\n{arrow_txt}",
            fontsize=10.6,
            fontweight="bold",
            pad=8,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    star_handle = mlines.Line2D(
        [],
        [],
        color="none",
        marker="*",
        markerfacecolor="#F4A261",
        markeredgecolor="#111111",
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
        edgecolor="#CCCCCC",
        fontsize=9.3,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Mean Performance Gap Relative to Suite Best Across Benchmark Suites",
        fontsize=13.5,
        fontweight="bold",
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
    fig, axes = plt.subplots(2, 4, figsize=(20.5, 9.8), dpi=200)
    rng = np.random.default_rng(42)

    for ax, spec in zip(axes.flat, METRIC_SPECS, strict=True):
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
        cats = [categorize_benchmark(b) for b in valid_b]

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
                    fontsize=8.2,
                    style="italic",
                    color="#777777",
                )
                continue
            vals = gaps[s_name].to_numpy()
            bp = ax.boxplot(
                [vals],
                positions=[idx],
                widths=0.45,
                patch_artist=True,
                showfliers=False,
                zorder=2,
                medianprops={"color": "#222222", "linewidth": 1.5, "linestyle": "--"},
                whiskerprops={"color": "#777777", "linewidth": 0.9},
                capprops={"color": "#777777", "linewidth": 0.9},
            )
            bp["boxes"][0].set_facecolor(SYSTEM_COLORS.get(s_name, "#555555"))
            bp["boxes"][0].set_alpha(0.20)
            bp["boxes"][0].set_edgecolor(SYSTEM_COLORS.get(s_name, "#555555"))
            bp["boxes"][0].set_linewidth(1.1)

            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            for cat in CATEGORY_ORDER:
                mask = np.array([c == cat for c in cats])
                if mask.any():
                    ax.scatter(
                        idx + jitter[mask],
                        vals[mask],
                        color=CATEGORY_COLORS[cat],
                        s=22,
                        alpha=0.80,
                        edgecolors="white",
                        linewidths=0.35,
                        zorder=4,
                    )

            mean_v = float(np.mean(vals))
            n_wins = int(np.sum(np.isclose(vals, 0.0, atol=1e-9)))
            ax.scatter(
                [idx],
                [mean_v],
                marker="D",
                s=44,
                color="white",
                edgecolors="#111111",
                linewidths=1.5,
                zorder=6,
            )
            ax.annotate(
                f"μ={mean_v:+.2f}\n({n_wins}/{len(vals)} best)",
                xy=(idx, 1.0 if direction == "higher" else 0.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, -4 if direction == "higher" else 4),
                textcoords="offset points",
                ha="center",
                va="top" if direction == "higher" else "bottom",
                fontsize=7.1,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": SYSTEM_COLORS.get(s_name, "#888888"),
                    "alpha": 0.9,
                    "linewidth": 0.7,
                },
            )

        ax.axhline(0.0, color="#222222", linewidth=1.1, zorder=1)
        if direction == "higher":
            ax.set_ylim(-max_abs * 1.15, max_abs * 0.42)
            arrow_txt = "↑ 0 = best on benchmark (closer to 0 is better)"
        else:
            ax.set_ylim(-max_abs * 0.42, max_abs * 1.15)
            arrow_txt = "↓ 0 = best on benchmark (closer to 0 is better)"

        ax.set_xlim(-0.55, len(sys_names) - 0.45)
        ax.set_xticks(range(len(sys_names)))
        ax.set_xticklabels(sys_names, fontsize=8.8, fontweight="bold")
        ax.set_ylabel(f"Gap vs. Benchmark Best ({unit})", fontsize=9.0)
        ax.set_title(
            f"{spec['title']}  (n={len(valid_b)})\n{arrow_txt}",
            fontsize=10.1,
            fontweight="bold",
            pad=8,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    active_cats = [
        c for c in CATEGORY_ORDER if any(categorize_benchmark(b) == c for b in common)
    ]
    cat_handles = [
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markerfacecolor=CATEGORY_COLORS[c],
            markeredgecolor="white",
            markersize=7.5,
            label=f"{c} (n={sum(categorize_benchmark(b) == c for b in common)})",
        )
        for c in active_cats
    ]
    stat_handles = [
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="D",
            markerfacecolor="white",
            markeredgecolor="#111111",
            markeredgewidth=1.5,
            markersize=6.5,
            label="Mean Gap",
        ),
        mlines.Line2D(
            [],
            [],
            color="#222222",
            linestyle="--",
            linewidth=1.5,
            label="Median",
        ),
    ]
    fig.legend(
        handles=cat_handles + stat_handles,
        loc="lower center",
        ncol=7,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Per-Benchmark Distribution of Gaps Relative to Each Benchmark's Best System\n"
        "Shows Mean Gap (◆), Median (--), and How Often Each System Achieves/Ties Best",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.93])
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
    """Visual heatmap table of Accuracy, Steps, Rot Error, MLH Rot Error, and Symmetry.

    Includes runs that are missing or still in-flight in one condition (marked N/A)
    so all YCB benchmarks remain visible.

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
            "Accuracy (%)\n↑ higher is better",
            "higher",
            "{:.1f}",
        ),
        (
            "overall/avg_num_monty_matching_steps",
            "Matching Steps\n↓ lower is better",
            "lower",
            "{:.1f}",
        ),
        (
            "overall/avg_rotation_error",
            "Rotation Error (°)\n↓ lower is better",
            "lower",
            "{:.1f}",
        ),
        (
            "overall/avg_rotation_error_mlh",
            "MLH Rot Error (°)\n↓ lower is better",
            "lower",
            "{:.1f}",
        ),
        (
            "overall/percent_symmetry_detected",
            "Symmetry (%)\n↓ lower is better",
            "lower",
            "{:.1f}",
        ),
    ]

    fig, axes = plt.subplots(
        1, len(panels), figsize=(22.0, max(7.5, 0.48 * len(ycb_b) + 2.2)), dpi=200
    )

    for ax_idx, (ax, (col, title, direction, fmt)) in enumerate(
        zip(axes, panels, strict=True)
    ):
        raw = np.full((len(ycb_b), len(sys_names)), np.nan)
        norm = np.full((len(ycb_b), len(sys_names)), np.nan)

        for r_i, b in enumerate(ycb_b):
            for c_i, s in enumerate(sys_names):
                if b in cleaned[s].index and col in cleaned[s].columns:
                    raw[r_i, c_i] = float(cleaned[s].loc[b, col])
            row = raw[r_i]
            valid = ~np.isnan(row)
            if valid.any():
                rmin, rmax = float(np.nanmin(row)), float(np.nanmax(row))
                if rmax - rmin < 1e-9:
                    norm[r_i, valid] = 1.0  # all tied best
                elif direction == "higher":
                    norm[r_i, valid] = (row[valid] - rmin) / (rmax - rmin)
                else:
                    norm[r_i, valid] = (rmax - row[valid]) / (rmax - rmin)

        cmap = plt.cm.RdYlGn.copy()
        cmap.set_bad("#E9ECEF")
        ax.imshow(norm, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto", alpha=0.55)

        for r_i in range(len(ycb_b)):
            row = raw[r_i]
            valid = ~np.isnan(row)
            best_v = (
                (np.nanmax(row) if direction == "higher" else np.nanmin(row))
                if valid.any()
                else np.nan
            )
            for c_i in range(len(sys_names)):
                val = row[c_i]
                if np.isnan(val):
                    ax.text(
                        c_i, r_i, "N/A",
                        ha="center", va="center", fontsize=8.0, color="#777777",
                        style="italic",
                    )
                else:
                    is_best = np.isclose(val, best_v, atol=1e-9)
                    ax.text(
                        c_i, r_i,
                        fmt.format(val),
                        ha="center", va="center",
                        fontsize=8.4,
                        fontweight="bold" if is_best else "normal",
                        color="#0B3D2E" if is_best else "#222222",
                    )

        # Horizontal category dividers
        for r_i in range(1, len(ycb_b)):
            if categorize_benchmark(ycb_b[r_i]) != categorize_benchmark(ycb_b[r_i - 1]):
                ax.axhline(r_i - 0.5, color="#333333", linewidth=1.3)

        ax.set_xticks(range(len(sys_names)))
        ax.set_xticklabels(sys_names, fontsize=8.5, fontweight="bold")
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=26)

        if ax_idx == 0:
            ax.set_yticks(range(len(ycb_b)))
            ax.set_yticklabels(
                [short_benchmark_label(b) for b in ycb_b], fontsize=8.5
            )
            for tick, b in zip(ax.get_yticklabels(), ycb_b, strict=True):
                tick.set_color(CATEGORY_COLORS[categorize_benchmark(b)])
                tick.set_fontweight("bold")
        else:
            ax.set_yticks(range(len(ycb_b)))
            ax.set_yticklabels([])

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#CCCCCC")

    fig.suptitle(
        "Per-Benchmark Raw Results Across All YCB Runs "
        "(Bold = Row Best; Green → Red = Best → Worst)\n"
        "Includes runs where one system is missing/in-progress "
        "or lacks newer metrics (N/A)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.93])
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
        / "v16_analysis",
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
