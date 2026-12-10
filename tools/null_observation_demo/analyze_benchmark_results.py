# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Analyze and plot benchmark results comparing Main, Offspring Control, and Null Obs.

Compares three experimental conditions across all benchmarks where all three
conditions have valid (non-NaN) results:
  1. Baseline (`main`): ``recent_main.csv``
  2. Offspring Hypotheses (Control): ``offspring_hyps_v11_control.csv``
  3. Null Observations + Offspring: ``null_obs_v11_7sm_hexagon.csv``

Generates four figures plus CSV summary tables in ``--output-dir``:
  - ``01_relative_diff_distributions.png``: Distribution & mean/median of
    differences across benchmarks for 6 key metrics across all 3 pairwise
    contrasts (Control vs Main, Null Obs vs Main, Null Obs vs Control).
  - ``02_category_breakdown.png``: Mean differences broken down by benchmark
    suite (YCB-10sim, YCB-77, YCB-10dist, COWS, Unsupervised, All).
  - ``03_per_benchmark_breakdown.png``: Per-benchmark comparison for all 26
    matched runs grouped by suite.
  - ``04_tradeoff_and_runtime.png``: Speed-vs-accuracy trade-off scatter and
    episode runtime overhead breakdown.

Usage:
    .venv/bin/python tools/null_observation_demo/analyze_benchmark_results.py \
        --results-dir /Users/nleadholm/tbp/results/null_obs_analysis/v11 \
        --output-dir tools/null_observation_demo/output/v11_benchmark_analysis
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

CATEGORY_ORDER = ["YCB-10sim", "YCB-77", "YCB-10dist", "Unsupervised", "COWS"]

CATEGORY_COLORS = {
    "YCB-10sim": "#E63946",     # crimson red
    "YCB-77": "#1D3557",        # deep navy
    "YCB-10dist": "#2A9D8F",    # teal
    "Unsupervised": "#9B5DE5",  # purple
    "COWS": "#E9A825",          # amber
}

CONTRAST_STYLES = {
    "ctrl_vs_main": {
        "label": "Offspring (Control) vs Main",
        "short": "Control\nvs Main",
        "color": "#457B9D",
    },
    "null_vs_main": {
        "label": "Null Obs + Offspring vs Main",
        "short": "Null+Off.\nvs Main",
        "color": "#E76F51",
    },
    "null_vs_ctrl": {
        "label": "Null Obs + Offspring vs Control",
        "short": "Null+Off.\nvs Control",
        "color": "#2A9D8F",
    },
}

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

    Strips trailing 8-character W&B hash suffixes (e.g. ``_c6wfn7ma``) and the
    ``_no_null_obs`` suffix used by the offspring control runs.
    """
    name = re.sub(r"_[a-z0-9]{8}$", "", raw_name.strip())
    name = re.sub(r"_no_null_obs$", "", name)
    return name


def categorize_benchmark(name: str) -> str:
    """Assign each benchmark to a high-level suite."""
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
    """Create a concise, readable label for per-benchmark y-axes."""
    s = name
    replacements = [
        ("base_config_", "base_"),
        ("base_infer_cows_", "cows_base_"),
        ("randrot_noise_infer_cows_", "cows_rr_noise_"),
        ("randrot_noise_", "rr_noise_"),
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


def load_and_align(
    main_csv: Path, control_csv: Path, null_csv: Path
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Load the three CSVs and inner-join on valid matched benchmarks."""
    raw = {
        "main": pd.read_csv(main_csv),
        "control": pd.read_csv(control_csv),
        "null_obs": pd.read_csv(null_csv),
    }

    cleaned: dict[str, pd.DataFrame] = {}
    failed_runs: dict[str, list[str]] = {}
    for cond, df in raw.items():
        df = df.copy()
        df["benchmark"] = df["Name"].map(canonical_benchmark_name)
        invalid = df["overall/percent_correct"].isna()
        failed_runs[cond] = df.loc[invalid, "benchmark"].tolist()
        df = df.loc[~invalid].drop_duplicates(subset=["benchmark"]).set_index("benchmark")
        cleaned[cond] = df

    common = sorted(
        set(cleaned["main"].index)
        & set(cleaned["control"].index)
        & set(cleaned["null_obs"].index)
    )

    all_names = sorted(
        set(cleaned["main"].index)
        | set(cleaned["control"].index)
        | set(cleaned["null_obs"].index)
    )
    excluded = [b for b in all_names if b not in common]
    meta = {
        "excluded": excluded,
        "failed_main": failed_runs["main"],
        "failed_control": failed_runs["control"],
        "failed_null_obs": failed_runs["null_obs"],
    }

    metrics = [
        "overall/percent_correct",
        "overall/avg_num_monty_matching_steps",
        "overall/avg_rotation_error",
        "overall/percent_used_mlh_after_timeout",
        "overall/avg_goal_attempts",
        "overall/avg_goal_success",
        "overall/avg_episode_run_time",
        "overall/avg_prediction_error",
        "overall/num_episodes",
    ]

    records = []
    for b in common:
        rec: dict[str, object] = {
            "benchmark": b,
            "short_name": short_benchmark_label(b),
            "category": categorize_benchmark(b),
        }
        for m in metrics:
            vm = float(cleaned["main"].loc[b, m])
            vc = float(cleaned["control"].loc[b, m])
            vn = float(cleaned["null_obs"].loc[b, m])
            rec[f"{m}__main"] = vm
            rec[f"{m}__control"] = vc
            rec[f"{m}__null_obs"] = vn

            # Absolute differences
            rec[f"{m}__ctrl_vs_main_abs"] = vc - vm
            rec[f"{m}__null_vs_main_abs"] = vn - vm
            rec[f"{m}__null_vs_ctrl_abs"] = vn - vc

            # Relative (%) differences (NaN if denominator is 0 or NaN)
            rec[f"{m}__ctrl_vs_main_rel"] = (
                100.0 * (vc - vm) / vm if pd.notna(vm) and vm != 0 else np.nan
            )
            rec[f"{m}__null_vs_main_rel"] = (
                100.0 * (vn - vm) / vm if pd.notna(vm) and vm != 0 else np.nan
            )
            rec[f"{m}__null_vs_ctrl_rel"] = (
                100.0 * (vn - vc) / vc if pd.notna(vc) and vc != 0 else np.nan
            )
        records.append(rec)

    aligned = pd.DataFrame(records)
    aligned["cat_rank"] = aligned["category"].map(
        {c: i for i, c in enumerate(CATEGORY_ORDER)}
    )
    aligned = aligned.sort_values(["cat_rank", "benchmark"]).reset_index(drop=True)
    return aligned, meta


# ---------------------------------------------------------------------------
# Plot 1: Distribution & Mean of Relative Differences Across Benchmarks
# ---------------------------------------------------------------------------


def plot_relative_diff_distributions(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot distributions (box + jittered points + mean/median) for 6 metrics."""
    panel_specs = [
        (
            "overall/avg_num_monty_matching_steps",
            "rel",
            "Matching Steps",
            "Relative Diff (%)",
            "lower",
        ),
        (
            "overall/percent_correct",
            "abs",
            "Accuracy",
            "Difference (pp)",
            "higher",
        ),
        (
            "overall/avg_rotation_error",
            "rel",
            "Rotation Error",
            "Relative Diff (%)",
            "lower",
        ),
        (
            "overall/percent_used_mlh_after_timeout",
            "abs",
            "Timeout MLH Rate",
            "Difference (pp)",
            "lower",
        ),
        (
            "overall/avg_goal_success",
            "rel",
            "Goal Success Rate",
            "Relative Diff (%)",
            "higher",
        ),
        (
            "overall/avg_episode_run_time",
            "rel",
            "Episode Runtime",
            "Relative Diff (%)",
            "lower",
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=200)
    rng = np.random.default_rng(42)
    contrasts = ["ctrl_vs_main", "null_vs_main", "null_vs_ctrl"]

    for ax, (metric, mode, title, ylabel, better) in zip(
        axes.flat, panel_specs, strict=True
    ):
        all_vals = []
        for idx, contrast in enumerate(contrasts):
            col = f"{metric}__{contrast}_{mode}"
            sub = df[[col, "category"]].dropna()
            vals = sub[col].to_numpy()
            all_vals.extend(vals.tolist())

            # Boxplot (subtle background)
            bp = ax.boxplot(
                [vals],
                positions=[idx],
                widths=0.42,
                patch_artist=True,
                showfliers=False,
                zorder=2,
                medianprops={"color": "#222222", "linewidth": 1.6, "linestyle": "--"},
                whiskerprops={"color": "#777777", "linewidth": 1.0},
                capprops={"color": "#777777", "linewidth": 1.0},
            )
            bp["boxes"][0].set_facecolor(CONTRAST_STYLES[contrast]["color"])
            bp["boxes"][0].set_alpha(0.18)
            bp["boxes"][0].set_edgecolor(CONTRAST_STYLES[contrast]["color"])
            bp["boxes"][0].set_linewidth(1.1)

            # Individual benchmark points colored by suite
            jitter = rng.uniform(-0.15, 0.15, size=len(vals))
            for cat in CATEGORY_ORDER:
                mask = (sub["category"] == cat).to_numpy()
                if mask.any():
                    ax.scatter(
                        idx + jitter[mask],
                        vals[mask],
                        color=CATEGORY_COLORS[cat],
                        s=26,
                        alpha=0.82,
                        edgecolors="white",
                        linewidths=0.4,
                        zorder=4,
                    )

            # Mean diamond + SEM error bar
            mean_v = float(np.mean(vals))
            med_v = float(np.median(vals))
            sem_v = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            ax.errorbar(
                idx,
                mean_v,
                yerr=sem_v,
                fmt="D",
                color="#111111",
                markerfacecolor="white",
                markeredgewidth=1.6,
                markersize=6.5,
                elinewidth=1.4,
                capsize=3.5,
                zorder=6,
            )

            # Store summary annotation at top of panel (positioned after ylim)
            unit = "%" if mode == "rel" else "pp"
            ax.annotate(
                f"μ={mean_v:+.1f}{unit}\nmed={med_v:+.1f}{unit}",
                xy=(idx, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, -4),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=7.6,
                fontweight="normal",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "white",
                    "edgecolor": CONTRAST_STYLES[contrast]["color"],
                    "alpha": 0.9,
                    "linewidth": 0.8,
                },
            )

        # Zero reference line and subtle improvement shading
        ax.axhline(0.0, color="#333333", linestyle="-", linewidth=0.9, alpha=0.7, zorder=1)
        ymin, ymax = ax.get_ylim()
        pad_top = (ymax - ymin) * 0.30
        pad_bot = (ymax - ymin) * 0.08
        new_ymin, new_ymax = ymin - pad_bot, ymax + pad_top
        ax.set_ylim(new_ymin, new_ymax)

        if better == "lower":
            ax.axhspan(new_ymin, 0.0, color="#2A9D8F", alpha=0.05, zorder=0)
            arrow_txt = "↓ lower is better"
        else:
            ax.axhspan(0.0, new_ymax, color="#2A9D8F", alpha=0.05, zorder=0)
            arrow_txt = "↑ higher is better"

        ax.set_xticks(range(len(contrasts)))
        ax.set_xticklabels(
            [CONTRAST_STYLES[c]["short"] for c in contrasts], fontsize=9.2
        )
        ax.set_ylabel(ylabel, fontsize=9.5)
        n_valid = df[f"{metric}__null_vs_ctrl_{mode}"].notna().sum()
        ax.set_title(
            f"{title}  (n={n_valid})\n{arrow_txt}",
            fontsize=10.8,
            fontweight="bold",
            pad=8,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # Shared legend at bottom
    cat_handles = [
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markerfacecolor=CATEGORY_COLORS[c],
            markeredgecolor="white",
            markersize=7.5,
            label=f"{c} (n={(df['category'] == c).sum()})",
        )
        for c in CATEGORY_ORDER
    ]
    stat_handles = [
        mlines.Line2D(
            [],
            [],
            color="#111111",
            marker="D",
            markerfacecolor="white",
            markeredgewidth=1.6,
            markersize=6.5,
            label="Mean ± SEM",
        ),
        mlines.Line2D(
            [],
            [],
            color="#222222",
            linestyle="--",
            linewidth=1.6,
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
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Relative & Absolute Differences Across All Matched Benchmarks (v11)\n"
        "Baseline (Main)  vs.  Offspring Control  vs.  Null Observations + Offspring",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.93])
    out = output_dir / "01_relative_diff_distributions.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Plot 2: Category Breakdown (Mean by Benchmark Suite)
# ---------------------------------------------------------------------------


def plot_category_breakdown(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot grouped bar charts of mean differences by benchmark suite."""
    specs = [
        (
            "overall/avg_num_monty_matching_steps",
            "rel",
            "Matching Steps (% Rel. Diff, ↓ better)",
            "%",
            "lower",
        ),
        (
            "overall/percent_correct",
            "abs",
            "Accuracy (Percentage Points Diff, ↑ better)",
            "pp",
            "higher",
        ),
        (
            "overall/avg_rotation_error",
            "rel",
            "Rotation Error (% Rel. Diff, ↓ better)",
            "%",
            "lower",
        ),
        (
            "overall/avg_goal_success",
            "rel",
            "Goal Success Rate (% Rel. Diff, ↑ better)",
            "%",
            "higher",
        ),
    ]

    groups = ["All"] + CATEGORY_ORDER
    contrasts = ["ctrl_vs_main", "null_vs_main", "null_vs_ctrl"]
    bar_w = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=200)

    for ax, (metric, mode, title, unit, better) in zip(
        axes.flat, specs, strict=True
    ):
        x = np.arange(len(groups))
        for c_idx, contrast in enumerate(contrasts):
            col = f"{metric}__{contrast}_{mode}"
            means = []
            sems = []
            for g in groups:
                sub = df[col].dropna() if g == "All" else df.loc[df["category"] == g, col].dropna()
                if len(sub) == 0:
                    means.append(np.nan)
                    sems.append(0.0)
                else:
                    means.append(float(sub.mean()))
                    sems.append(
                        float(sub.std(ddof=1) / np.sqrt(len(sub))) if len(sub) > 1 else 0.0
                    )

            offsets = x + (c_idx - 1) * bar_w
            ax.bar(
                offsets,
                means,
                width=bar_w * 0.92,
                color=CONTRAST_STYLES[contrast]["color"],
                alpha=0.86,
                edgecolor="white",
                linewidth=0.6,
                label=CONTRAST_STYLES[contrast]["label"],
                zorder=3,
            )
            ax.errorbar(
                offsets,
                means,
                yerr=sems,
                fmt="none",
                ecolor="#333333",
                elinewidth=1.0,
                capsize=2.5,
                zorder=4,
            )
            for bx, val, sem in zip(offsets, means, sems, strict=True):
                if np.isnan(val):
                    continue
                y_pos = val + (sem if val >= 0 else -sem)
                va = "bottom" if val >= 0 else "top"
                dy = 3 if val >= 0 else -3
                ax.annotate(
                    f"{val:+.1f}",
                    xy=(bx, y_pos),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=7.2,
                    color="#222222",
                )

        ax.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
        ymin, ymax = ax.get_ylim()
        span = ymax - ymin
        ax.set_ylim(ymin - 0.14 * span, ymax + 0.16 * span)
        if better == "lower":
            ax.axhspan(ax.get_ylim()[0], 0.0, color="#2A9D8F", alpha=0.05, zorder=0)
        else:
            ax.axhspan(0.0, ax.get_ylim()[1], color="#2A9D8F", alpha=0.05, zorder=0)

        # Build x-tick labels with group counts
        xtick_labels = []
        for g in groups:
            n_g = (
                df[f"{metric}__null_vs_ctrl_{mode}"].notna().sum()
                if g == "All"
                else df.loc[df["category"] == g, f"{metric}__null_vs_ctrl_{mode}"].notna().sum()
            )
            xtick_labels.append(f"{g}\n(n={n_g})")

        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, fontsize=9.0)
        ax.axvline(0.5, color="#AAAAAA", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_ylabel(f"Mean Diff ({unit})", fontsize=9.5)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Mean Effect Breakdown by Benchmark Suite (± SEM across benchmarks)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.94])
    out = output_dir / "02_category_breakdown.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Plot 3: Per-Benchmark Detailed Breakdown
# ---------------------------------------------------------------------------


def plot_per_benchmark_breakdown(df: pd.DataFrame, output_dir: Path) -> Path:
    """Horizontal bar comparison for all 26 matched benchmarks across 4 metrics."""
    # Reverse order so YCB-10sim appears at the top
    plot_df = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_df))
    h = 0.36

    specs = [
        (
            "overall/avg_num_monty_matching_steps",
            "rel",
            "Matching Steps\n(% vs Main, ↓ better)",
            "lower",
        ),
        (
            "overall/percent_correct",
            "abs",
            "Accuracy\n(pp vs Main, ↑ better)",
            "higher",
        ),
        (
            "overall/avg_rotation_error",
            "rel",
            "Rotation Error\n(% vs Main, ↓ better)",
            "lower",
        ),
        (
            "overall/avg_goal_success",
            "rel",
            "Goal Success\n(% vs Main, ↑ better)",
            "higher",
        ),
    ]

    fig, axes = plt.subplots(
        1, 4, figsize=(18.5, 11.5), sharey=True, dpi=200
    )

    # Identify category boundary positions for horizontal dividers
    cat_boundaries = []
    for i in range(1, len(plot_df)):
        if plot_df.loc[i, "category"] != plot_df.loc[i - 1, "category"]:
            cat_boundaries.append(i - 0.5)

    for ax_idx, (ax, (metric, mode, title, better)) in enumerate(
        zip(axes, specs, strict=True)
    ):
        ctrl_vals = plot_df[f"{metric}__ctrl_vs_main_{mode}"].to_numpy()
        null_vals = plot_df[f"{metric}__null_vs_main_{mode}"].to_numpy()

        ax.barh(
            y + h / 2,
            ctrl_vals,
            height=h,
            color=CONTRAST_STYLES["ctrl_vs_main"]["color"],
            alpha=0.85,
            label="Offspring (Control) vs Main",
            zorder=3,
        )
        ax.barh(
            y - h / 2,
            null_vals,
            height=h,
            color=CONTRAST_STYLES["null_vs_main"]["color"],
            alpha=0.88,
            label="Null Obs + Offspring vs Main",
            zorder=3,
        )

        ax.axvline(0.0, color="#333333", linewidth=0.9, zorder=4)
        for b_pos in cat_boundaries:
            ax.axhline(b_pos, color="#BBBBBB", linestyle="--", linewidth=0.8, zorder=1)

        xmin, xmax = ax.get_xlim()
        if better == "lower":
            ax.axvspan(xmin, 0.0, color="#2A9D8F", alpha=0.05, zorder=0)
        else:
            ax.axvspan(0.0, xmax, color="#2A9D8F", alpha=0.05, zorder=0)
        ax.set_xlim(xmin, xmax)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

        if ax_idx == 0:
            ax.set_yticks(y)
            ax.set_yticklabels(plot_df["short_name"], fontsize=8.4)
            # Color y-tick labels by benchmark suite
            for tick, cat in zip(
                ax.get_yticklabels(), plot_df["category"], strict=True
            ):
                tick.set_color(CATEGORY_COLORS[cat])
                tick.set_fontweight("normal")

    # Add suite annotations along right margin of last subplot
    last_ax = axes[-1]
    for cat in CATEGORY_ORDER:
        idxs = plot_df.index[plot_df["category"] == cat].to_numpy()
        if len(idxs) > 0:
            mid_y = float(np.mean(idxs))
            last_ax.annotate(
                cat,
                xy=(1.02, mid_y),
                xycoords=("axes fraction", "data"),
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
                color=CATEGORY_COLORS[cat],
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=9.5,
        bbox_to_anchor=(0.48, 0.01),
    )

    fig.suptitle(
        "Per-Benchmark Comparison Relative to Baseline (Main) — All 26 Matched Runs",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.045, 0.94, 0.955])
    out = output_dir / "03_per_benchmark_breakdown.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Plot 4: Speed vs Accuracy Trade-off & Runtime Overhead
# ---------------------------------------------------------------------------


def plot_tradeoff_and_runtime(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot speed-vs-accuracy trade-off (Null vs Control) and runtime overhead."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=200)

    # --- Left panel: Pure Null Obs effect (Null+Offspring vs Control) ---
    x_col = "overall/avg_num_monty_matching_steps__null_vs_ctrl_rel"
    y_col = "overall/percent_correct__null_vs_ctrl_abs"

    for cat in CATEGORY_ORDER:
        sub = df[df["category"] == cat]
        ax1.scatter(
            sub[x_col],
            sub[y_col],
            color=CATEGORY_COLORS[cat],
            s=65,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.6,
            label=f"{cat} (n={len(sub)})",
            zorder=4,
        )

    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9, zorder=2)
    ax1.axhline(0.0, color="#444444", linestyle="--", linewidth=0.9, zorder=2)

    xmin, xmax = ax1.get_xlim()
    ymin, ymax = ax1.get_ylim()
    xpad = (xmax - xmin) * 0.12
    ypad = (ymax - ymin) * 0.14
    ax1.set_xlim(xmin - xpad, xmax + xpad)
    ax1.set_ylim(ymin - ypad, ymax + ypad)

    # Shade win-win quadrant (faster & higher accuracy)
    ax1.axvspan(ax1.get_xlim()[0], 0.0, ymin=(0.0 - ax1.get_ylim()[0]) / (ax1.get_ylim()[1] - ax1.get_ylim()[0]), ymax=1.0, color="#2A9D8F", alpha=0.07, zorder=0)

    # Quadrant labels
    ax1.text(
        0.03, 0.96, "Faster & More Accurate\n(ideal)",
        transform=ax1.transAxes, ha="left", va="top",
        fontsize=8.2, color="#1B7A6E", fontweight="bold",
    )
    ax1.text(
        0.03, 0.04, "Faster, Lower Accuracy\n(speed-acc trade-off)",
        transform=ax1.transAxes, ha="left", va="bottom",
        fontsize=8.2, color="#8C4A32",
    )

    # Annotate notable points with clean non-overlapping offsets
    custom_offsets = {
        "rr_noise_10dist_dist_on_distm": (-12, 12),
        "rr_noise_77obj_surf": (-18, -16),
        "rr_noise_77obj_dist": (6, -4),
        "rr_noise_10simobj_dist": (6, 8),
        "base_10simobj_surf": (-10, 10),
        "rr_noise_10simobj_surf": (-24, -14),
        "cows_base_small_mono": (6, 6),
        "rr_noise_10dist_vocus_on_vocusm": (6, 6),
    }
    for _, row in df.iterrows():
        xv, yv = row[x_col], row[y_col]
        sname = row["short_name"]
        if abs(xv) >= 3.0 or abs(yv) >= 0.9:
            ox, oy = custom_offsets.get(sname, (5, 5 if yv >= 0 else -11))
            ax1.annotate(
                sname,
                xy=(xv, yv),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.4,
                color="#222222",
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
            )

    ax1.set_xlabel("Matching Steps Change: Null+Offspring vs Control (%)", fontsize=9.8)
    ax1.set_ylabel("Accuracy Change: Null+Offspring vs Control (pp)", fontsize=9.8)
    ax1.set_title(
        "Pure Null-Observation Effect: Speed vs. Accuracy\n(Null Obs + Offspring minus Offspring Control)",
        fontsize=11.0,
        fontweight="bold",
        pad=8,
    )
    ax1.grid(linestyle=":", alpha=0.45, zorder=0)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")

    # --- Right panel: Episode Runtime Overhead by Suite ---
    groups = ["All"] + CATEGORY_ORDER
    x = np.arange(len(groups))
    w = 0.26
    rt_contrasts = ["ctrl_vs_main", "null_vs_main", "null_vs_ctrl"]
    for c_idx, contrast in enumerate(rt_contrasts):
        col = f"overall/avg_episode_run_time__{contrast}_rel"
        means = [
            float(df[col].mean()) if g == "All" else float(df.loc[df["category"] == g, col].mean())
            for g in groups
        ]
        offsets = x + (c_idx - 1) * w
        ax2.bar(
            offsets,
            means,
            width=w * 0.9,
            color=CONTRAST_STYLES[contrast]["color"],
            alpha=0.86,
            edgecolor="white",
            label=CONTRAST_STYLES[contrast]["label"],
            zorder=3,
        )
        for bx, val in zip(offsets, means, strict=True):
            va = "bottom" if val >= 0 else "top"
            dy = 3 if val >= 0 else -3
            ax2.annotate(
                f"{val:+.0f}%",
                xy=(bx, val),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=7.3,
            )

    ax2.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
    ax2.axvline(0.5, color="#AAAAAA", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9.0)
    ax2.set_ylabel("Mean Episode Runtime Relative Diff (%)", fontsize=9.8)
    ax2.set_title(
        "Episode Runtime Overhead by Suite\n(Offspring adds compute; Null Obs slightly reduces it)",
        fontsize=11.0,
        fontweight="bold",
        pad=8,
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")

    fig.tight_layout()
    out = output_dir / "04_tradeoff_and_runtime.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Summary table export & console printout
# ---------------------------------------------------------------------------


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and median summary statistics across all groups and metrics."""
    metric_defs = [
        ("overall/avg_num_monty_matching_steps", "rel", "Matching Steps (% rel)"),
        ("overall/avg_num_monty_matching_steps", "abs", "Matching Steps (abs)"),
        ("overall/percent_correct", "abs", "Accuracy (pp)"),
        ("overall/avg_rotation_error", "rel", "Rotation Error (% rel)"),
        ("overall/avg_rotation_error", "abs", "Rotation Error (deg)"),
        ("overall/percent_used_mlh_after_timeout", "abs", "Timeout MLH Rate (pp)"),
        ("overall/avg_goal_success", "rel", "Goal Success (% rel)"),
        ("overall/avg_episode_run_time", "rel", "Episode Runtime (% rel)"),
        ("overall/avg_prediction_error", "rel", "Prediction Error (% rel)"),
    ]
    rows = []
    for grp_name in ["All"] + CATEGORY_ORDER:
        sub = df if grp_name == "All" else df[df["category"] == grp_name]
        for metric, mode, label in metric_defs:
            rec: dict[str, object] = {
                "group": grp_name,
                "metric": label,
                "n": int(sub[f"{metric}__null_vs_ctrl_{mode}"].notna().sum()),
            }
            for contrast in ["ctrl_vs_main", "null_vs_main", "null_vs_ctrl"]:
                s = sub[f"{metric}__{contrast}_{mode}"].dropna()
                rec[f"{contrast}_mean"] = float(s.mean()) if len(s) else np.nan
                rec[f"{contrast}_median"] = float(s.median()) if len(s) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/Users/nleadholm/tbp/results/null_obs_analysis/v11"),
        help="Directory containing the three benchmark CSV files.",
    )
    parser.add_argument(
        "--main-csv",
        type=str,
        default="recent_main.csv",
        help="Filename of baseline main CSV inside --results-dir.",
    )
    parser.add_argument(
        "--control-csv",
        type=str,
        default="offspring_hyps_v11_control.csv",
        help="Filename of offspring control CSV inside --results-dir.",
    )
    parser.add_argument(
        "--null-csv",
        type=str,
        default="null_obs_v11_7sm_hexagon.csv",
        help="Filename of null observations + offspring CSV inside --results-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tools/null_observation_demo/output/v11_benchmark_analysis"),
        help="Directory where plots and summary CSVs will be saved.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, meta = load_and_align(
        args.results_dir / args.main_csv,
        args.results_dir / args.control_csv,
        args.results_dir / args.null_csv,
    )

    print(f"Matched benchmarks present with valid data in all 3 conditions: {len(df)}")
    for cat in CATEGORY_ORDER:
        print(f"  - {cat:14s}: {(df['category'] == cat).sum()}")
    print(f"Excluded (missing or failed in >=1 condition): {len(meta['excluded'])}")
    for b in meta["excluded"]:
        note = " (failed/NaN in main)" if b in meta["failed_main"] else ""
        print(f"  - {b}{note}")

    outputs = [
        plot_relative_diff_distributions(df, args.output_dir),
        plot_category_breakdown(df, args.output_dir),
        plot_per_benchmark_breakdown(df, args.output_dir),
        plot_tradeoff_and_runtime(df, args.output_dir),
    ]

    summary_df = build_summary_table(df)
    summary_csv = args.output_dir / "summary_metrics.csv"
    per_bench_csv = args.output_dir / "per_benchmark_comparison.csv"
    summary_df.to_csv(summary_csv, index=False)
    df.to_csv(per_bench_csv, index=False)

    print("\nSaved figures:")
    for p in outputs:
        print(f"  - {p}")
    print(f"Saved tables:\n  - {summary_csv}\n  - {per_bench_csv}")

    print("\n=== Key Summary (All Matched Benchmarks, n=26) ===")
    all_summary = summary_df[summary_df["group"] == "All"].drop(columns=["group"])
    print(all_summary.to_string(index=False, float_format=lambda x: f"{x:+7.2f}"))


if __name__ == "__main__":
    main()
