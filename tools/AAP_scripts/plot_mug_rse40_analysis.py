# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
r"""Reusable analysis and plotting script for mug evaluation under rse=40.

Plots paired-episode distributions of MLH rotation error and matching steps
comparing Control (offspring hypotheses only) vs. AAP (Absent Attended
Percepts) alongside bar plots for false symmetry rate and classification
accuracy.

Paired episodes are clustered on the y-axis by experiment noise regime
(``Baseline``, ``Noise``, ``Raw Noise``) and drawn as directional dumbbell
segments:
  - Control: dot (``o``)
  - AAP: diamond (``D``)
  - Blue connecting line: improvement with AAP (lower error / fewer steps)
  - Purple connecting line (matching steps): more steps with AAP, but symmetry
    declaration correctly switched from ``True`` to ``False``
  - Pink connecting line: regression with AAP (higher error / more steps without
    fixing a false symmetry declaration)

Usage:
    .venv/bin/python tools/AAP_scripts/plot_mug_rse40_analysis.py \
        --results-dir ~/tbp/results/monty/projects/monty_runs/aao_symmetry_rse40_mug \
        --output-dir ../results/AAP_analysis/script_outputs/mug_rse40_analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Styling & constants
# ---------------------------------------------------------------------------

DEFAULT_RESULTS_DIR = Path(
    "/Users/nleadholm/tbp/results/monty/projects/monty_runs/aao_symmetry_rse40_mug"
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "results"
    / "AAP_analysis"
    / "script_outputs"
    / "mug_rse40_analysis"
)

CLUSTER_ORDER = ["Baseline", "Noise", "Raw Noise"]
CLUSTER_SUBTITLES = {
    "Baseline": "No noise",
    "Noise": "Feature & loc. noise",
    "Raw Noise": "Raw depth noise",
}
CLUSTER_BG = {
    "Baseline": "#F8FAFC",
    "Noise": "#F1F5F9",
    "Raw Noise": "#FFF7ED",
}

COLOR_IMPROVE = "#2563EB"  # vibrant blue (AAP improves)
COLOR_REGRESS = "#EC4899"  # vibrant pink (AAP regresses)
COLOR_SYM_FIXED = "#9333EA"  # rich purple (steps up, but false sym -> False)
COLOR_TIE = "#94A3B8"  # neutral slate gray (unchanged)

COLOR_CTRL_MARKER = "#334155"  # dark slate dot for Control
COLOR_CTRL_BAR = "#64748B"  # cool slate bar for Control
COLOR_AAP_BAR = "#2563EB"  # blue bar for AAP

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.85,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#1E293B",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def classify_experiment_type(exp_name: str) -> str:
    """Map an experiment name to its noise regime cluster.

    Returns:
        One of ``"Baseline"``, ``"Noise"``, or ``"Raw Noise"``.
    """
    lower = exp_name.lower()
    if "rawnoise" in lower:
        return "Raw Noise"
    if "noise" in lower:
        return "Noise"
    return "Baseline"


def _to_bool_series(series: pd.Series) -> pd.Series:
    """Coerce a CSV boolean column robustly to ``bool``.

    Returns:
        Boolean pandas Series.
    """
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})


def load_paired_object_episodes(
    results_dir: Path,
    *,
    object_name: str = "mug",
    control_suffix: str = "_no_absent_attended_percept",
) -> pd.DataFrame:
    """Load and pair Control vs. AAP episodes for ``object_name`` across runs.

    Args:
        results_dir: Directory containing paired ``<exp>/eval_stats.csv`` and
            ``<exp><control_suffix>/eval_stats.csv`` subdirectories.
        object_name: Target object to filter on (default ``"mug"``).
        control_suffix: Suffix identifying control run folders.

    Returns:
        DataFrame with one row per paired episode.

    Raises:
        FileNotFoundError: If ``results_dir`` does not exist or has no pairs.
        ValueError: If Control and AAP episode counts disagree for a benchmark.
    """
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    pairs: list[tuple[str, Path, Path]] = []
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir() or d.name.endswith(control_suffix):
            continue
        aap_csv = d / "eval_stats.csv"
        ctrl_csv = results_dir / f"{d.name}{control_suffix}" / "eval_stats.csv"
        if aap_csv.exists() and ctrl_csv.exists():
            pairs.append((d.name, aap_csv, ctrl_csv))

    if not pairs:
        raise FileNotFoundError(
            f"No paired eval_stats.csv runs found in {results_dir} "
            f"(control_suffix={control_suffix!r})."
        )

    frames: list[pd.DataFrame] = []
    for exp_name, aap_csv, ctrl_csv in pairs:
        aap = pd.read_csv(aap_csv)
        ctrl = pd.read_csv(ctrl_csv)
        aap = aap[aap["primary_target_object"] == object_name].reset_index(drop=True)
        ctrl = ctrl[ctrl["primary_target_object"] == object_name].reset_index(drop=True)
        if aap.empty and ctrl.empty:
            continue
        if len(aap) != len(ctrl):
            raise ValueError(
                f"Episode count mismatch for {exp_name} ({object_name}): "
                f"AAP={len(aap)} vs Control={len(ctrl)}"
            )

        align_cols = [
            c
            for c in ("episode_seed", "primary_target_rotation_euler")
            if c in aap.columns and c in ctrl.columns
        ]
        if align_cols and not all(
            (aap[c].astype(str) == ctrl[c].astype(str)).all() for c in align_cols
        ):
            aap = aap.sort_values(align_cols).reset_index(drop=True)
            ctrl = ctrl.sort_values(align_cols).reset_index(drop=True)

        frames.append(
            pd.DataFrame(
                {
                    "benchmark": exp_name,
                    "cluster": classify_experiment_type(exp_name),
                    "target_object": object_name,
                    "ctrl_mlh_rot": pd.to_numeric(
                        ctrl["rotation_error_mlh"], errors="coerce"
                    ),
                    "aap_mlh_rot": pd.to_numeric(
                        aap["rotation_error_mlh"], errors="coerce"
                    ),
                    "ctrl_steps": pd.to_numeric(
                        ctrl["monty_matching_steps"], errors="coerce"
                    ),
                    "aap_steps": pd.to_numeric(
                        aap["monty_matching_steps"], errors="coerce"
                    ),
                    "ctrl_sym": _to_bool_series(ctrl["symmetry_detected"]),
                    "aap_sym": _to_bool_series(aap["symmetry_detected"]),
                    "ctrl_correct": ctrl["primary_performance"].isin(
                        ["correct", "correct_mlh"]
                    ),
                    "aap_correct": aap["primary_performance"].isin(
                        ["correct", "correct_mlh"]
                    ),
                }
            )
        )

    if not frames:
        raise ValueError(f"No episodes found for object {object_name!r}.")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _draw_directional_dumbbell_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    *,
    ctrl_col: str,
    aap_col: str,
    xlabel: str,
    title: str,
    unit: str,
    tie_tol: float = 1e-6,
    show_cluster_labels: bool = True,
    highlight_sym_fixed_regressions: bool = False,
    xlim: tuple[float, float] | None = None,
    xticks: list[float] | None = None,
) -> None:
    """Draw a paired directional dot-to-diamond dumbbell distribution panel."""
    gap = 6.0  # vertical gap between experiment-type clusters
    y_cursor = 0.0
    cluster_spans: list[tuple[str, float, float, pd.DataFrame]] = []

    present_clusters = [c for c in CLUSTER_ORDER if (df["cluster"] == c).any()]

    for cluster in present_clusters:
        sub = df[df["cluster"] == cluster].copy()
        delta = sub[aap_col] - sub[ctrl_col]
        sym_fixed = (
            (
                (delta > tie_tol)
                & sub["ctrl_sym"].astype(bool)
                & ~sub["aap_sym"].astype(bool)
            ).to_numpy(dtype=bool)
            if highlight_sym_fixed_regressions
            else np.zeros(len(sub), dtype=bool)
        )
        # Order within cluster: blue improvements -> ties -> purple sym-fixed -> pink
        cat_rank = np.where(
            delta < -tie_tol,
            0,
            np.where(sym_fixed, 2, np.where(delta > tie_tol, 3, 1)),
        )
        sub["_cat"] = cat_rank
        sub["_delta"] = delta
        sub["_sym_fixed"] = sym_fixed
        sub = sub.sort_values(
            ["_cat", "_delta", ctrl_col], ascending=[True, True, False]
        ).reset_index(drop=True)

        y_start = y_cursor
        n_c = len(sub)
        ys = y_start + np.arange(n_c, dtype=float)
        y_end = ys[-1]
        cluster_spans.append((cluster, y_start, y_end, sub))

        # Subtle shaded cluster band
        ax.axhspan(
            y_start - 1.5,
            y_end + 1.5,
            color=CLUSTER_BG.get(cluster, "#F8FAFC"),
            zorder=0,
        )

        c_vals = sub[ctrl_col].to_numpy(dtype=float)
        a_vals = sub[aap_col].to_numpy(dtype=float)
        deltas = a_vals - c_vals

        imp_mask = deltas < -tie_tol
        sym_fixed_mask = sub["_sym_fixed"].to_numpy(dtype=bool)
        reg_mask = (deltas > tie_tol) & ~sym_fixed_mask
        tie_mask = ~imp_mask & ~sym_fixed_mask & ~reg_mask

        # Connecting segments: ties -> pink regressions -> purple sym-fixed -> blue
        for yi, cv, av in zip(
            ys[tie_mask], c_vals[tie_mask], a_vals[tie_mask], strict=True
        ):
            ax.plot(
                [cv, av], [yi, yi], color=COLOR_TIE, linewidth=0.9, alpha=0.55, zorder=2
            )
        for yi, cv, av in zip(
            ys[reg_mask], c_vals[reg_mask], a_vals[reg_mask], strict=True
        ):
            ax.plot(
                [cv, av],
                [yi, yi],
                color=COLOR_REGRESS,
                linewidth=1.65,
                alpha=0.88,
                zorder=3,
            )
        for yi, cv, av in zip(
            ys[sym_fixed_mask],
            c_vals[sym_fixed_mask],
            a_vals[sym_fixed_mask],
            strict=True,
        ):
            ax.plot(
                [cv, av],
                [yi, yi],
                color=COLOR_SYM_FIXED,
                linewidth=1.85,
                alpha=0.92,
                zorder=4,
            )
        for yi, cv, av in zip(
            ys[imp_mask], c_vals[imp_mask], a_vals[imp_mask], strict=True
        ):
            ax.plot(
                [cv, av],
                [yi, yi],
                color=COLOR_IMPROVE,
                linewidth=1.65,
                alpha=0.90,
                zorder=4,
            )

        # Markers: Control = dot ('o'), AAP = diamond ('D')
        if tie_mask.any():
            ax.scatter(
                c_vals[tie_mask],
                ys[tie_mask],
                marker="o",
                s=22,
                color=COLOR_TIE,
                edgecolors="white",
                linewidths=0.4,
                alpha=0.8,
                zorder=5,
            )
            ax.scatter(
                a_vals[tie_mask],
                ys[tie_mask],
                marker="D",
                s=18,
                color=COLOR_TIE,
                edgecolors="white",
                linewidths=0.4,
                alpha=0.8,
                zorder=5,
            )

        for mask, aap_color, z_aap in (
            (reg_mask, COLOR_REGRESS, 7),
            (sym_fixed_mask, COLOR_SYM_FIXED, 8),
            (imp_mask, COLOR_IMPROVE, 7),
        ):
            if mask.any():
                ax.scatter(
                    c_vals[mask],
                    ys[mask],
                    marker="o",
                    s=28,
                    color=COLOR_CTRL_MARKER,
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=6,
                )
                ax.scatter(
                    a_vals[mask],
                    ys[mask],
                    marker="D",
                    s=30,
                    color=aap_color,
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=z_aap,
                )

        # Cluster mean reference lines
        c_mean = float(np.nanmean(c_vals))
        a_mean = float(np.nanmean(a_vals))
        ax.plot(
            [c_mean, c_mean],
            [y_start - 1.2, y_end + 1.2],
            color=COLOR_CTRL_MARKER,
            linestyle=":",
            linewidth=1.1,
            alpha=0.65,
            zorder=1,
        )
        ax.plot(
            [a_mean, a_mean],
            [y_start - 1.2, y_end + 1.2],
            color=COLOR_IMPROVE if a_mean <= c_mean else COLOR_REGRESS,
            linestyle="--",
            linewidth=1.2,
            alpha=0.75,
            zorder=1,
        )

        # Inline cluster summary badge on right side of the cluster band
        n_imp = int(imp_mask.sum())
        n_sf = int(sym_fixed_mask.sum())
        n_reg = int(reg_mask.sum())
        n_tie = int(tie_mask.sum())
        if highlight_sym_fixed_regressions:
            counts_line = f"▲{n_imp} better  ◆{n_sf} sym→F  ▼{n_reg} worse  ={n_tie}"
        else:
            counts_line = f"▲{n_imp} better  ▼{n_reg} worse  ={n_tie}"
        ax.text(
            0.985,
            (y_start + y_end) / 2.0,
            f"μ: {c_mean:.1f}{unit} → {a_mean:.1f}{unit}\n{counts_line}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.8,
            color="#1E293B",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "#CBD5E1",
                "alpha": 0.92,
                "linewidth": 0.8,
            },
            zorder=9,
        )

        y_cursor = y_end + gap + 1.0

    # Dividers between clusters
    for i in range(len(cluster_spans) - 1):
        mid_y = (cluster_spans[i][2] + cluster_spans[i + 1][1]) / 2.0
        ax.axhline(mid_y, color="#94A3B8", linestyle="-", linewidth=0.9, alpha=0.8)

    # Y-axis cluster labels
    y_ticks = [(s[1] + s[2]) / 2.0 for s in cluster_spans]
    ax.set_yticks(y_ticks)
    if show_cluster_labels:
        ax.set_yticklabels(
            [
                f"{name}\n({CLUSTER_SUBTITLES.get(name, '')})\nn={len(sub)}"
                for name, _, _, sub in cluster_spans
            ],
            fontsize=9.3,
            fontweight="bold",
        )
    else:
        ax.set_yticklabels([])

    if xlim is not None:
        ax.set_xlim(*xlim)
    else:
        max_x = float(np.nanmax([df[ctrl_col].max(), df[aap_col].max()]))
        ax.set_xlim(-max_x * 0.03, max_x * 1.38)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_ylim(-2.5, y_cursor - gap + 1.5)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=9.6, fontweight="bold")
    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)


def _draw_grouped_bar_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    *,
    ctrl_col: str,
    aap_col: str,
    ylabel: str,
    title: str,
    ylim: tuple[float, float],
    lower_is_better: bool,
) -> None:
    """Draw Control vs. AAP bar plot for All + each experiment-type cluster."""
    groups = ["All"] + [c for c in CLUSTER_ORDER if (df["cluster"] == c).any()]
    ctrl_rates: list[float] = []
    aap_rates: list[float] = []
    ctrl_counts: list[str] = []
    aap_counts: list[str] = []
    ns: list[int] = []

    for grp in groups:
        sub = df if grp == "All" else df[df["cluster"] == grp]
        n = len(sub)
        c_cnt = int(sub[ctrl_col].sum())
        a_cnt = int(sub[aap_col].sum())
        ctrl_rates.append(100.0 * c_cnt / n)
        aap_rates.append(100.0 * a_cnt / n)
        ctrl_counts.append(f"{c_cnt}/{n}")
        aap_counts.append(f"{a_cnt}/{n}")
        ns.append(n)

    x = np.arange(len(groups)) * 1.15
    w = 0.42
    ax.bar(
        x - w / 2,
        ctrl_rates,
        width=w * 0.92,
        color=COLOR_CTRL_BAR,
        alpha=0.90,
        edgecolor="white",
        label="Control (Offspring Only)",
        zorder=3,
    )
    ax.bar(
        x + w / 2,
        aap_rates,
        width=w * 0.92,
        color=COLOR_AAP_BAR,
        alpha=0.90,
        edgecolor="white",
        label="AAP (Absent Attended Percepts)",
        zorder=3,
    )

    for xi, cr, ar, cc, ac in zip(
        x, ctrl_rates, aap_rates, ctrl_counts, aap_counts, strict=True
    ):
        ax.annotate(
            f"{cr:.1f}%\n({cc})",
            xy=(xi - w / 2, cr),
            xytext=(-3, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#334155",
        )
        ax.annotate(
            f"{ar:.1f}%\n({ac})",
            xy=(xi + w / 2, ar),
            xytext=(3, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#1E3A8A",
        )
        delta = ar - cr
        if abs(delta) > 1e-9:
            improved = (delta < 0) if lower_is_better else (delta > 0)
            col = COLOR_IMPROVE if improved else COLOR_REGRESS
            y_top = max(cr, ar) + (ylim[1] - ylim[0]) * 0.14
            ax.text(
                xi,
                y_top,
                f"Δ {delta:+.1f} pp",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=col,
            )

    ax.axvline(0.5 * 1.15, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{g}\n(n={n})" for g, n in zip(groups, ns, strict=True)],
        fontsize=8.6,
        fontweight="bold",
    )
    ax.set_ylabel(ylabel, fontsize=9.3, fontweight="bold")
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)


# ---------------------------------------------------------------------------
# Main figure builder
# ---------------------------------------------------------------------------


def build_mug_rse40_figure(
    df: pd.DataFrame,
    output_path: Path,
    *,
    object_name: str = "mug",
) -> Path:
    """Create the combined 3-panel mug rse=40 figure and save to ``output_path``.

    Returns:
        Path to saved PNG figure.
    """
    n_benchmarks = df["benchmark"].nunique()
    n_eps = len(df)

    fig = plt.figure(figsize=(20.0, 10.8), dpi=200)
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.35, 1.38, 1.05],
        wspace=0.18,
    )

    ax_rot = fig.add_subplot(gs[0, 0])
    ax_steps = fig.add_subplot(gs[0, 1])
    ax_fp = fig.add_subplot(gs[0, 2])

    _draw_directional_dumbbell_panel(
        ax_rot,
        df,
        ctrl_col="ctrl_mlh_rot",
        aap_col="aap_mlh_rot",
        xlabel="MLH Rotation Error (°)  —  ↓ lower is better",
        title="A. Paired MLH Rotation Error Distribution",
        unit="°",
        tie_tol=1e-4,
        show_cluster_labels=True,
        xlim=(-5.0, 232.0),
        xticks=[0, 30, 60, 90, 120, 150, 180],
    )

    _draw_directional_dumbbell_panel(
        ax_steps,
        df,
        ctrl_col="ctrl_steps",
        aap_col="aap_steps",
        xlabel="Matching Steps to Convergence  —  ↓ lower is better",
        title="B. Paired Matching Steps Distribution",
        unit="",
        tie_tol=1e-6,
        show_cluster_labels=False,
        highlight_sym_fixed_regressions=True,
    )

    max_fp = max(
        100.0 * df.groupby("cluster")["ctrl_sym"].mean().max(),
        100.0 * df.groupby("cluster")["aap_sym"].mean().max(),
    )
    _draw_grouped_bar_panel(
        ax_fp,
        df,
        ctrl_col="ctrl_sym",
        aap_col="aap_sym",
        ylabel="False Symmetry Rate (%)  —  ↓ lower is better",
        title="C. False Symmetry Rate (FP)",
        ylim=(0.0, max(45.0, max_fp + 14.0)),
        lower_is_better=True,
    )
    ax_fp.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)

    # Shared bottom legend for directional dumbbell panels
    legend_handles = [
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markerfacecolor=COLOR_CTRL_MARKER,
            markeredgecolor="white",
            markersize=7.5,
            label="Control (Offspring Only)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_IMPROVE,
            marker="D",
            markerfacecolor=COLOR_IMPROVE,
            markeredgecolor="white",
            markersize=6.8,
            linewidth=2.0,
            label="AAP Improves (Blue)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_SYM_FIXED,
            marker="D",
            markerfacecolor=COLOR_SYM_FIXED,
            markeredgecolor="white",
            markersize=6.8,
            linewidth=2.0,
            label="AAP Steps ↑, False Sym Fixed (Purple)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_REGRESS,
            marker="D",
            markerfacecolor=COLOR_REGRESS,
            markeredgecolor="white",
            markersize=6.8,
            linewidth=2.0,
            label="AAP Regresses (Pink)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_TIE,
            marker="o",
            markersize=5.5,
            linewidth=1.2,
            label="No Change (Tie)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_CTRL_MARKER,
            linestyle=":",
            linewidth=1.3,
            label="Cluster Mean (Control)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_IMPROVE,
            linestyle="--",
            linewidth=1.3,
            label="Cluster Mean (AAP)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        bbox_to_anchor=(0.45, 0.012),
    )

    fig.suptitle(
        f"{object_name.capitalize()} Evaluation Under required_symmetry_evidence = 40 "
        f"({n_eps} Paired Episodes Across {n_benchmarks} Core YCB Benchmarks)\n"
        "Control (●) vs. Absent Attended Percepts / AAP (◆)  —  "
        "Blue = AAP Improves, Purple = Steps ↑ & False Sym Fixed, Pink = AAP Regresses",
        fontsize=13.2,
        fontweight="bold",
        y=0.978,
    )
    fig.subplots_adjust(top=0.89, bottom=0.11, left=0.095, right=0.98)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing paired <exp>/eval_stats.csv and "
        "<exp><control-suffix>/eval_stats.csv folders.",
    )
    parser.add_argument(
        "--control-suffix",
        type=str,
        default="_no_absent_attended_percept",
        help="Folder suffix distinguishing control runs from AAP runs.",
    )
    parser.add_argument(
        "--object-name",
        type=str,
        default="mug",
        help="Target object name to filter on (default: mug).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the figure and paired episode CSV are saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_paired_object_episodes(
        args.results_dir,
        object_name=args.object_name,
        control_suffix=args.control_suffix,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig_path = build_mug_rse40_figure(
        df,
        args.output_dir / f"{args.object_name}_rse40_aap_vs_control.png",
        object_name=args.object_name,
    )
    csv_path = args.output_dir / f"{args.object_name}_rse40_paired_episodes.csv"
    df.to_csv(csv_path, index=False)

    print(
        f"Loaded {len(df)} paired {args.object_name!r} episodes across "
        f"{df['benchmark'].nunique()} benchmarks."
    )
    for grp in ["All"] + [c for c in CLUSTER_ORDER if (df["cluster"] == c).any()]:
        sub = df if grp == "All" else df[df["cluster"] == grp]
        print(
            f"  {grp:10s} (n={len(sub):3d}) | "
            f"MLH rot: {sub['ctrl_mlh_rot'].mean():5.2f}° -> "
            f"{sub['aap_mlh_rot'].mean():5.2f}° | "
            f"Steps: {sub['ctrl_steps'].mean():5.1f} -> "
            f"{sub['aap_steps'].mean():5.1f} | "
            f"False Sym: {100 * sub['ctrl_sym'].mean():5.1f}% -> "
            f"{100 * sub['aap_sym'].mean():5.1f}% | "
            f"Acc: {100 * sub['ctrl_correct'].mean():5.1f}% -> "
            f"{100 * sub['aap_correct'].mean():5.1f}%"
        )
    print(f"\nSaved figure: {fig_path}")
    print(f"Saved paired episodes CSV: {csv_path}")


if __name__ == "__main__":
    main()
