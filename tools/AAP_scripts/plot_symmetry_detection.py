# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
r"""Reusable analysis and plotting script for symmetry detection (FP & FN).

Compares false symmetry declarations (False Positives: symmetry declared on
asymmetric objects) and missed symmetry declarations (False Negatives:
symmetry not declared on symmetric objects) between two experimental
conditions — by default Absent Attended Percepts (AAO) vs. the offspring-only
control (``*_no_absent_attended_percept``) — using per-episode basic CSV logs
(``eval_stats.csv``) and a ground-truth object symmetry lookup table.

Generates three figures and three CSV summary tables in ``--output-dir``:
  - ``01_overall_and_suite_fp_fn.png``: Overall pooled FPR/FNR, paired episode
    transitions (eliminated vs. newly introduced FPs/FNs with McNemar test),
    and suite-level breakdown (YCB-10 Distinct, YCB-10 Similar, YCB-77).
  - ``02_per_benchmark_fp_fn_comparison.png``: Per-benchmark FPR & FNR levels
    and signed deltas (AAO - Control) across all matched benchmarks.
  - ``03_per_object_fp_fn_deltas.png``: Per-object FP/FN changes (AAO - Control)
    and highest-error objects across both conditions.
  - ``per_benchmark_symmetry_summary.csv``
  - ``suite_symmetry_summary.csv``
  - ``per_object_symmetry_summary.csv``

Usage:
    .venv/bin/python tools/AAP_scripts/plot_symmetry_detection.py \
        --results-dir ~/tbp/results/monty/projects/monty_runs/aao_symmetry_benchmarks \
        --symmetry-file tools/AAP_scripts/ycb_object_symmetry.yaml \
        --output-dir ../results/AAP_analysis/script_outputs/symmetry_detection_analysis
"""

from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

# ---------------------------------------------------------------------------
# Styling & constants
# ---------------------------------------------------------------------------

DEFAULT_SYMMETRY_FILE = Path(__file__).resolve().parent / "ycb_object_symmetry.yaml"
DEFAULT_RESULTS_DIR = Path(
    "/Users/nleadholm/tbp/results/monty/projects/monty_runs/aao_symmetry_benchmarks"
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "results"
    / "AAP_analysis"
    / "script_outputs"
    / "symmetry_detection_analysis"
)

SUITE_ORDER = ["YCB-10 Distinct", "YCB-10 Similar", "YCB-77", "Other"]
SUITE_COLORS = {
    "YCB-10 Distinct": "#2A9D8F",
    "YCB-10 Similar": "#E63946",
    "YCB-77": "#1D3557",
    "Other": "#6C757D",
}

COLOR_CTRL = "#457B9D"  # steel blue (Control / Offspring only)
COLOR_AAO = "#2A9D8F"  # teal (AAO)
COLOR_BETTER = "#2A9D8F"  # green/teal (fewer errors: delta < 0)
COLOR_WORSE = "#E63946"  # crimson red (more errors: delta > 0)
COLOR_NEUTRAL = "#8D99AE"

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
# Loading & categorization helpers
# ---------------------------------------------------------------------------


def load_symmetry_map(path: Path) -> dict[str, bool]:
    """Load object-to-symmetry boolean mapping from YAML or JSON.

    Args:
        path: Path to a ``.yaml``/``.yml`` or ``.json`` file mapping object
            name strings to booleans.

    Returns:
        Dictionary mapping object names to ``bool``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        TypeError: If the file does not contain a mapping of strings to bools.
    """
    if not path.exists():
        raise FileNotFoundError(f"Symmetry file not found: {path}")
    text = path.read_text()
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected a key-value mapping in {path}, got {type(raw)}")
    return {str(k): bool(v) for k, v in raw.items()}


def categorize_benchmark(name: str) -> str:
    """Assign a benchmark experiment name to a high-level YCB suite.

    Returns:
        Suite label string.
    """
    if "77obj" in name:
        return "YCB-77"
    if "10simobj" in name:
        return "YCB-10 Similar"
    if "10distinctobj" in name:
        return "YCB-10 Distinct"
    return "Other"


def short_benchmark_label(name: str) -> str:
    """Format a compact, readable benchmark label for plot axes.

    Returns:
        Abbreviated benchmark label.
    """
    s = name
    replacements = [
        ("base_config_", "base_"),
        ("randomrot_rawnoise_", "rr_rawnoise_"),
        ("randrot_noise_", "rr_noise_"),
        ("randrot_", "rr_"),
        ("10distinctobj", "10dist"),
        ("10simobj", "10sim"),
        ("_surf_agent", "_surf"),
        ("_dist_agent", "_dist"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def discover_paired_benchmarks(
    results_dir: Path | None,
    *,
    aao_dir: Path | None = None,
    control_dir: Path | None = None,
    control_suffix: str = "_no_absent_attended_percept",
    experiments_filter: list[str] | None = None,
) -> list[tuple[str, Path, Path]]:
    """Discover matched ``(benchmark_name, aao_csv, control_csv)`` pairs.

    Supports either a single ``results_dir`` containing paired subdirectories
    (``<exp>/eval_stats.csv`` and ``<exp><control_suffix>/eval_stats.csv``), or
    two separate condition directories ``aao_dir`` and ``control_dir``.

    Returns:
        Sorted list of ``(benchmark_name, aao_csv_path, control_csv_path)``.

    Raises:
        FileNotFoundError: If no paired benchmarks are found.
    """
    pairs: list[tuple[str, Path, Path]] = []

    if aao_dir is not None and control_dir is not None:
        aao_runs = {
            d.name: d / "eval_stats.csv"
            for d in aao_dir.iterdir()
            if d.is_dir() and (d / "eval_stats.csv").exists()
        }
        for name, aao_csv in aao_runs.items():
            for cand in (name, f"{name}{control_suffix}"):
                ctrl_csv = control_dir / cand / "eval_stats.csv"
                if ctrl_csv.exists():
                    pairs.append((name, aao_csv, ctrl_csv))
                    break
    else:
        if results_dir is None or not results_dir.exists():
            raise FileNotFoundError(f"Results directory not found: {results_dir}")
        for d in results_dir.iterdir():
            if not d.is_dir() or d.name.endswith(control_suffix):
                continue
            aao_csv = d / "eval_stats.csv"
            ctrl_csv = results_dir / f"{d.name}{control_suffix}" / "eval_stats.csv"
            if aao_csv.exists() and ctrl_csv.exists():
                pairs.append((d.name, aao_csv, ctrl_csv))

    if experiments_filter:
        pairs = [
            p
            for p in pairs
            if any(fnmatch.fnmatch(p[0], pat) for pat in experiments_filter)
        ]

    suite_rank = {s: i for i, s in enumerate(SUITE_ORDER)}
    pairs.sort(key=lambda p: (suite_rank[categorize_benchmark(p[0])], p[0]))

    if not pairs:
        raise FileNotFoundError(
            "No paired benchmark CSVs found matching the given directory/filters."
        )
    return pairs


def _to_bool_series(series: pd.Series) -> pd.Series:
    """Robustly coerce a CSV column of booleans/strings/ints to boolean.

    Returns:
        Boolean pandas Series.
    """
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})


def load_paired_episodes(
    pairs: list[tuple[str, Path, Path]],
    sym_map: dict[str, bool],
    *,
    episode_filter: str = "all",
) -> pd.DataFrame:
    """Load and pair per-episode symmetry outcomes across all matched benchmarks.

    Args:
        pairs: List of ``(benchmark_name, aao_csv, control_csv)``.
        sym_map: Ground-truth mapping from ``primary_target_object`` to ``bool``.
        episode_filter: Which episodes to include:
            - ``"all"``: every episode (default).
            - ``"converged"``: episodes where both conditions converged without
              timing out (``primary_performance`` in ``{"correct", "confused"}``).
            - ``"correct"``: episodes where both conditions recognized the
              object (``{"correct", "correct_mlh"}``).

    Returns:
        DataFrame with one row per paired episode across all benchmarks.

    Raises:
        ValueError: If objects are missing from ``sym_map`` or CSV lengths differ.
    """
    frames: list[pd.DataFrame] = []
    for bench, aao_csv, ctrl_csv in pairs:
        aao = pd.read_csv(aao_csv)
        ctrl = pd.read_csv(ctrl_csv)
        if len(aao) != len(ctrl):
            raise ValueError(
                f"Episode count mismatch for {bench}: "
                f"AAO={len(aao)} vs Control={len(ctrl)}"
            )

        # Verify 1-to-1 alignment; if reordered, align by (object, seed, rotation)
        align_cols = [
            c
            for c in (
                "primary_target_object",
                "episode_seed",
                "primary_target_rotation_euler",
            )
            if c in aao.columns and c in ctrl.columns
        ]
        if align_cols and not all(
            (aao[c].astype(str) == ctrl[c].astype(str)).all() for c in align_cols
        ):
            aao = aao.sort_values(align_cols).reset_index(drop=True)
            ctrl = ctrl.sort_values(align_cols).reset_index(drop=True)

        missing = set(aao["primary_target_object"].unique()) - set(sym_map.keys())
        if missing:
            raise ValueError(
                f"Objects in {bench} missing from symmetry file: {sorted(missing)}"
            )

        paired = pd.DataFrame(
            {
                "benchmark": bench,
                "suite": categorize_benchmark(bench),
                "episode_idx": np.arange(len(aao)),
                "target_object": aao["primary_target_object"].astype(str),
                "gt_symmetric": aao["primary_target_object"].map(sym_map).astype(bool),
                "ctrl_sym": _to_bool_series(ctrl["symmetry_detected"]),
                "aao_sym": _to_bool_series(aao["symmetry_detected"]),
                "ctrl_perf": ctrl["primary_performance"].astype(str),
                "aao_perf": aao["primary_performance"].astype(str),
                "ctrl_steps": pd.to_numeric(
                    ctrl["monty_matching_steps"], errors="coerce"
                ),
                "aao_steps": pd.to_numeric(
                    aao["monty_matching_steps"], errors="coerce"
                ),
                "ctrl_rot_err": pd.to_numeric(ctrl["rotation_error"], errors="coerce"),
                "aao_rot_err": pd.to_numeric(aao["rotation_error"], errors="coerce"),
                "ctrl_rot_err_mlh": pd.to_numeric(
                    ctrl.get("rotation_error_mlh", np.nan), errors="coerce"
                ),
                "aao_rot_err_mlh": pd.to_numeric(
                    aao.get("rotation_error_mlh", np.nan), errors="coerce"
                ),
            }
        )

        if episode_filter == "converged":
            valid_states = {"correct", "confused"}
            paired = paired[
                paired["ctrl_perf"].isin(valid_states)
                & paired["aao_perf"].isin(valid_states)
            ]
        elif episode_filter == "correct":
            valid_states = {"correct", "correct_mlh"}
            paired = paired[
                paired["ctrl_perf"].isin(valid_states)
                & paired["aao_perf"].isin(valid_states)
            ]

        frames.append(paired)

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def compute_symmetry_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute confusion-matrix, rate, delta, and paired McNemar metrics.

    Returns:
        Dictionary of FP/FN counts, FPR/FNR rates (%), signed deltas
        (AAO - Control), and paired episode transition counts/p-values.
    """
    gt = df["gt_symmetric"].to_numpy(dtype=bool)
    c_pred = df["ctrl_sym"].to_numpy(dtype=bool)
    a_pred = df["aao_sym"].to_numpy(dtype=bool)

    n_total = len(df)
    asym = ~gt
    sym = gt
    n_asym = int(asym.sum())
    n_sym = int(sym.sum())

    ctrl_fp = int((asym & c_pred).sum())
    ctrl_tn = int((asym & ~c_pred).sum())
    ctrl_fn = int((sym & ~c_pred).sum())
    ctrl_tp = int((sym & c_pred).sum())

    aao_fp = int((asym & a_pred).sum())
    aao_tn = int((asym & ~a_pred).sum())
    aao_fn = int((sym & ~a_pred).sum())
    aao_tp = int((sym & a_pred).sum())

    ctrl_fpr = (100.0 * ctrl_fp / n_asym) if n_asym > 0 else np.nan
    aao_fpr = (100.0 * aao_fp / n_asym) if n_asym > 0 else np.nan
    ctrl_fnr = (100.0 * ctrl_fn / n_sym) if n_sym > 0 else np.nan
    aao_fnr = (100.0 * aao_fn / n_sym) if n_sym > 0 else np.nan

    # Paired episode transitions (Control -> AAO)
    fp_eliminated = int((asym & c_pred & ~a_pred).sum())
    fp_introduced = int((asym & ~c_pred & a_pred).sum())
    fp_discordant = fp_eliminated + fp_introduced
    fp_mcnemar_p = (
        float(binomtest(fp_eliminated, fp_discordant, 0.5).pvalue)
        if fp_discordant > 0
        else 1.0
    )

    fn_eliminated = int((sym & ~c_pred & a_pred).sum())
    fn_introduced = int((sym & c_pred & ~a_pred).sum())
    fn_discordant = fn_eliminated + fn_introduced
    fn_mcnemar_p = (
        float(binomtest(fn_eliminated, fn_discordant, 0.5).pvalue)
        if fn_discordant > 0
        else 1.0
    )

    ctrl_acc = 100.0 * df["ctrl_perf"].isin(["correct", "correct_mlh"]).mean()
    aao_acc = 100.0 * df["aao_perf"].isin(["correct", "correct_mlh"]).mean()

    return {
        "n_episodes": n_total,
        "n_asym": n_asym,
        "n_sym": n_sym,
        "ctrl_fp": ctrl_fp,
        "ctrl_tn": ctrl_tn,
        "ctrl_fn": ctrl_fn,
        "ctrl_tp": ctrl_tp,
        "aao_fp": aao_fp,
        "aao_tn": aao_tn,
        "aao_fn": aao_fn,
        "aao_tp": aao_tp,
        "ctrl_fpr_pct": ctrl_fpr,
        "aao_fpr_pct": aao_fpr,
        "delta_fpr_pp": aao_fpr - ctrl_fpr,
        "delta_fp": aao_fp - ctrl_fp,
        "ctrl_fnr_pct": ctrl_fnr,
        "aao_fnr_pct": aao_fnr,
        "delta_fnr_pp": aao_fnr - ctrl_fnr,
        "delta_fn": aao_fn - ctrl_fn,
        "fp_eliminated": fp_eliminated,
        "fp_introduced": fp_introduced,
        "fp_mcnemar_p": fp_mcnemar_p,
        "fn_eliminated": fn_eliminated,
        "fn_introduced": fn_introduced,
        "fn_mcnemar_p": fn_mcnemar_p,
        "ctrl_acc_pct": float(ctrl_acc),
        "aao_acc_pct": float(aao_acc),
        "delta_acc_pp": float(aao_acc - ctrl_acc),
    }


def build_summary_tables(
    episodes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build per-benchmark, suite-level, and per-object summary DataFrames.

    Returns:
        Tuple of ``(bench_df, suite_df, obj_df)``.
    """
    bench_rows = []
    for bench, gdf in episodes.groupby("benchmark", sort=False):
        rec = {
            "benchmark": bench,
            "suite": str(gdf["suite"].iloc[0]),
            **compute_symmetry_metrics(gdf),
        }
        bench_rows.append(rec)
    bench_df = pd.DataFrame(bench_rows)

    suite_rows = [{"group": "All Benchmarks", **compute_symmetry_metrics(episodes)}]
    for suite in SUITE_ORDER:
        sdf = episodes[episodes["suite"] == suite]
        if not sdf.empty:
            suite_rows.append({"group": suite, **compute_symmetry_metrics(sdf)})
    suite_df = pd.DataFrame(suite_rows)

    obj_rows = []
    for obj, odf in episodes.groupby("target_object", sort=True):
        gt_sym = bool(odf["gt_symmetric"].iloc[0])
        m = compute_symmetry_metrics(odf)
        obj_rows.append(
            {
                "target_object": obj,
                "gt_symmetric": gt_sym,
                **m,
            }
        )
    obj_df = pd.DataFrame(obj_rows)

    return bench_df, suite_df, obj_df


# ---------------------------------------------------------------------------
# Plot 1: Overall Pooled, Paired Episode Transitions, and Suite Breakdown
# ---------------------------------------------------------------------------


def plot_overall_and_suite(
    suite_df: pd.DataFrame,
    n_benchmarks: int,
    output_dir: Path,
    *,
    aao_label: str,
    ctrl_label: str,
    episode_filter: str,
) -> Path:
    """Plot overall FPR/FNR, paired transitions, and suite-level breakdown.

    Returns:
        Path to saved figure.
    """
    overall = suite_df.loc[suite_df["group"] == "All Benchmarks"].iloc[0]
    suites_only = suite_df.loc[suite_df["group"] != "All Benchmarks"].reset_index(
        drop=True
    )

    fig = plt.figure(figsize=(18.5, 10.2), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.38, wspace=0.25)

    # --- Panel A: Overall Pooled FPR & FNR ---
    ax_a = fig.add_subplot(gs[0, 0])
    metrics_x = np.array([0, 1])
    w = 0.34
    ctrl_vals = [overall["ctrl_fpr_pct"], overall["ctrl_fnr_pct"]]
    aao_vals = [overall["aao_fpr_pct"], overall["aao_fnr_pct"]]
    ctrl_counts = [
        f"{int(overall['ctrl_fp'])}/{int(overall['n_asym'])}",
        f"{int(overall['ctrl_fn'])}/{int(overall['n_sym'])}",
    ]
    aao_counts = [
        f"{int(overall['aao_fp'])}/{int(overall['n_asym'])}",
        f"{int(overall['aao_fn'])}/{int(overall['n_sym'])}",
    ]
    deltas_pp = [overall["delta_fpr_pp"], overall["delta_fnr_pp"]]
    deltas_cnt = [int(overall["delta_fp"]), int(overall["delta_fn"])]

    ax_a.bar(
        metrics_x - w / 2,
        ctrl_vals,
        width=w,
        color=COLOR_CTRL,
        alpha=0.90,
        edgecolor="white",
        label=ctrl_label,
        zorder=3,
    )
    ax_a.bar(
        metrics_x + w / 2,
        aao_vals,
        width=w,
        color=COLOR_AAO,
        alpha=0.90,
        edgecolor="white",
        label=aao_label,
        zorder=3,
    )

    for idx in range(2):
        ax_a.annotate(
            f"{ctrl_vals[idx]:.2f}%\n({ctrl_counts[idx]})",
            xy=(metrics_x[idx] - w / 2, ctrl_vals[idx]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#222222",
        )
        ax_a.annotate(
            f"{aao_vals[idx]:.2f}%\n({aao_counts[idx]})",
            xy=(metrics_x[idx] + w / 2, aao_vals[idx]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#111111",
        )
        d_pp = deltas_pp[idx]
        d_c = deltas_cnt[idx]
        badge_col = (
            COLOR_BETTER
            if d_pp < -1e-9
            else (COLOR_WORSE if d_pp > 1e-9 else COLOR_NEUTRAL)
        )
        y_top = max(ctrl_vals[idx], aao_vals[idx]) + 11.0
        ax_a.text(
            metrics_x[idx],
            y_top,
            f"Δ = {d_pp:+.2f} pp  ({d_c:+d} eps)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=badge_col,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": badge_col,
                "linewidth": 1.1,
            },
        )

    ax_a.set_xticks(metrics_x)
    ax_a.set_xticklabels(
        [
            "False Symmetry Rate (FPR)\n"
            f"Asymmetric Objects (n={int(overall['n_asym'])})",
            "Missed Symmetry Rate (FNR)\n"
            f"Symmetric Objects (n={int(overall['n_sym'])})",
        ],
        fontsize=9.3,
        fontweight="bold",
    )
    ax_a.set_ylabel("Error Rate (%)  —  ↓ lower is better", fontsize=9.6)
    ax_a.set_ylim(0, max(ctrl_vals + aao_vals) + 22.0)
    ax_a.set_title(
        "A. Overall Pooled Symmetry Error Rates "
        f"({int(overall['n_episodes'])} Paired Episodes)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_a.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)

    # --- Panel B: Paired Episode Transitions (Control -> AAO) ---
    ax_b = fig.add_subplot(gs[0, 1])
    y_pos = np.array([1, 0])
    eliminated = np.array(
        [-int(overall["fp_eliminated"]), -int(overall["fn_eliminated"])]
    )
    introduced = np.array(
        [int(overall["fp_introduced"]), int(overall["fn_introduced"])]
    )
    net_vals = np.array([int(overall["delta_fp"]), int(overall["delta_fn"])])
    p_vals = [float(overall["fp_mcnemar_p"]), float(overall["fn_mcnemar_p"])]

    ax_b.barh(
        y_pos,
        eliminated,
        height=0.46,
        color=COLOR_BETTER,
        alpha=0.88,
        edgecolor="white",
        label="Eliminated by AAO (improved)",
        zorder=3,
    )
    ax_b.barh(
        y_pos,
        introduced,
        height=0.46,
        color=COLOR_WORSE,
        alpha=0.85,
        edgecolor="white",
        label="Newly introduced by AAO (regressed)",
        zorder=3,
    )
    ax_b.axvline(0, color="#222222", linewidth=1.2, zorder=4)

    max_flip = max(int(abs(eliminated).max()), int(abs(introduced).max()), 5)
    ax_b.set_xlim(-max_flip * 1.48, max_flip * 1.48)

    for idx, yp in enumerate(y_pos):
        ax_b.annotate(
            f"{int(eliminated[idx])} fixed",
            xy=(eliminated[idx], yp),
            xytext=(-6, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#1B6E63",
        )
        ax_b.annotate(
            f"+{int(introduced[idx])} added",
            xy=(introduced[idx], yp),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#B32430",
        )
        net_col = (
            COLOR_BETTER
            if net_vals[idx] < 0
            else (COLOR_WORSE if net_vals[idx] > 0 else COLOR_NEUTRAL)
        )
        p_str = f"p={p_vals[idx]:.3f}" if p_vals[idx] >= 0.001 else "p<0.001"
        ax_b.text(
            0.0,
            yp + 0.31,
            f"Net: {net_vals[idx]:+d} eps  (McNemar {p_str})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=net_col,
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(
        [
            "False Positives (FP)\n(Asymmetric Objects)",
            "False Negatives (FN)\n(Symmetric Objects)",
        ],
        fontsize=9.3,
        fontweight="bold",
    )
    ax_b.set_ylim(-0.55, 1.65)
    ax_b.set_xlabel(
        "Paired Episode Flips (← fewer errors | more errors →)", fontsize=9.5
    )
    ax_b.set_title(
        "B. Paired Episode Transitions (Control → AAO on Identical Episodes)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_b.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.6)

    # --- Panel C: FPR by Benchmark Suite ---
    ax_c = fig.add_subplot(gs[1, 0])
    sx = np.arange(len(suites_only))
    w_s = 0.34
    ax_c.bar(
        sx - w_s / 2,
        suites_only["ctrl_fpr_pct"],
        width=w_s,
        color=COLOR_CTRL,
        alpha=0.90,
        edgecolor="white",
        label=ctrl_label,
        zorder=3,
    )
    ax_c.bar(
        sx + w_s / 2,
        suites_only["aao_fpr_pct"],
        width=w_s,
        color=COLOR_AAO,
        alpha=0.90,
        edgecolor="white",
        label=aao_label,
        zorder=3,
    )
    for i, row in suites_only.iterrows():
        ax_c.annotate(
            f"{row['ctrl_fpr_pct']:.1f}%",
            xy=(i - w_s / 2, row["ctrl_fpr_pct"]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.3,
        )
        ax_c.annotate(
            f"{row['aao_fpr_pct']:.1f}%",
            xy=(i + w_s / 2, row["aao_fpr_pct"]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
        d = float(row["delta_fpr_pp"])
        dc = int(row["delta_fp"])
        col = (
            COLOR_BETTER if d < -1e-9 else (COLOR_WORSE if d > 1e-9 else COLOR_NEUTRAL)
        )
        y_top = max(float(row["ctrl_fpr_pct"]), float(row["aao_fpr_pct"])) + 6.5
        ax_c.text(
            i,
            y_top,
            f"Δ {d:+.2f} pp ({dc:+d})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )
    ax_c.set_xticks(sx)
    ax_c.set_xticklabels(
        [
            f"{r['group']}\n(n_asym={int(r['n_asym'])})"
            for _, r in suites_only.iterrows()
        ],
        fontsize=9.2,
        fontweight="bold",
    )
    ax_c.set_ylabel("False Positive Rate (%)  —  ↓ lower is better", fontsize=9.5)
    ax_c.set_ylim(
        0,
        max(
            float(suites_only["ctrl_fpr_pct"].max()),
            float(suites_only["aao_fpr_pct"].max()),
        )
        + 16.0,
    )
    ax_c.set_title(
        "C. False Symmetry Declarations (FPR) by Benchmark Suite",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_c.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # --- Panel D: FNR by Benchmark Suite ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.bar(
        sx - w_s / 2,
        suites_only["ctrl_fnr_pct"],
        width=w_s,
        color=COLOR_CTRL,
        alpha=0.90,
        edgecolor="white",
        label=ctrl_label,
        zorder=3,
    )
    ax_d.bar(
        sx + w_s / 2,
        suites_only["aao_fnr_pct"],
        width=w_s,
        color=COLOR_AAO,
        alpha=0.90,
        edgecolor="white",
        label=aao_label,
        zorder=3,
    )
    for i, row in suites_only.iterrows():
        ax_d.annotate(
            f"{row['ctrl_fnr_pct']:.1f}%",
            xy=(i - w_s / 2, row["ctrl_fnr_pct"]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.3,
        )
        ax_d.annotate(
            f"{row['aao_fnr_pct']:.1f}%",
            xy=(i + w_s / 2, row["aao_fnr_pct"]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
        d = float(row["delta_fnr_pp"])
        dc = int(row["delta_fn"])
        col = (
            COLOR_BETTER if d < -1e-9 else (COLOR_WORSE if d > 1e-9 else COLOR_NEUTRAL)
        )
        y_top = max(float(row["ctrl_fnr_pct"]), float(row["aao_fnr_pct"])) + 5.5
        ax_d.text(
            i,
            y_top,
            f"Δ {d:+.2f} pp ({dc:+d})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )
    ax_d.set_xticks(sx)
    ax_d.set_xticklabels(
        [f"{r['group']}\n(n_sym={int(r['n_sym'])})" for _, r in suites_only.iterrows()],
        fontsize=9.2,
        fontweight="bold",
    )
    ax_d.set_ylabel("False Negative Rate (%)  —  ↓ lower is better", fontsize=9.5)
    ax_d.set_ylim(
        0,
        max(
            float(suites_only["ctrl_fnr_pct"].max()),
            float(suites_only["aao_fnr_pct"].max()),
        )
        + 15.0,
    )
    ax_d.set_title(
        "D. Missed Symmetry Declarations (FNR) by Benchmark Suite",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_d.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    filter_note = (
        "" if episode_filter == "all" else f"  [Episode filter: {episode_filter}]"
    )
    fig.suptitle(
        "Impact of Absent Attended Percepts (AAO) on Symmetry Detection Across "
        f"{n_benchmarks} Core YCB Benchmarks\n"
        f"{aao_label} vs. {ctrl_label}{filter_note}",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.89, bottom=0.07, left=0.06, right=0.97)
    out = output_dir / "01_overall_and_suite_fp_fn.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Plot 2: Per-Benchmark FPR & FNR Levels and Deltas
# ---------------------------------------------------------------------------


def plot_per_benchmark_comparison(
    bench_df: pd.DataFrame,
    output_dir: Path,
    *,
    aao_label: str,
    ctrl_label: str,
) -> Path:
    """Plot per-benchmark FPR/FNR rates and signed deltas (AAO - Control).

    Returns:
        Path to saved figure.
    """
    n_b = len(bench_df)
    y = np.arange(n_b)
    labels = [short_benchmark_label(b) for b in bench_df["benchmark"]]
    suites = bench_df["suite"].tolist()

    fig_h = max(7.8, 0.52 * n_b + 2.4)
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(21.5, fig_h),
        dpi=200,
        gridspec_kw={"width_ratios": [1.35, 1.0, 1.35, 1.0]},
        sharey=True,
    )

    h = 0.36

    # --- Col 0: FPR levels ---
    ax = axes[0]
    ax.barh(
        y - h / 2,
        bench_df["ctrl_fpr_pct"],
        height=h,
        color=COLOR_CTRL,
        alpha=0.88,
        edgecolor="white",
        label=ctrl_label,
        zorder=3,
    )
    ax.barh(
        y + h / 2,
        bench_df["aao_fpr_pct"],
        height=h,
        color=COLOR_AAO,
        alpha=0.90,
        edgecolor="white",
        label=aao_label,
        zorder=3,
    )
    ax.set_xlim(
        0,
        min(108.0, float(bench_df[["ctrl_fpr_pct", "aao_fpr_pct"]].max().max()) + 14.0),
    )
    ax.set_xlabel("FPR (%)  —  ↓ lower is better", fontsize=9.3)
    ax.set_title(
        "False Symmetry Rate (FPR)\nControl vs. AAO",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    # --- Col 1: Delta FPR ---
    ax = axes[1]
    d_fpr = bench_df["delta_fpr_pp"].to_numpy()
    d_fp = bench_df["delta_fp"].to_numpy()
    cols = [
        COLOR_BETTER if v < -1e-9 else (COLOR_WORSE if v > 1e-9 else COLOR_NEUTRAL)
        for v in d_fpr
    ]
    ax.barh(y, d_fpr, height=0.58, color=cols, alpha=0.88, edgecolor="white", zorder=3)
    ax.axvline(0.0, color="#222222", linewidth=1.1, zorder=4)
    lim_fp = max(float(np.nanmax(np.abs(d_fpr))) * 1.90, 3.5)
    ax.set_xlim(-lim_fp, lim_fp)
    for yi, dv, dc in zip(y, d_fpr, d_fp, strict=True):
        if np.isclose(dv, 0.0, atol=1e-9):
            ax.text(
                0.0,
                yi,
                "0.0 pp (0)",
                ha="center",
                va="center",
                fontsize=7.6,
                color="#666666",
            )
        else:
            ha = "right" if dv < 0 else "left"
            xoff = -4 if dv < 0 else 4
            ax.annotate(
                f"{dv:+.1f} pp ({int(dc):+d})",
                xy=(dv, yi),
                xytext=(xoff, 0),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color="#1B6E63" if dv < 0 else "#B32430",
            )
    ax.set_xlabel("Δ FPR (pp)  [← AAO better]", fontsize=9.3)
    ax.set_title(
        "Δ False Symmetry (AAO - Ctrl)\npp (count)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    # --- Col 2: FNR levels ---
    ax = axes[2]
    ax.barh(
        y - h / 2,
        bench_df["ctrl_fnr_pct"],
        height=h,
        color=COLOR_CTRL,
        alpha=0.88,
        edgecolor="white",
        zorder=3,
    )
    ax.barh(
        y + h / 2,
        bench_df["aao_fnr_pct"],
        height=h,
        color=COLOR_AAO,
        alpha=0.90,
        edgecolor="white",
        zorder=3,
    )
    ax.set_xlim(
        0,
        min(108.0, float(bench_df[["ctrl_fnr_pct", "aao_fnr_pct"]].max().max()) + 14.0),
    )
    ax.set_xlabel("FNR (%)  —  ↓ lower is better", fontsize=9.3)
    ax.set_title(
        "Missed Symmetry Rate (FNR)\nControl vs. AAO",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    # --- Col 3: Delta FNR ---
    ax = axes[3]
    d_fnr = bench_df["delta_fnr_pp"].to_numpy()
    d_fn = bench_df["delta_fn"].to_numpy()
    cols_fn = [
        COLOR_BETTER if v < -1e-9 else (COLOR_WORSE if v > 1e-9 else COLOR_NEUTRAL)
        for v in d_fnr
    ]
    ax.barh(
        y, d_fnr, height=0.58, color=cols_fn, alpha=0.88, edgecolor="white", zorder=3
    )
    ax.axvline(0.0, color="#222222", linewidth=1.1, zorder=4)
    lim_fn = max(float(np.nanmax(np.abs(d_fnr))) * 2.05, 3.5)
    ax.set_xlim(-lim_fn, lim_fn)
    for yi, dv, dc in zip(y, d_fnr, d_fn, strict=True):
        if np.isclose(dv, 0.0, atol=1e-9):
            ax.text(
                0.0,
                yi,
                "0.0 pp (0)",
                ha="center",
                va="center",
                fontsize=7.6,
                color="#666666",
            )
        else:
            ha = "right" if dv < 0 else "left"
            xoff = -4 if dv < 0 else 4
            ax.annotate(
                f"{dv:+.1f} pp ({int(dc):+d})",
                xy=(dv, yi),
                xytext=(xoff, 0),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color="#1B6E63" if dv < 0 else "#B32430",
            )
    ax.set_xlabel("Δ FNR (pp)  [← AAO better]", fontsize=9.3)
    ax.set_title(
        "Δ Missed Symmetry (AAO - Ctrl)\npp (count)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    # Suite dividers & colored y-tick labels
    for ax_i in axes:
        for idx in range(1, n_b):
            if suites[idx] != suites[idx - 1]:
                ax_i.axhline(
                    idx - 0.5,
                    color="#444444",
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.75,
                )

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.0)
    axes[0].invert_yaxis()
    for tick, s_name in zip(axes[0].get_yticklabels(), suites, strict=True):
        tick.set_color(SUITE_COLORS.get(s_name, "#222222"))
        tick.set_fontweight("bold")

    # Legend at bottom
    handles = [
        mpatches.Patch(color=COLOR_CTRL, label=ctrl_label),
        mpatches.Patch(color=COLOR_AAO, label=aao_label),
        mpatches.Patch(color=COLOR_BETTER, label="AAO reduces error (Δ < 0)"),
        mpatches.Patch(color=COLOR_WORSE, label="AAO increases error (Δ > 0)"),
    ]
    for s_name in SUITE_ORDER:
        if s_name in suites:
            handles.append(
                mpatches.Patch(
                    facecolor="none",
                    edgecolor=SUITE_COLORS[s_name],
                    linewidth=2.0,
                    label=f"Suite: {s_name}",
                )
            )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.6,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Per-Benchmark Symmetry Detection Errors: "
        "False Positives (FPR) & False Negatives (FNR)\n"
        "Negative Δ = Fewer Symmetry Errors with Absent Attended Percepts",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.055, 1.0, 0.935])
    out = output_dir / "02_per_benchmark_fp_fn_comparison.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Plot 3: Per-Object FP & FN Deltas + Top Error Objects
# ---------------------------------------------------------------------------


def plot_per_object_deltas(
    obj_df: pd.DataFrame,
    output_dir: Path,
    *,
    aao_label: str,
    ctrl_label: str,
) -> Path:
    """Plot per-object FP/FN changes (AAO - Control) and top baseline error objects.

    Returns:
        Path to saved figure.
    """
    asym_changed = (
        obj_df[(~obj_df["gt_symmetric"]) & (obj_df["delta_fp"] != 0)]
        .sort_values(["delta_fp", "delta_fpr_pp"])
        .reset_index(drop=True)
    )
    sym_changed = (
        obj_df[(obj_df["gt_symmetric"]) & (obj_df["delta_fn"] != 0)]
        .sort_values(["delta_fn", "delta_fnr_pp"])
        .reset_index(drop=True)
    )
    top_fp_objs = (
        obj_df[~obj_df["gt_symmetric"]]
        .sort_values(["ctrl_fp", "ctrl_fpr_pct"], ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    top_fn_objs = (
        obj_df[obj_df["gt_symmetric"]]
        .sort_values(["ctrl_fn", "ctrl_fnr_pct"], ascending=False)
        .head(15)
        .reset_index(drop=True)
    )

    fig, axes = plt.subplots(2, 2, figsize=(19.0, 12.0), dpi=200)

    # --- Panel A: Asymmetric objects with non-zero delta FP ---
    ax = axes[0, 0]
    if asym_changed.empty:
        ax.text(
            0.5, 0.5, "No asymmetric objects changed FP count", ha="center", va="center"
        )
    else:
        y = np.arange(len(asym_changed))
        vals = asym_changed["delta_fp"].to_numpy()
        cols = [COLOR_BETTER if v < 0 else COLOR_WORSE for v in vals]
        ax.barh(
            y, vals, height=0.65, color=cols, alpha=0.88, edgecolor="white", zorder=3
        )
        ax.axvline(0.0, color="#222222", linewidth=1.1, zorder=4)
        max_v = max(float(np.abs(vals).max()), 2.0)
        ax.set_xlim(-max_v * 2.25, max_v * 2.25)
        for yi, row in asym_changed.iterrows():
            v = int(row["delta_fp"])
            ha = "right" if v < 0 else "left"
            xoff = -5 if v < 0 else 5
            ax.annotate(
                f"{v:+d}  ({row['ctrl_fpr_pct']:.0f}%→{row['aao_fpr_pct']:.0f}%, "
                f"n={int(row['n_episodes'])})",
                xy=(v, yi),
                xytext=(xoff, 0),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#1B6E63" if v < 0 else "#B32430",
            )
        ax.set_yticks(y)
        ax.set_yticklabels(
            asym_changed["target_object"], fontsize=8.8, fontweight="bold"
        )
        ax.invert_yaxis()
    ax.set_xlabel(
        "Δ False Positives (AAO - Control, episodes)  [← AAO better]", fontsize=9.2
    )
    ax.set_title(
        f"A. Asymmetric Objects with Changed FP Count (n={len(asym_changed)} objects)",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    # --- Panel B: Symmetric objects with non-zero delta FN ---
    ax = axes[0, 1]
    if sym_changed.empty:
        ax.text(
            0.5, 0.5, "No symmetric objects changed FN count", ha="center", va="center"
        )
    else:
        y = np.arange(len(sym_changed))
        vals = sym_changed["delta_fn"].to_numpy()
        cols = [COLOR_BETTER if v < 0 else COLOR_WORSE for v in vals]
        ax.barh(
            y, vals, height=0.55, color=cols, alpha=0.88, edgecolor="white", zorder=3
        )
        ax.axvline(0.0, color="#222222", linewidth=1.1, zorder=4)
        max_v = max(float(np.abs(vals).max()), 2.0)
        ax.set_xlim(-max_v * 1.95, max_v * 1.95)
        for yi, row in sym_changed.iterrows():
            v = int(row["delta_fn"])
            ha = "right" if v < 0 else "left"
            xoff = -5 if v < 0 else 5
            ax.annotate(
                f"{v:+d}  ({row['ctrl_fnr_pct']:.0f}%→{row['aao_fnr_pct']:.0f}%, "
                f"n={int(row['n_episodes'])})",
                xy=(v, yi),
                xytext=(xoff, 0),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color="#1B6E63" if v < 0 else "#B32430",
            )
        ax.set_yticks(y)
        ax.set_yticklabels(
            sym_changed["target_object"], fontsize=9.0, fontweight="bold"
        )
        ax.invert_yaxis()
    ax.set_xlabel(
        "Δ False Negatives (AAO - Control, episodes)  [← AAO better]", fontsize=9.2
    )
    ax.set_title(
        f"B. Symmetric Objects with Changed FN Count (n={len(sym_changed)} objects)",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    # --- Panel C: Top 15 asymmetric objects by total FP count ---
    ax = axes[1, 0]
    y = np.arange(len(top_fp_objs))
    h = 0.36
    ax.barh(
        y - h / 2,
        top_fp_objs["ctrl_fpr_pct"],
        height=h,
        color=COLOR_CTRL,
        alpha=0.88,
        edgecolor="white",
        label=ctrl_label,
        zorder=3,
    )
    ax.barh(
        y + h / 2,
        top_fp_objs["aao_fpr_pct"],
        height=h,
        color=COLOR_AAO,
        alpha=0.90,
        edgecolor="white",
        label=aao_label,
        zorder=3,
    )
    for yi, row in top_fp_objs.iterrows():
        x_end = max(float(row["ctrl_fpr_pct"]), float(row["aao_fpr_pct"]))
        ax.annotate(
            f"{int(row['ctrl_fp'])}→{int(row['aao_fp'])}/{int(row['n_episodes'])}",
            xy=(x_end, yi),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.7,
            color="#333333",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(top_fp_objs["target_object"], fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xlabel("False Positive Rate (%)  [annotated: Ctrl→AAO FP / n]", fontsize=9.2)
    ax.set_title(
        "C. Top 15 Asymmetric Objects Contributing to False Symmetries",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    # --- Panel D: Top 15 symmetric objects by total FN count ---
    ax = axes[1, 1]
    y = np.arange(len(top_fn_objs))
    ax.barh(
        y - h / 2,
        top_fn_objs["ctrl_fnr_pct"],
        height=h,
        color=COLOR_CTRL,
        alpha=0.88,
        edgecolor="white",
        label=ctrl_label,
        zorder=3,
    )
    ax.barh(
        y + h / 2,
        top_fn_objs["aao_fnr_pct"],
        height=h,
        color=COLOR_AAO,
        alpha=0.90,
        edgecolor="white",
        label=aao_label,
        zorder=3,
    )
    for yi, row in top_fn_objs.iterrows():
        x_end = max(float(row["ctrl_fnr_pct"]), float(row["aao_fnr_pct"]))
        ax.annotate(
            f"{int(row['ctrl_fn'])}→{int(row['aao_fn'])}/{int(row['n_episodes'])}",
            xy=(x_end, yi),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.7,
            color="#333333",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(top_fn_objs["target_object"], fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xlabel("False Negative Rate (%)  [annotated: Ctrl→AAO FN / n]", fontsize=9.2)
    ax.set_title(
        "D. Top 15 Symmetric Objects Contributing to Missed Symmetries",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    handles = [
        mpatches.Patch(color=COLOR_CTRL, label=ctrl_label),
        mpatches.Patch(color=COLOR_AAO, label=aao_label),
        mpatches.Patch(color=COLOR_BETTER, label="AAO reduces error (Δ < 0)"),
        mpatches.Patch(color=COLOR_WORSE, label="AAO increases error (Δ > 0)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.008),
    )

    fig.suptitle(
        "Per-Object Breakdown of Symmetry Detection Changes "
        "(Pooled Across All Matched Benchmarks)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.045, 1.0, 0.955])
    out = output_dir / "03_per_object_fp_fn_deltas.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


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
        "--aao-dir",
        type=Path,
        default=None,
        help="Optional separate directory for AAO condition runs (must be paired "
        "with --control-dir; overrides --results-dir).",
    )
    parser.add_argument(
        "--control-dir",
        type=Path,
        default=None,
        help="Optional separate directory for Control condition runs.",
    )
    parser.add_argument(
        "--control-suffix",
        type=str,
        default="_no_absent_attended_percept",
        help="Folder suffix distinguishing control runs from AAO runs.",
    )
    parser.add_argument(
        "--symmetry-file",
        type=Path,
        default=DEFAULT_SYMMETRY_FILE,
        help="Path to YAML or JSON mapping object names to symmetry booleans.",
    )
    parser.add_argument(
        "--experiments",
        type=str,
        default=None,
        help="Optional comma-separated benchmark names or glob patterns to include "
        "(e.g. '*77obj*,*10simobj*').",
    )
    parser.add_argument(
        "--episode-filter",
        choices=["all", "converged", "correct"],
        default="all",
        help="Episode subset to analyze: 'all' (default), 'converged' (non-timeout "
        "in both conditions), or 'correct' (correct/correct_mlh in both).",
    )
    parser.add_argument(
        "--aao-label",
        type=str,
        default="AAO (Absent Attended Percepts)",
        help="Display label for the treatment condition.",
    )
    parser.add_argument(
        "--control-label",
        type=str,
        default="Control (Offspring Only)",
        help="Display label for the control condition.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where plots and summary CSVs will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sym_map = load_symmetry_map(args.symmetry_file)
    n_sym_objs = sum(sym_map.values())
    print(
        f"Loaded {len(sym_map)} object symmetry labels from {args.symmetry_file} "
        f"({n_sym_objs} symmetric, {len(sym_map) - n_sym_objs} asymmetric)."
    )

    exp_filter = (
        [p.strip() for p in args.experiments.split(",") if p.strip()]
        if args.experiments
        else None
    )
    pairs = discover_paired_benchmarks(
        args.results_dir,
        aao_dir=args.aao_dir,
        control_dir=args.control_dir,
        control_suffix=args.control_suffix,
        experiments_filter=exp_filter,
    )
    print(f"Discovered {len(pairs)} paired benchmarks.")

    episodes = load_paired_episodes(pairs, sym_map, episode_filter=args.episode_filter)
    bench_df, suite_df, obj_df = build_summary_tables(episodes)

    # Save CSV summaries
    bench_csv = args.output_dir / "per_benchmark_symmetry_summary.csv"
    suite_csv = args.output_dir / "suite_symmetry_summary.csv"
    obj_csv = args.output_dir / "per_object_symmetry_summary.csv"
    bench_df.to_csv(bench_csv, index=False)
    suite_df.to_csv(suite_csv, index=False)
    obj_df.to_csv(obj_csv, index=False)

    # Generate figures
    figs = [
        plot_overall_and_suite(
            suite_df,
            len(pairs),
            args.output_dir,
            aao_label=args.aao_label,
            ctrl_label=args.control_label,
            episode_filter=args.episode_filter,
        ),
        plot_per_benchmark_comparison(
            bench_df,
            args.output_dir,
            aao_label=args.aao_label,
            ctrl_label=args.control_label,
        ),
        plot_per_object_deltas(
            obj_df,
            args.output_dir,
            aao_label=args.aao_label,
            ctrl_label=args.control_label,
        ),
    ]

    print("\n=== Suite & Overall Symmetry Summary ===")
    cols = [
        "group",
        "n_episodes",
        "ctrl_fp",
        "aao_fp",
        "delta_fp",
        "ctrl_fpr_pct",
        "aao_fpr_pct",
        "delta_fpr_pp",
        "ctrl_fn",
        "aao_fn",
        "delta_fn",
        "ctrl_fnr_pct",
        "aao_fnr_pct",
        "delta_fnr_pp",
        "fp_mcnemar_p",
        "fn_mcnemar_p",
    ]
    print(suite_df[cols].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

    print("\nSaved figures:")
    for fig_path in figs:
        print(f"  - {fig_path}")
    print("Saved CSV tables:")
    for csv_path in (bench_csv, suite_csv, obj_csv):
        print(f"  - {csv_path}")


if __name__ == "__main__":
    main()
