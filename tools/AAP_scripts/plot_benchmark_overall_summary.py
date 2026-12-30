# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Overall system comparison across matched benchmarks using raw values.

Plots mean performance as bars for ``Main``, ``Control``, and ``AAP`` across
all benchmarks present with valid data in every system, superimposing each
individual benchmark as a semi-transparent point on each bar.

Metrics plotted:
  - Accuracy (%)
  - Matching Steps
  - Rotation Error (°)
  - Timeout MLH Rate (%)

Usage:
    .venv/bin/python tools/AAP_scripts/plot_benchmark_overall_summary.py \
        --results-dir ../results/AAP_analysis/aws_results \
        --output-path ../results/AAP_analysis/script_outputs/v18_analysis/overall_system_comparison_raw.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Styling & constants
# ---------------------------------------------------------------------------

# Official TBP Scientific Notation Palette
TBP_BLUE = "#00a0df"
TBP_PINK = "#f737bd"

DEFAULT_SYSTEMS: list[tuple[str, str]] = [
    ("Main", "main_v18.csv"),
    ("Control", "offspring_hyps_v18_simplified_implementation.csv"),
    ("AAP", "null_obs_v18_simplified_implementation.csv"),
]

SYSTEM_COLORS = {
    "Main": "#64748B",  # neutral slate gray
    "Control": TBP_PINK,  # TBP pink (Control / no AAP)
    "AAP": TBP_BLUE,  # TBP blue (With Absent Attended Percepts)
}

METRIC_SPECS: list[dict[str, object]] = [
    {
        "col": "overall/percent_correct",
        "title": "Accuracy",
        "ylabel": "Accuracy (%)",
        "ylim": (0.0, 106.0),
        "yticks": [0, 25, 50, 75, 100],
    },
    {
        "col": "overall/avg_num_monty_matching_steps",
        "title": "Matching Steps",
        "ylabel": "Matching Steps",
        "ylim": None,
        "yticks": None,
    },
    {
        "col": "overall/avg_rotation_error",
        "title": "Rotation Error",
        "ylabel": "Rotation Error (°)",
        "ylim": None,
        "yticks": None,
    },
    {
        "col": "overall/percent_used_mlh_after_timeout",
        "title": "Timeout MLH Rate",
        "ylabel": "Timeout MLH Rate (%)",
        "ylim": None,
        "yticks": None,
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
# Data loading
# ---------------------------------------------------------------------------


def canonical_benchmark_name(raw_name: str) -> str:
    """Normalize W&B run names across conditions.

    Returns:
        Canonical benchmark name with trailing hash and control suffix removed.
    """
    name = re.sub(r"_[a-z0-9]{8}$", "", raw_name.strip())
    return re.sub(r"_(?:no_absent_attended_percept|no_null_obs)$", "", name)


def load_matched_systems(
    results_dir: Path, systems: list[tuple[str, str]]
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Load CSVs for all systems and return matched benchmarks.

    Returns:
        Tuple of ``(cleaned_dfs, common_benchmarks)``.

    Raises:
        FileNotFoundError: If any configured CSV is missing from ``results_dir``.
    """
    cleaned: dict[str, pd.DataFrame] = {}
    for label, filename in systems:
        path = results_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected CSV not found: {path}")
        df = pd.read_csv(path).copy()
        df["benchmark"] = df["Name"].map(canonical_benchmark_name)
        df = (
            df.loc[df["overall/percent_correct"].notna()]
            .drop_duplicates(subset=["benchmark"])
            .set_index("benchmark")
        )
        cleaned[label] = df

    common = sorted(set.intersection(*(set(d.index) for d in cleaned.values())))
    return cleaned, common


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_overall_raw_summary(
    cleaned: dict[str, pd.DataFrame],
    common: list[str],
    output_path: Path,
) -> Path:
    """Render 1x4 bar plots of raw means with individual benchmark points.

    Returns:
        Path to the saved PNG figure.
    """
    sys_names = list(cleaned.keys())
    x = np.arange(len(sys_names))
    colors = [SYSTEM_COLORS.get(s, "#64748B") for s in sys_names]

    fig, axes = plt.subplots(1, len(METRIC_SPECS), figsize=(16.5, 4.6), dpi=200)
    rng = np.random.default_rng(42)

    for ax, spec in zip(axes, METRIC_SPECS, strict=True):
        col = str(spec["col"])
        valid_b = [
            b
            for b in common
            if all(pd.notna(cleaned[s].loc[b, col]) for s in sys_names)
        ]

        per_sys_vals = [
            cleaned[s].loc[valid_b, col].to_numpy(dtype=float) for s in sys_names
        ]
        means = [float(np.mean(v)) for v in per_sys_vals]

        ax.bar(
            x,
            means,
            width=0.58,
            color=colors,
            alpha=0.65,
            edgecolor="none",
            zorder=2,
        )

        jitter = rng.uniform(-0.18, 0.18, size=len(valid_b))
        for idx, vals in enumerate(per_sys_vals):
            ax.scatter(
                idx + jitter,
                vals,
                s=28,
                color="#1E293B",
                alpha=0.35,
                edgecolors="none",
                zorder=4,
            )

        ylim = spec["ylim"]
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            max_pt = max(float(np.max(v)) for v in per_sys_vals)
            ax.set_ylim(0.0, max_pt * 1.08)

        yticks = spec["yticks"]
        if yticks is not None:
            ax.set_yticks(yticks)

        ax.set_xticks(x)
        ax.set_xticklabels(sys_names, fontsize=11.0)
        ax.tick_params(axis="y", labelsize=10.0)
        ax.set_ylabel(str(spec["ylabel"]), fontsize=11.5)
        ax.set_title(str(spec["title"]), fontsize=12.0, pad=8)

    fig.suptitle(
        f"Overall System Comparison Across {len(common)} Matched Benchmarks",
        fontsize=13.5,
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def main() -> None:
    default_results = (
        Path(__file__).resolve().parents[3]
        / "results"
        / "AAP_analysis"
        / "aws_results"
    )
    default_output = (
        Path(__file__).resolve().parents[3]
        / "results"
        / "AAP_analysis"
        / "script_outputs"
        / "v18_analysis"
        / "overall_system_comparison_raw.png"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results,
        help="Directory containing the v18 benchmark CSV files.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=default_output,
        help="Destination path for the PNG figure.",
    )
    args = parser.parse_args()

    cleaned, common = load_matched_systems(args.results_dir, DEFAULT_SYSTEMS)
    out = plot_overall_raw_summary(cleaned, common, args.output_path)

    print(f"Matched benchmarks across all systems: {len(common)}")
    for spec in METRIC_SPECS:
        col = str(spec["col"])
        parts = [
            f"{s}: {cleaned[s].loc[common, col].mean():.2f}" for s in cleaned
        ]
        print(f"  {str(spec['title']):18s} | " + " | ".join(parts))
    print(f"\nSaved figure: {out}")


if __name__ == "__main__":
    main()
