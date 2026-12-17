# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Visualize vertical bar vs. 'i' results for distant and surface agents.

Creates a single composite figure combining:
  - MLH classification accuracy (ignoring early convergence / timeout status)
  - Paired step-by-step max (MLH) evidence trajectories for Control vs.
    With Null Observations on the same ``b_vertical_bar`` episode

Uses the official TBP Scientific Notation color palette:
  - Blue   (#00a0df): vertical bar evidence curve
  - Gold   (#ffbe31): 'i' evidence curve
  - Purple (#5d11bf): top-down null observation steps
  - Green  (#008e42): With Null Observations accuracy bars
  - Pink   (#f737bd): Control (no null observations) accuracy bars

Usage:
    python tools/absent_attended_percept_demo/plot_vertical_bar_vs_i_results.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Official TBP Scientific Notation Palette
TBP_BLUE = "#00a0df"  # General A / sensory feedforward -> vertical bar
TBP_PINK = "#f737bd"  # General B / motor-goal signals  -> Control condition
TBP_PURPLE = "#5d11bf"  # General C / top-down feedback -> Null observation step
TBP_GREEN = "#008e42"  # Voting                         -> With Null Obs condition
TBP_GOLD = "#ffbe31"  # Sensory-pose transforms         -> 'i' (with dot)

OBJ_I = "a_letter_i"
OBJ_BAR = "b_vertical_bar"
DISPLAY_NAMES = {OBJ_I: '"i"', OBJ_BAR: "vertical bar"}


def _load_run_data(json_path: Path, episode_id: int) -> tuple[dict, dict]:
    """Stream MLH accuracy stats and one episode's evidence curves in one pass.

    Reading directly from ``detailed_run_stats.json`` guarantees consistency
    between accuracy bars and evidence trajectories (and ignores whether an
    episode converged early or timed out — only whether the final MLH is
    correct).

    Returns:
        Tuple ``(accuracy_by_obj, episode_data)``, where ``accuracy_by_obj``
        maps each object name to ``(percent_correct, num_correct, num_total)``.

    Raises:
        KeyError: If ``episode_id`` is not found in ``json_path``.
    """
    counts: dict[str, list[int]] = {OBJ_I: [0, 0], OBJ_BAR: [0, 0]}
    ep_data: dict | None = None

    with json_path.open() as f:
        for line in f:
            d = json.loads(line)
            eid = int(next(iter(d)))
            ep = d[str(eid)]
            tgt = ep["target"]["primary_target_object"]
            if tgt not in counts:
                continue

            lm = ep["LM_0"]
            mlh_end = lm["current_mlh"][-1]["graph_id"]
            counts[tgt][1] += 1
            if mlh_end == tgt:
                counts[tgt][0] += 1

            if eid == episode_id:
                evs = lm["evidences"]
                ev_bar = np.array(
                    [
                        float(max(s[OBJ_BAR])) if len(s.get(OBJ_BAR, [])) else np.nan
                        for s in evs
                    ],
                    dtype=np.float64,
                )
                ev_i = np.array(
                    [
                        float(max(s[OBJ_I])) if len(s.get(OBJ_I, [])) else np.nan
                        for s in evs
                    ],
                    dtype=np.float64,
                )
                null_steps = [
                    idx
                    for idx, flag in enumerate(lm.get("absent_attended_percept_steps", lm.get("null_observation_steps", [])))
                    if flag
                ]
                ep_data = {
                    "episode_id": eid,
                    "ev_bar": ev_bar,
                    "ev_i": ev_i,
                    "null_steps": null_steps,
                    "mlh_end": mlh_end,
                    "euler_rotation": ep["target"]["primary_target_rotation_euler"],
                }

    if ep_data is None:
        raise KeyError(f"Episode {episode_id} not found in {json_path}")

    acc_by_obj = {
        obj: (100.0 * ok / max(tot, 1), ok, tot) for obj, (ok, tot) in counts.items()
    }
    return acc_by_obj, ep_data


def _style_axes(ax: plt.Axes) -> None:
    """Apply clean publication styling to an axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(colors="#222222", labelsize=9.5)


def _plot_accuracy_panel(
    ax: plt.Axes,
    agent_label: str,
    ctrl_acc: dict[str, tuple[float, int, int]],
    null_acc: dict[str, tuple[float, int, int]],
) -> None:
    """Render MLH accuracy bar chart for 'i' and vertical bar."""
    objs = [OBJ_I, OBJ_BAR]
    ctrl_vals = [ctrl_acc[o] for o in objs]
    null_vals = [null_acc[o] for o in objs]

    x = np.arange(len(objs))
    width = 0.34

    bars_ctrl = ax.bar(
        x - width / 2,
        [v[0] for v in ctrl_vals],
        width,
        color=TBP_PINK,
        edgecolor="#222222",
        linewidth=0.8,
        label="Control (no null obs)",
        zorder=3,
    )
    bars_null = ax.bar(
        x + width / 2,
        [v[0] for v in null_vals],
        width,
        color=TBP_GREEN,
        edgecolor="#222222",
        linewidth=0.8,
        label="With Null Observations",
        zorder=3,
    )

    for bars, vals in ((bars_ctrl, ctrl_vals), (bars_null, null_vals)):
        for bar, (pct, n_ok, n_tot) in zip(bars, vals, strict=True):
            y_text = max(pct, 0.0) + 2.5
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_text,
                f"{pct:.0f}%\n({n_ok}/{n_tot})",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color="#1a1a1a",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [DISPLAY_NAMES[o] for o in objs], fontsize=10.5, fontweight="bold"
    )
    ax.set_ylim(0, 142)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("MLH Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title(f"{agent_label}: Accuracy", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.28, linestyle="--", zorder=0)
    ax.legend(
        loc="upper center",
        ncol=1,
        fontsize=8.3,
        frameon=True,
        framealpha=0.95,
    )
    _style_axes(ax)


def _plot_evidence_panel(
    ax: plt.Axes,
    title: str,
    ep_data: dict,
    *,
    max_step: int,
    y_max: float,
    show_null_bands: bool,
) -> None:
    """Render step-by-step max (MLH) evidence trajectory for vertical bar vs 'i'."""
    n = min(max_step + 1, len(ep_data["ev_bar"]))
    steps = np.arange(n)
    ev_bar = ep_data["ev_bar"][:n]
    ev_i = ep_data["ev_i"][:n]

    if show_null_bands:
        for k, ns in enumerate(ep_data["null_steps"]):
            if ns < n:
                ax.axvspan(
                    ns - 0.4,
                    ns + 0.4,
                    color=TBP_PURPLE,
                    alpha=0.22,
                    label="Null observation step" if k == 0 else None,
                    zorder=1,
                )
                ax.axvline(
                    ns,
                    color=TBP_PURPLE,
                    linestyle=":",
                    linewidth=1.3,
                    alpha=0.85,
                    zorder=2,
                )

    ax.fill_between(
        steps,
        ev_i,
        ev_bar,
        where=(ev_bar >= ev_i),
        color=TBP_BLUE,
        alpha=0.14,
        interpolate=True,
        zorder=2,
    )
    ax.fill_between(
        steps,
        ev_i,
        ev_bar,
        where=(ev_bar < ev_i),
        color=TBP_GOLD,
        alpha=0.16,
        interpolate=True,
        zorder=2,
    )

    ax.plot(
        steps,
        ev_bar,
        color=TBP_BLUE,
        linewidth=2.4,
        marker="o",
        markersize=4.2,
        markeredgecolor="white",
        markeredgewidth=0.5,
        label="vertical bar (ground truth)",
        zorder=4,
    )
    ax.plot(
        steps,
        ev_i,
        color=TBP_GOLD,
        linewidth=2.4,
        linestyle="--",
        marker="s",
        markersize=4.0,
        markeredgecolor="#664b00",
        markeredgewidth=0.4,
        label='"i" (with dot)',
        zorder=5,
    )

    gap_win = float(ev_bar[-1] - ev_i[-1])
    mid_y = 0.5 * (float(ev_bar[-1]) + float(ev_i[-1]))
    final_ok = ep_data["mlh_end"] == OBJ_BAR
    badge_color = TBP_GREEN if final_ok else TBP_PINK
    outcome_txt = "Correct (vertical bar)" if final_ok else 'Confused ("i")'
    ax.text(
        0.98,
        0.06,
        f"Outcome: {outcome_txt}\nStep {n - 1} gap: {gap_win:+.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=badge_color,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": badge_color,
            "linewidth": 1.1,
            "alpha": 0.94,
        },
        zorder=6,
    )
    if show_null_bands and gap_win > 1.0:
        ax.annotate(
            "",
            xy=(steps[-1] + 0.55, ev_bar[-1]),
            xytext=(steps[-1] + 0.55, ev_i[-1]),
            arrowprops={"arrowstyle": "<->", "color": TBP_BLUE, "lw": 1.5},
            zorder=6,
        )
        ax.text(
            steps[-1] + 0.95,
            mid_y,
            f"+{gap_win:.1f}",
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=TBP_BLUE,
            zorder=6,
        )

    ax.set_xlim(-0.5, max_step + (3.6 if show_null_bands else 1.0))
    ax.set_ylim(0, y_max)
    ax.set_xlabel("Matching Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("Max (MLH) Evidence", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(visible=True, alpha=0.28, linestyle="--", zorder=0)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.95)
    _style_axes(ax)


def make_figure(
    logs_dir: Path,
    output_path: Path,
    *,
    dist_episode: int = 98,
    surf_episode: int = 98,
    max_step: int = 30,
) -> None:
    """Build and save the 2x3 composite figure for vertical bar vs. 'i'."""
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16.5, 9.0),
        dpi=180,
        gridspec_kw={
            "width_ratios": [0.95, 1.15, 1.22],
            "wspace": 0.25,
            "hspace": 0.36,
        },
    )

    row_specs = [
        (
            0,
            "Distant Agent",
            "eval_subgraph_objects_dist_agent",
            "eval_subgraph_objects_dist_agent_no_absent_attended_percept",
            dist_episode,
        ),
        (
            1,
            "Surface Agent",
            "eval_subgraph_objects_surf_agent",
            "eval_subgraph_objects_surf_agent_no_absent_attended_percept",
            surf_episode,
        ),
    ]

    for row, agent_label, null_run, ctrl_run, ep_id in row_specs:
        ctrl_acc, ctrl_ep = _load_run_data(
            logs_dir / ctrl_run / "detailed_run_stats.json", ep_id
        )
        null_acc, null_ep = _load_run_data(
            logs_dir / null_run / "detailed_run_stats.json", ep_id
        )

        _plot_accuracy_panel(axes[row, 0], agent_label, ctrl_acc, null_acc)

        # Shared y-axis upper bound across paired Control & Null Obs panels
        n_c = min(max_step + 1, len(ctrl_ep["ev_bar"]))
        n_n = min(max_step + 1, len(null_ep["ev_bar"]))
        y_max = 1.10 * max(
            float(np.nanmax(ctrl_ep["ev_bar"][:n_c])),
            float(np.nanmax(ctrl_ep["ev_i"][:n_c])),
            float(np.nanmax(null_ep["ev_bar"][:n_n])),
            float(np.nanmax(null_ep["ev_i"][:n_n])),
        )

        rot = ctrl_ep["euler_rotation"]
        rot_str = f"[{rot[0]}°, {rot[1]}°, {rot[2]}°]"

        _plot_evidence_panel(
            axes[row, 1],
            f"{agent_label}: Control (No Null Obs)\nvertical bar, rot={rot_str}",
            ctrl_ep,
            max_step=max_step,
            y_max=y_max,
            show_null_bands=False,
        )
        _plot_evidence_panel(
            axes[row, 2],
            f"{agent_label}: With Null Observations\nvertical bar, rot={rot_str}",
            null_ep,
            max_step=max_step,
            y_max=y_max,
            show_null_bands=True,
        )

    fig.suptitle(
        'Top-Down Null Observations Disambiguate "vertical bar" vs. "i"\n'
        "MLH Classification Accuracy (14 Rotations) & Step-by-Step Evidence Divergence",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    default_logs = (
        Path(os.environ.get("MONTY_LOGS", "~/tbp/results/monty")).expanduser()
        / "projects"
        / "monty_runs"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=default_logs,
        help="Directory containing eval_subgraph_objects_* run folders.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path(
            "tools/absent_attended_percept_demo/output/vertical_bar_vs_i_results.png"
        ),
        help="Destination path for the composite PNG figure.",
    )
    parser.add_argument(
        "--dist-episode",
        type=int,
        default=98,
        help="Episode ID for distant-agent vertical bar curve (default: 98).",
    )
    parser.add_argument(
        "--surf-episode",
        type=int,
        default=98,
        help="Episode ID for surface-agent vertical bar curve (default: 98).",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=30,
        help="Last matching step shown in evidence panels (default: 30).",
    )
    args = parser.parse_args()

    make_figure(
        args.logs_dir,
        args.output_path,
        dist_episode=args.dist_episode,
        surf_episode=args.surf_episode,
        max_step=args.max_step,
    )
    print(f"Saved composite figure to: {args.output_path}")


if __name__ == "__main__":
    main()
