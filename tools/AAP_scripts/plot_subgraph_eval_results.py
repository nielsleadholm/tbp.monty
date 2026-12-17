# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Post-hoc visualization of ``subgraph_objects`` inference experiments.

Reads logged ``eval_stats.csv`` and ``detailed_run_stats.json`` files produced
by:
  - ``eval_subgraph_objects_dist_agent`` (and ``no_absent_attended_percept/...`` control)
  - ``eval_subgraph_objects_surf_agent`` (and ``no_absent_attended_percept/...`` control)

Produces two figures:
  1. ``subgraph_eval_summary.png`` — per-object accuracy and evidence-gap
     comparison across distant & surface agents (null observations vs control).
  2. ``subgraph_evidence_divergence.png`` — step-by-step max-evidence curves
     highlighting the exact null-observation step where subgraph vs. superset
     evidence diverges (paired against the identical-seed control episode).

Usage:
    python tools/absent_attended_percept_demo/plot_subgraph_eval_results.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TBP_BLUE = "#00a0df"
TBP_GOLD = "#ffbe31"
TBP_PURPLE = "#5d11bf"
TBP_PINK = "#f737bd"
TBP_GREEN = "#008e42"
TBP_GREY = "#7f8c8d"

PAIRS = {
    "a_letter_i": "b_vertical_bar",
    "b_vertical_bar": "a_letter_i",
    "c_mug": "d_cup",
    "d_cup": "c_mug",
}
OBJECTS = ["a_letter_i", "b_vertical_bar", "c_mug", "d_cup"]


def _load_episode_curves(json_path: Path, target_ep_ids: set[int]) -> dict[int, dict]:
    """Stream selected episodes from ``detailed_run_stats.json``.

    Returns:
        Mapping ``episode_id -> dict`` containing target object, null step
        indices, and per-step max-evidence curves for target and competitor.
    """
    out: dict[int, dict] = {}
    with json_path.open() as f:
        for line in f:
            d = json.loads(line)
            ep_id = int(next(iter(d)))
            if ep_id not in target_ep_ids:
                continue
            ep = d[str(ep_id)]
            lm = ep["LM_0"]
            tgt = ep["target"]["primary_target_object"]
            comp = PAIRS[tgt]
            evs = lm["evidences"]
            ev_tgt = [
                float(max(step_ev[tgt])) if len(step_ev.get(tgt, [])) else np.nan
                for step_ev in evs
            ]
            ev_comp = [
                float(max(step_ev[comp])) if len(step_ev.get(comp, [])) else np.nan
                for step_ev in evs
            ]
            null_steps = [
                i for i, flag in enumerate(lm.get("absent_attended_percept_steps", lm.get("null_observation_steps", []))) if flag
            ]
            out[ep_id] = {
                "target": tgt,
                "competitor": comp,
                "ev_tgt": np.array(ev_tgt, dtype=np.float64),
                "ev_comp": np.array(ev_comp, dtype=np.float64),
                "null_steps": null_steps,
                "mlh_end": lm["current_mlh"][-1]["graph_id"],
                "euler_rotation": ep["target"]["primary_target_rotation_euler"],
            }
            if len(out) == len(target_ep_ids):
                break
    return out


def _pick_representative_episode(
    null_json: Path,
    ctrl_json: Path,
    target_obj: str,
) -> tuple[int, dict, dict]:
    """Pick an episode for ``target_obj`` that best illustrates divergence.

    Prefers episodes where the control was confused and null observations
    flipped it to correct; otherwise picks the episode with the clearest
    positive evidence-gap jump at an early null step.

    Returns:
        Tuple ``(episode_id, null_episode_dict, control_episode_dict)``.
    """
    comp = PAIRS[target_obj]
    null_meta: dict[int, tuple[int, float]] = {}
    with null_json.open() as f:
        for line in f:
            d = json.loads(line)
            ep_id = int(next(iter(d)))
            ep = d[str(ep_id)]
            if ep["target"]["primary_target_object"] != target_obj:
                continue
            lm = ep["LM_0"]
            nulls = [
                i for i, flag in enumerate(lm.get("absent_attended_percept_steps", lm.get("null_observation_steps", []))) if flag
            ]
            if not nulls:
                continue
            s0 = nulls[0]
            evs = lm["evidences"]
            if s0 > 0 and s0 < len(evs):
                pre, post = evs[s0 - 1], evs[s0]
                if (
                    len(pre.get(target_obj, []))
                    and len(pre.get(comp, []))
                    and len(post.get(target_obj, []))
                    and len(post.get(comp, []))
                ):
                    delta = (max(post[target_obj]) - max(post[comp])) - (
                        max(pre[target_obj]) - max(pre[comp])
                    )
                    null_meta[ep_id] = (s0, float(delta))

    ctrl_confused: set[int] = set()
    with ctrl_json.open() as f:
        for line in f:
            d = json.loads(line)
            ep_id = int(next(iter(d)))
            if ep_id not in null_meta:
                continue
            ep = d[str(ep_id)]
            if ep["LM_0"]["current_mlh"][-1]["graph_id"] != target_obj:
                ctrl_confused.add(ep_id)

    candidates = list(ctrl_confused) if ctrl_confused else list(null_meta.keys())
    # Prefer early null step with strong positive divergence
    best_id = max(
        candidates,
        key=lambda eid: (
            null_meta[eid][0] <= 40,
            null_meta[eid][1],
            -null_meta[eid][0],
        ),
    )
    null_ep = _load_episode_curves(null_json, {best_id})[best_id]
    ctrl_ep = _load_episode_curves(ctrl_json, {best_id})[best_id]
    return best_id, null_ep, ctrl_ep


def plot_summary(logs_dir: Path, output_path: Path) -> None:
    """Plot per-object accuracy and evidence separation across all 4 runs."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)

    configs = [
        (
            axes[0],
            "Distant Agent (14 rotations x 4 objects)",
            "eval_subgraph_objects_dist_agent",
            "eval_subgraph_objects_dist_agent_no_absent_attended_percept",
        ),
        (
            axes[1],
            "Surface Agent (14 rotations x 4 objects)",
            "eval_subgraph_objects_surf_agent",
            "eval_subgraph_objects_surf_agent_no_absent_attended_percept",
        ),
    ]

    x = np.arange(len(OBJECTS))
    width = 0.36
    for ax, title, null_run, ctrl_run in configs:
        df_null = pd.read_csv(logs_dir / null_run / "eval_stats.csv")
        df_ctrl = pd.read_csv(logs_dir / ctrl_run / "eval_stats.csv")

        def _acc_by_obj(df: pd.DataFrame) -> tuple[list[float], list[float]]:
            tot, strict = [], []
            for obj in OBJECTS:
                sub = df[df["primary_target_object"] == obj]["primary_performance"]
                tot.append(100.0 * sub.isin(["correct", "correct_mlh"]).mean())
                strict.append(100.0 * (sub == "correct").mean())
            return tot, strict

        ctrl_tot, ctrl_strict = _acc_by_obj(df_ctrl)
        null_tot, null_strict = _acc_by_obj(df_null)

        b1 = ax.bar(
            x - width / 2,
            ctrl_tot,
            width,
            color=TBP_GOLD,
            alpha=0.85,
            edgecolor="black",
            linewidth=0.7,
            label="Control (offspring only, no null obs)",
        )
        b2 = ax.bar(
            x + width / 2,
            null_tot,
            width,
            color=TBP_BLUE,
            alpha=0.90,
            edgecolor="black",
            linewidth=0.7,
            label="With Null Observations + offspring",
        )
        # Overlay hatch for strict (pre-timeout) 'correct'
        ax.bar(
            x - width / 2,
            ctrl_strict,
            width,
            facecolor="none",
            edgecolor="black",
            hatch="///",
            linewidth=0.4,
            alpha=0.45,
            label="Hatched = strict 'correct' (early stop)",
        )
        ax.bar(
            x + width / 2,
            null_strict,
            width,
            facecolor="none",
            edgecolor="black",
            hatch="///",
            linewidth=0.4,
            alpha=0.45,
        )

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.5,
                    f"{h:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(OBJECTS, fontsize=9.5)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "subgraph_objects Inference Accuracy: "
        "Null Observations vs. Offspring-Only Control",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_divergence(logs_dir: Path, output_path: Path) -> None:
    """Plot paired Control vs. Null-Observation evidence curves around null steps."""
    panels = [
        (
            "Distant Agent — b_vertical_bar vs. a_letter_i",
            "eval_subgraph_objects_dist_agent",
            "eval_subgraph_objects_dist_agent_no_absent_attended_percept",
            "b_vertical_bar",
        ),
        (
            "Distant Agent — d_cup vs. c_mug",
            "eval_subgraph_objects_dist_agent",
            "eval_subgraph_objects_dist_agent_no_absent_attended_percept",
            "d_cup",
        ),
        (
            "Surface Agent — b_vertical_bar vs. a_letter_i",
            "eval_subgraph_objects_surf_agent",
            "eval_subgraph_objects_surf_agent_no_absent_attended_percept",
            "b_vertical_bar",
        ),
        (
            "Surface Agent — d_cup vs. c_mug",
            "eval_subgraph_objects_surf_agent",
            "eval_subgraph_objects_surf_agent_no_absent_attended_percept",
            "d_cup",
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.2), dpi=150)

    for idx, (row_title, null_run, ctrl_run, tgt_obj) in enumerate(panels):
        row = idx // 2
        col_base = (idx % 2) * 2
        ep_id, null_ep, ctrl_ep = _pick_representative_episode(
            logs_dir / null_run / "detailed_run_stats.json",
            logs_dir / ctrl_run / "detailed_run_stats.json",
            tgt_obj,
        )
        comp = PAIRS[tgt_obj]
        s0 = null_ep["null_steps"][0]
        # Zoom window around the first null step to clearly show divergence
        win_start = max(0, s0 - 12)
        win_end = min(len(null_ep["ev_tgt"]), len(ctrl_ep["ev_tgt"]), s0 + 20)
        steps = np.arange(win_start, win_end)

        for offset, (cond_label, ep_data, is_null_cond) in enumerate(
            [
                ("Control (no null obs)", ctrl_ep, False),
                ("With Null Observations", null_ep, True),
            ]
        ):
            ax = axes[row, col_base + offset]
            ev_t = ep_data["ev_tgt"][win_start:win_end]
            ev_c = ep_data["ev_comp"][win_start:win_end]

            if is_null_cond:
                for k, ns in enumerate(ep_data["null_steps"]):
                    if win_start <= ns < win_end:
                        ax.axvspan(
                            ns - 0.35,
                            ns + 0.35,
                            color=TBP_PURPLE,
                            alpha=0.20,
                            label="Null obs step" if k == 0 else None,
                        )

            ax.plot(
                steps,
                ev_t,
                marker="o",
                markersize=3.8,
                linewidth=2.1,
                color=TBP_BLUE,
                label=f"{tgt_obj} (ground truth)",
            )
            ax.plot(
                steps,
                ev_c,
                marker="s",
                markersize=3.8,
                linewidth=2.1,
                linestyle="--",
                color=TBP_GOLD,
                label=f"{comp} (superset)",
            )
            ax.fill_between(
                steps,
                ev_c,
                ev_t,
                where=(ev_t >= ev_c),
                color=TBP_BLUE,
                alpha=0.10,
                interpolate=True,
            )
            ax.fill_between(
                steps,
                ev_c,
                ev_t,
                where=(ev_t < ev_c),
                color=TBP_PINK,
                alpha=0.12,
                interpolate=True,
            )

            end_gap = ep_data["ev_tgt"][-1] - ep_data["ev_comp"][-1]
            status = (
                "CORRECT"
                if ep_data["mlh_end"] == tgt_obj
                else f"CONFUSED ({ep_data['mlh_end']})"
            )
            ax.set_title(
                f"{row_title}\n{cond_label} | ep {ep_id} -> {status} "
                f"(final Δ={end_gap:+.1f})",
                fontsize=8.3,
                fontweight="bold",
            )
            ax.set_xlabel("Matching Step", fontsize=8.5)
            if offset == 0:
                ax.set_ylabel("Max (MLH) Evidence", fontsize=8.5)
            ax.grid(visible=True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=7.0, framealpha=0.9)

    fig.suptitle(
        "Evidence Divergence at Top-Down Null Observation Steps "
        "(Control vs. Null Observations)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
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
        "--output-dir",
        type=Path,
        default=Path("tools/absent_attended_percept_demo/output"),
        help="Directory where plots will be saved.",
    )
    args = parser.parse_args()

    summary_path = args.output_dir / "subgraph_eval_summary.png"
    divergence_path = args.output_dir / "subgraph_evidence_divergence.png"
    plot_summary(args.logs_dir, summary_path)
    print(f"Saved summary plot to: {summary_path}")
    plot_divergence(args.logs_dir, divergence_path)
    print(f"Saved evidence divergence plot to: {divergence_path}")


if __name__ == "__main__":
    main()
