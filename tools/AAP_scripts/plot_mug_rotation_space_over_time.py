# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
r"""Log and visualize mug rotation hypothesis space evolution: Control vs. AAP.

Selects strong mug evaluation episodes (under ``required_symmetry_evidence=40``)
where both Control (offspring hypotheses only) and AAP (Absent Attended
Percepts) achieve similar accurate rotation errors (``sym=False``), while AAP
converges substantially faster.

For each episode and condition, logs step-by-step rotation hypotheses to JSON
under ``<output-dir>/logged_episodes/`` (cached for fast re-plotting unless
``--rerun`` is specified) and produces two figures:
  1. ``01_rotation_space_all_candidates.png``: Side-by-side Control vs. AAP
     trajectories of the surviving possible handle-azimuth hypothesis space
     (``[-180 deg, +180 deg]`` relative to the true mug handle) across all
     episodes, marking every AAP empty-space test angle (``X``) and real handle
     observations (green ticks).
  2. ``02_rotation_coverage_summary.png``: Quantitative angular coverage of the
     360 deg rotation space (% of 24 x 15 deg handle-azimuth bins occupied by
     possible hypotheses) over matching steps, per episode and averaged across
     all episodes.
  3. ``03_geodesic_breadth_and_jumps.png``: Breadth of surviving possible
     rotation hypotheses (min-max geodesic error w.r.t. GT as a transparent
     colored band) around the central MLH geodesic rotation error line, with
     green circles marking every hypothesis-testing jump for Control and AAP.

Usage:
    .venv/bin/python \
        tools/AAP_scripts/plot_mug_rotation_space_over_time.py \
        --output-dir ../results/AAP_analysis/script_outputs/mug_rotation_space
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

import hydra
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tbp.monty.frameworks.run_env import setup_env

setup_env()

from tbp.monty.frameworks.run_parallel import (  # noqa: E402
    generate_parallel_eval_configs,
)
from tbp.monty.frameworks.utils.logging_utils import (  # noqa: E402
    compute_pose_errors,
    rotations_to_quats,
)
from tbp.monty.geometry import Rotation  # noqa: E402
from tbp.monty.hydra import instantiate_experiment  # noqa: E402

CONF_DIR = str(Path(__file__).resolve().parents[2] / "src/tbp/monty/conf")
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "results"
    / "AAP_analysis"
    / "script_outputs"
    / "mug_rotation_space"
)
DEFAULT_RSE = 40

# 8 strong mug candidates (rse=40): both Control & AAP converge with sym=False
# and similar low MLH rotation error (<7 deg), while AAP converges 31-80 steps
# faster.
DEFAULT_EPISODES: list[tuple[str, int]] = [
    ("base_10simobj_surf_agent", 100),
    ("randrot_noise_10simobj_dist_agent", 80),
    ("randrot_noise_10distinctobj_surf_agent", 0),
    ("randrot_noise_10distinctobj_surf_agent", 60),
    ("randrot_10distinctobj_surf_agent", 30),
    ("randrot_noise_10simobj_surf_agent", 50),
    ("randrot_noise_10simobj_dist_agent", 40),
    ("randrot_noise_77obj_surf_agent", 0),
]

# Official TBP Scientific Notation Palette
TBP_BLUE = "#00a0df"
TBP_PINK = "#f737bd"
TBP_GREEN = "#008e42"

COLOR_CTRL = "#475569"  # slate
COLOR_AAP = TBP_BLUE  # blue
COLOR_AAP_EVENT = TBP_PINK  # pink for AAP empty-space tests
COLOR_HANDLE = TBP_GREEN  # green for true handle hits & jumps
COLOR_MLH = "#000000"  # black for MLH curve

NUM_AZIMUTH_BINS = 24  # 15 deg per bin across [-180, +180]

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
# Mug geometry helpers
# ---------------------------------------------------------------------------


def _compute_mug_handle_frame(
    model_points: np.ndarray,
    pivot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mug cylinder center (x, 0, z) and handle unit vector in model frame.

    Returns:
        Tuple ``(cyl_center_xz, handle_unit_vec)`` each of shape ``(3,)``.
    """
    pts = np.asarray(model_points, dtype=np.float64) - pivot
    cx = float(np.median(pts[:, 0]))
    cz = float(np.median(pts[:, 2]))
    cyl_center = np.array([cx, 0.0, cz], dtype=np.float64)
    rel = pts - cyl_center
    r = np.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    handle_pts = rel[r > np.percentile(r, 92)]
    h_vec = np.array(
        [float(handle_pts[:, 0].mean()), 0.0, float(handle_pts[:, 2].mean())],
        dtype=np.float64,
    )
    h_vec /= np.linalg.norm(h_vec)
    return cyl_center, h_vec


def _signed_azimuth_deg(
    vecs: np.ndarray,
    ref_dir: np.ndarray,
) -> np.ndarray:
    """Compute signed azimuth angles in ``[-180, +180]`` around ``+y`` relative to ref.

    Returns:
        Array of signed azimuth angles in degrees.
    """
    v = np.atleast_2d(np.asarray(vecs, dtype=np.float64))
    v_xz = np.column_stack([v[:, 0], np.zeros(len(v)), v[:, 2]])
    norms = np.linalg.norm(v_xz, axis=1, keepdims=True)
    v_unit = np.divide(v_xz, np.maximum(norms, 1e-12))
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cross_y = np.cross(ref_dir, v_unit) @ up
    dots = v_unit @ ref_dir
    return np.degrees(np.arctan2(cross_y, dots))


def _azimuth_coverage_pct(angles_deg: list[float] | np.ndarray) -> float:
    """Return % of ``NUM_AZIMUTH_BINS`` 15-deg azimuth bins occupied."""
    if len(angles_deg) == 0:
        return 0.0
    arr = np.asarray(angles_deg, dtype=np.float64)
    bins = np.floor(((arr + 180.0) % 360.0) / (360.0 / NUM_AZIMUTH_BINS)).astype(int)
    bins = np.clip(bins, 0, NUM_AZIMUTH_BINS - 1)
    return 100.0 * len(np.unique(bins)) / NUM_AZIMUTH_BINS


def short_exp_label(exp_name: str) -> str:
    """Create a concise benchmark label for subplot titles.

    Returns:
        Short benchmark string.
    """
    return (
        exp_name.replace("base_config_", "base_")
        .replace("randrot_noise_", "rr_noise_")
        .replace("randrot_", "rr_")
        .replace("10distinctobj", "10dist")
        .replace("10simobj", "10sim")
        .replace("_surf_agent", "_surf")
        .replace("_dist_agent", "_dist")
    )


# ---------------------------------------------------------------------------
# Experiment runner & logger
# ---------------------------------------------------------------------------


def run_and_log_condition(
    exp_name: str,
    ep_idx: int,
    *,
    required_symmetry_evidence: int = DEFAULT_RSE,
    object_name: str = "mug",
) -> dict[str, Any]:
    """Run one episode for one condition and log per-step rotation hypotheses.

    Returns:
        JSON-serializable dictionary of episode metadata and per-step records.
    """
    logging.disable(logging.WARNING)
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="experiment",
            overrides=[
                f"experiment={exp_name}",
                "logging=basic_warning_monty_runs",
                "+experiment.config.monty_config.learning_modules."
                f"learning_module_0.required_symmetry_evidence={required_symmetry_evidence}",
            ],
        )
    ep_cfg = copy.deepcopy(
        generate_parallel_eval_configs(
            cfg.experiment, cfg.experiment.config.logging.run_name
        )[ep_idx]
    )
    scratch = Path(tempfile.mkdtemp(prefix="rot_space_log_"))
    ep_cfg["config"]["logging"]["output_dir"] = scratch

    steps_log: list[dict[str, Any]] = []
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            with instantiate_experiment(ep_cfg) as exp:
                exp.save_state_dir = lambda output_dir=None: None  # noqa: ARG005
                lm = exp.model.learning_modules[0]
                orig_match = lm.matching_step
                handle_frame_cache: dict[str, Any] = {}
                mstep = {"n": 0}
                pending_jump = {"flag": False}

                def _get_handle_frame() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    if "frame" not in handle_frame_cache:
                        pivot = np.asarray(
                            exp.eval_env_interface.primary_target.position,
                            dtype=np.float64,
                        )
                        pts = np.asarray(
                            lm.graph_memory.get_locations_in_graph(
                                object_name, "patch"
                            ),
                            dtype=np.float64,
                        )
                        cyl_center, h_vec = _compute_mug_handle_frame(pts, pivot)
                        handle_frame_cache["frame"] = (pivot, cyl_center, h_vec)
                    return handle_frame_cache["frame"]

                def wrapped_match(ctx, percepts):
                    is_aap = any(p.is_absent_attended_percept() for p in percepts)
                    is_loc_only = (not is_aap) and all(
                        not p.process_features_in_lm for p in percepts if p.is_from_sm()
                    )
                    raw_sm = [
                        p
                        for p in exp.model.sensor_module_outputs
                        if p is not None and p.is_from_sm()
                    ]
                    raw_p = raw_sm[0] if raw_sm else None
                    raw_on_obj = (
                        bool(raw_p.get_on_object()) if raw_p is not None else False
                    )

                    pivot, cyl_center, h_vec = _get_handle_frame()
                    t_rot = Rotation.from_quat(
                        np.asarray(lm.primary_target_rotation_quat, dtype=np.float64)
                    )

                    # Raw sensor handle hit (radial distance from mug cylinder axis)
                    on_handle = False
                    sensor_r_mm = None
                    if raw_on_obj and raw_p is not None and raw_p.location is not None:
                        loc_m = (
                            t_rot.inv().apply(np.asarray(raw_p.location) - pivot)
                            - cyl_center
                        )
                        sensor_r_mm = float(
                            np.sqrt(loc_m[0] ** 2 + loc_m[2] ** 2) * 1000.0
                        )
                        on_handle = sensor_r_mm > 46.0

                    # Compute AAP tested azimuth in mug model frame
                    aap_azimuth_deg = None
                    if is_aap:
                        aap_p = next(
                            p for p in percepts if p.is_absent_attended_percept()
                        )
                        aap_m = (
                            t_rot.inv().apply(np.asarray(aap_p.location) - pivot)
                            - cyl_center
                        )
                        aap_azimuth_deg = float(_signed_azimuth_deg(aap_m, h_vec)[0])

                    res = orig_match(ctx, percepts)

                    if not is_loc_only:
                        mstep["n"] += 1
                        is_jump_step = pending_jump["flag"]
                        pending_jump["flag"] = bool(lm.gsg.output_goals())
                        hyps = lm._hypotheses.get(object_name)
                        poss_az: list[float] = []
                        poss_geo: list[float] = []
                        mlh_az = None
                        mlh_geo = None
                        n_hyps = 0
                        if hyps is not None and len(hyps.evidence) > 0:
                            n_hyps = len(hyps.evidence)
                            poss_ids = lm.get_possible_hypothesis_ids(object_name)
                            if len(poss_ids) > 0:
                                pred_rots = Rotation.from_quat(
                                    rotations_to_quats(
                                        np.asarray(hyps.poses)[poss_ids], invert=True
                                    )
                                )
                                rel_rots = t_rot.inv() * pred_rots
                                h_pred = rel_rots.apply(h_vec)
                                az_arr = _signed_azimuth_deg(h_pred, h_vec)
                                geo_arr = np.degrees(
                                    np.asarray(
                                        compute_pose_errors(pred_rots, t_rot)
                                    ).reshape(-1)
                                )
                                poss_az = [round(float(x), 2) for x in az_arr]
                                poss_geo = [round(float(x), 2) for x in geo_arr]

                            mlh_idx = int(np.argmax(hyps.evidence))
                            mlh_rot = Rotation.from_quat(
                                rotations_to_quats(
                                    np.asarray(hyps.poses)[mlh_idx : mlh_idx + 1],
                                    invert=True,
                                )
                            )[0]
                            h_mlh = (t_rot.inv() * mlh_rot).apply(h_vec)
                            mlh_az = round(
                                float(_signed_azimuth_deg(h_mlh, h_vec)[0]), 2
                            )
                            mlh_geo = round(
                                float(np.degrees(compute_pose_errors(mlh_rot, t_rot))),
                                2,
                            )

                        steps_log.append(
                            {
                                "mstep": mstep["n"],
                                "is_aap": is_aap,
                                "is_jump_step": is_jump_step,
                                "raw_on_obj": raw_on_obj,
                                "aap_azimuth_deg": (
                                    round(aap_azimuth_deg, 2)
                                    if aap_azimuth_deg is not None
                                    else None
                                ),
                                "on_handle": on_handle and (not is_aap),
                                "sensor_r_mm": (
                                    round(sensor_r_mm, 1)
                                    if sensor_r_mm is not None
                                    else None
                                ),
                                "n_hyps": n_hyps,
                                "n_poss": len(poss_az),
                                "coverage_pct": round(
                                    _azimuth_coverage_pct(poss_az), 2
                                ),
                                "mlh_azimuth_deg": mlh_az,
                                "mlh_geodesic_deg": mlh_geo,
                                "poss_azimuth_deg": poss_az,
                                "poss_geodesic_deg": poss_geo,
                            }
                        )
                    return res

                lm.matching_step = wrapped_match
                exp.run()
                row = pd.read_csv(scratch / "eval_stats.csv").iloc[0]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    return {
        "experiment": exp_name,
        "episode": ep_idx,
        "object_name": object_name,
        "required_symmetry_evidence": required_symmetry_evidence,
        "primary_performance": str(row["primary_performance"]),
        "monty_matching_steps": int(row["monty_matching_steps"]),
        "symmetry_detected": bool(row["symmetry_detected"]),
        "rotation_error_mlh": float(row["rotation_error_mlh"]),
        "rotation_error": float(row["rotation_error"]),
        "steps": steps_log,
    }


def load_or_run_episode_pair(
    exp_name: str,
    ep_idx: int,
    cache_dir: Path,
    *,
    required_symmetry_evidence: int = DEFAULT_RSE,
    rerun: bool = False,
) -> dict[str, Any]:
    """Load cached episode-pair JSON or run both Control and AAP and save it.

    Returns:
        Dictionary with keys ``"experiment"``, ``"episode"``, ``"control"``, ``"aap"``.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = (
        cache_dir / f"{exp_name}_ep{ep_idx}_rse{required_symmetry_evidence}.json"
    )
    if cache_file.exists() and not rerun:
        return json.loads(cache_file.read_text())

    print(
        f"Running & logging {exp_name} ep={ep_idx} "
        f"(rse={required_symmetry_evidence})..."
    )
    ctrl_data = run_and_log_condition(
        f"no_absent_attended_percept/{exp_name}",
        ep_idx,
        required_symmetry_evidence=required_symmetry_evidence,
    )
    aap_data = run_and_log_condition(
        exp_name,
        ep_idx,
        required_symmetry_evidence=required_symmetry_evidence,
    )
    payload = {
        "experiment": exp_name,
        "episode": ep_idx,
        "required_symmetry_evidence": required_symmetry_evidence,
        "control": ctrl_data,
        "aap": aap_data,
    }
    cache_file.write_text(json.dumps(payload))
    return payload


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _plot_single_trajectory(
    ax: plt.Axes,
    cond_data: dict[str, Any],
    *,
    max_step: int,
    is_aap_cond: bool,
    title: str,
    show_ylabel: bool,
    show_xlabel: bool,
) -> None:
    """Plot surviving handle-azimuth hypotheses over steps for one condition."""
    steps = cond_data["steps"]
    point_color = COLOR_AAP if is_aap_cond else COLOR_CTRL

    xs_all: list[int] = []
    ys_all: list[float] = []
    mlh_x: list[int] = []
    mlh_y: list[float] = []
    aap_x: list[int] = []
    aap_az: list[float] = []
    hdl_x: list[int] = []

    for s in steps:
        st = int(s["mstep"])
        azs = s["poss_azimuth_deg"]
        if azs:
            xs_all.extend([st] * len(azs))
            ys_all.extend(azs)
        if s["mlh_azimuth_deg"] is not None:
            mlh_x.append(st)
            mlh_y.append(float(s["mlh_azimuth_deg"]))
        if s["is_aap"]:
            aap_x.append(st)
            aap_az.append(
                float(s["aap_azimuth_deg"]) if s["aap_azimuth_deg"] is not None else 0.0
            )
        if s["on_handle"]:
            hdl_x.append(st)

    # True handle reference line (0 deg)
    ax.axhline(
        0.0, color=COLOR_HANDLE, linestyle="--", linewidth=1.0, alpha=0.65, zorder=1
    )

    # Surviving possible rotation hypotheses
    if xs_all:
        ax.scatter(
            xs_all,
            ys_all,
            s=5.5,
            color=point_color,
            alpha=0.22,
            edgecolors="none",
            rasterized=True,
            zorder=2,
        )

    # Handle-observation ticks along top edge
    if hdl_x:
        ax.scatter(
            hdl_x,
            [173.0] * len(hdl_x),
            marker="v",
            s=14,
            color=COLOR_HANDLE,
            alpha=0.80,
            edgecolors="none",
            zorder=5,
        )

    # AAP empty-space firing lines & exact tested empty-space azimuth ('X')
    for ax_st, az_val in zip(aap_x, aap_az, strict=True):
        ax.axvline(
            ax_st,
            color=COLOR_AAP_EVENT,
            linestyle=":",
            linewidth=1.15,
            alpha=0.85,
            zorder=4,
        )
        ax.scatter(
            [ax_st],
            [az_val],
            marker="X",
            s=42,
            color=COLOR_AAP_EVENT,
            edgecolors="white",
            linewidths=0.5,
            zorder=7,
        )

    # MLH azimuth trajectory (break line across wraparound jumps > 180 deg)
    if mlh_x:
        mx = np.asarray(mlh_x, dtype=float)
        my = np.asarray(mlh_y, dtype=float)
        breaks = np.where(np.abs(np.diff(my)) > 180.0)[0] + 1
        for seg_x, seg_y in zip(
            np.split(mx, breaks), np.split(my, breaks), strict=True
        ):
            ax.plot(
                seg_x,
                seg_y,
                color=COLOR_MLH,
                linewidth=1.0,
                alpha=0.65,
                zorder=3,
            )

    # Convergence marker line
    end_step = int(cond_data["monty_matching_steps"])
    ax.axvline(
        end_step,
        color=point_color,
        linestyle="-",
        linewidth=1.5,
        alpha=0.85,
        zorder=6,
    )
    if end_step < max_step:
        ax.axvspan(end_step, max_step + 2, color="#E2E8F0", alpha=0.38, zorder=0)

    ax.set_xlim(0, max_step + 2)
    ax.set_ylim(-185, 185)
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.tick_params(labelsize=9.5)
    if show_ylabel:
        ax.set_ylabel("Handle Azimuth\nError (°)", fontsize=10.0)
    else:
        ax.set_yticklabels([])
    if show_xlabel:
        ax.set_xlabel("Matching Step", fontsize=11.0)
    ax.set_title(title, fontsize=10.5, pad=6)


def plot_all_candidates_grid(
    pairs: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot side-by-side Control vs. AAP rotation-space trajectories for all episodes.

    Returns:
        Path to saved figure.
    """
    n = len(pairs)
    fig, axes = plt.subplots(
        n,
        2,
        figsize=(16.5, max(9.5, 2.35 * n + 1.8)),
        dpi=200,
        squeeze=False,
    )

    for r_idx, pair in enumerate(pairs):
        exp_lbl = short_exp_label(pair["experiment"])
        ep = pair["episode"]
        ctrl = pair["control"]
        aap = pair["aap"]
        max_step = max(
            int(ctrl["monty_matching_steps"]), int(aap["monty_matching_steps"])
        )
        saved = int(ctrl["monty_matching_steps"]) - int(aap["monty_matching_steps"])
        n_aaps = sum(1 for s in aap["steps"] if s["is_aap"])

        ctrl_title = (
            f"{exp_lbl} (ep {ep}) — Control: "
            f"{ctrl['monty_matching_steps']} steps, "
            f"MLH={ctrl['rotation_error_mlh']:.1f}°"
        )
        aap_title = (
            f"AAP ({n_aaps} AAPs, -{saved} steps): "
            f"{aap['monty_matching_steps']} steps, MLH={aap['rotation_error_mlh']:.1f}°"
        )

        _plot_single_trajectory(
            axes[r_idx, 0],
            ctrl,
            max_step=max_step,
            is_aap_cond=False,
            title=ctrl_title,
            show_ylabel=True,
            show_xlabel=(r_idx == n - 1),
        )
        _plot_single_trajectory(
            axes[r_idx, 1],
            aap,
            max_step=max_step,
            is_aap_cond=True,
            title=aap_title,
            show_ylabel=False,
            show_xlabel=(r_idx == n - 1),
        )

    handles = [
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=6.0,
            markerfacecolor=COLOR_CTRL,
            markeredgecolor="none",
            alpha=0.7,
            label="Control Surviving Hypotheses",
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=6.0,
            markerfacecolor=COLOR_AAP,
            markeredgecolor="none",
            alpha=0.7,
            label="AAP Surviving Hypotheses",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_MLH,
            linewidth=1.2,
            alpha=0.8,
            label="MLH Azimuth",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_AAP_EVENT,
            linestyle=":",
            marker="X",
            markersize=7.0,
            markerfacecolor=COLOR_AAP_EVENT,
            markeredgecolor="white",
            label="AAP Fired (X = Tested Empty-Space Azimuth)",
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="v",
            markersize=6.5,
            markerfacecolor=COLOR_HANDLE,
            markeredgecolor="none",
            label="True Mug Handle Observed (r > 46 mm)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_HANDLE,
            linestyle="--",
            linewidth=1.1,
            label="True Handle Orientation (0°)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.006),
    )

    fig.suptitle(
        "Mug Rotation Hypothesis Space Over Time: "
        "Control vs. Absent Attended Percepts (rse=40)",
        fontsize=13.5,
        y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.045, 1.0, 0.972])
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_coverage_summary(
    pairs: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot 360-deg rotation-space occupancy (%) over time across all episodes.

    Returns:
        Path to saved figure.
    """
    n = len(pairs)
    ncols = 4
    nrows = int(np.ceil((n + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(19.0, 4.1 * nrows + 0.8), dpi=200)
    ax_list = list(axes.flat)

    # Panel 0: Pooled mean coverage curve (carrying final converged coverage forward)
    ax0 = ax_list[0]
    global_max = max(
        max(
            int(p["control"]["monty_matching_steps"]),
            int(p["aap"]["monty_matching_steps"]),
        )
        for p in pairs
    )
    grid_x = np.arange(1, global_max + 1)
    ctrl_mat = np.zeros((n, len(grid_x)), dtype=float)
    aap_mat = np.zeros((n, len(grid_x)), dtype=float)

    for idx, pair in enumerate(pairs):
        for mat, key in ((ctrl_mat, "control"), (aap_mat, "aap")):
            steps = pair[key]["steps"]
            cov_by_step = {int(s["mstep"]): float(s["coverage_pct"]) for s in steps}
            last_cov = float(steps[-1]["coverage_pct"]) if steps else 0.0
            for t_i, st in enumerate(grid_x):
                mat[idx, t_i] = cov_by_step.get(
                    int(st), last_cov if st > len(steps) else 100.0
                )

    c_mean, c_sem = ctrl_mat.mean(axis=0), ctrl_mat.std(axis=0) / np.sqrt(n)
    a_mean, a_sem = aap_mat.mean(axis=0), aap_mat.std(axis=0) / np.sqrt(n)
    ax0.fill_between(
        grid_x, c_mean - c_sem, c_mean + c_sem, color=COLOR_CTRL, alpha=0.18
    )
    ax0.fill_between(
        grid_x, a_mean - a_sem, a_mean + a_sem, color=COLOR_AAP, alpha=0.20
    )
    ax0.plot(
        grid_x, c_mean, color=COLOR_CTRL, linewidth=2.0, label="Control (mean ± SEM)"
    )
    ax0.plot(grid_x, a_mean, color=COLOR_AAP, linewidth=2.2, label="AAP (mean ± SEM)")
    ax0.set_xlim(1, global_max)
    ax0.set_ylim(0, 108)
    ax0.tick_params(labelsize=10)
    ax0.set_title(f"Pooled Mean Across All {n} Episodes", fontsize=11.5, pad=6)
    ax0.set_xlabel("Matching Step", fontsize=10.5)
    ax0.set_ylabel("360° Rotation Space\nOccupied (% of 15° bins)", fontsize=10.5)
    ax0.legend(
        loc="upper right",
        fontsize=8.8,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
    )

    # Remaining panels: individual episodes
    for idx, pair in enumerate(pairs):
        ax = ax_list[idx + 1]
        ctrl = pair["control"]
        aap = pair["aap"]
        cx = [int(s["mstep"]) for s in ctrl["steps"]]
        cy = [float(s["coverage_pct"]) for s in ctrl["steps"]]
        ax_x = [int(s["mstep"]) for s in aap["steps"]]
        ax_y = [float(s["coverage_pct"]) for s in aap["steps"]]

        c_jx = [int(s["mstep"]) for s in ctrl["steps"] if s.get("is_jump_step")]
        c_jy = [
            float(s["coverage_pct"]) for s in ctrl["steps"] if s.get("is_jump_step")
        ]
        a_jx = [int(s["mstep"]) for s in aap["steps"] if s.get("is_jump_step")]
        a_jy = [float(s["coverage_pct"]) for s in aap["steps"] if s.get("is_jump_step")]
        aap_fire_x = [int(s["mstep"]) for s in aap["steps"] if s["is_aap"]]

        # Vertical dotted orange lines where an AAP fired
        for st in aap_fire_x:
            ax.axvline(
                st,
                color=COLOR_AAP_EVENT,
                linestyle=":",
                linewidth=1.1,
                alpha=0.75,
                zorder=2,
            )

        ax.plot(
            cx,
            cy,
            color=COLOR_CTRL,
            linewidth=1.7,
            label=f"Control ({ctrl['monty_matching_steps']} st)",
            zorder=3,
        )
        ax.plot(
            ax_x,
            ax_y,
            color=COLOR_AAP,
            linewidth=2.0,
            label=f"AAP ({aap['monty_matching_steps']} st)",
            zorder=4,
        )

        # Green circles on EVERY hypothesis-testing jump (Control and AAP)
        if c_jx:
            ax.scatter(
                c_jx,
                c_jy,
                marker="o",
                s=26,
                color=COLOR_HANDLE,
                edgecolors=COLOR_CTRL,
                linewidths=0.8,
                alpha=0.85,
                zorder=5,
            )
        if a_jx:
            ax.scatter(
                a_jx,
                a_jy,
                marker="o",
                s=30,
                color=COLOR_HANDLE,
                edgecolors=COLOR_AAP,
                linewidths=0.9,
                alpha=0.95,
                zorder=6,
            )

        # Convergence endpoints
        ax.scatter(
            [cx[-1]],
            [cy[-1]],
            marker="s",
            s=32,
            color=COLOR_CTRL,
            edgecolors="white",
            linewidths=0.6,
            zorder=7,
        )
        ax.scatter(
            [ax_x[-1]],
            [ax_y[-1]],
            marker="D",
            s=34,
            color=COLOR_AAP,
            edgecolors="white",
            linewidths=0.6,
            zorder=7,
        )

        ax.set_ylim(0, 108)
        ax.tick_params(labelsize=10)
        ax.set_title(
            f"{short_exp_label(pair['experiment'])} (ep {pair['episode']})",
            fontsize=11.0,
            pad=6,
        )
        ax.set_xlabel("Matching Step", fontsize=10.5)
        if (idx + 1) % ncols == 0:
            ax.set_ylabel("360° Space Occupied (%)", fontsize=10.5)
        ax.legend(
            loc="upper right",
            fontsize=8.5,
            frameon=True,
            facecolor="white",
            edgecolor="#cccccc",
            framealpha=0.95,
        )

    for extra_ax in ax_list[n + 1 :]:
        extra_ax.set_visible(False)

    legend_handles = [
        mlines.Line2D([], [], color=COLOR_CTRL, linewidth=2.0, label="Control"),
        mlines.Line2D([], [], color=COLOR_AAP, linewidth=2.2, label="AAP"),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=6.8,
            markerfacecolor=COLOR_HANDLE,
            markeredgecolor="#1E293B",
            markeredgewidth=0.8,
            label="Hypothesis-Testing Jump (Control or AAP)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_AAP_EVENT,
            linestyle=":",
            linewidth=1.3,
            label="Absent Attended Percept Step",
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="s",
            markersize=6.0,
            markerfacecolor=COLOR_CTRL,
            markeredgecolor="white",
            label="Control Converged",
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="D",
            markersize=6.0,
            markerfacecolor=COLOR_AAP,
            markeredgecolor="white",
            label="AAP Converged",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.008),
    )

    fig.suptitle(
        "Progressive Narrowing of the 360° Mug Handle-Azimuth Hypothesis Space (rse=40)",
        fontsize=13.5,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.945])
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def _extract_geodesic_series(
    cond_data: dict[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[int],
    list[float],
    list[int],
]:
    """Extract step-by-step MLH geodesic error, min/max breadth, and jump steps.

    Returns:
        Tuple ``(steps, mlh, geo_min, geo_max, jump_x, jump_y, aap_steps)``.
    """
    xs: list[int] = []
    mlh: list[float] = []
    gmin: list[float] = []
    gmax: list[float] = []
    jump_x: list[int] = []
    jump_y: list[float] = []
    aap_x: list[int] = []

    for s in cond_data["steps"]:
        st = int(s["mstep"])
        mlh_v = (
            float(s["mlh_geodesic_deg"])
            if s["mlh_geodesic_deg"] is not None
            else np.nan
        )
        geos = s["poss_geodesic_deg"]
        if geos:
            lo = float(min(geos))
            hi = float(max(geos))
            if not np.isnan(mlh_v):
                lo = min(lo, mlh_v)
                hi = max(hi, mlh_v)
        else:
            lo = hi = mlh_v
        xs.append(st)
        mlh.append(mlh_v)
        gmin.append(lo)
        gmax.append(hi)
        if s.get("is_jump_step"):
            jump_x.append(st)
            jump_y.append(mlh_v)
        if s.get("is_aap"):
            aap_x.append(st)

    return (
        np.asarray(xs, dtype=float),
        np.asarray(mlh, dtype=float),
        np.asarray(gmin, dtype=float),
        np.asarray(gmax, dtype=float),
        jump_x,
        jump_y,
        aap_x,
    )


def plot_geodesic_breadth_and_jumps(
    pairs: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot geodesic hypothesis breadth bands around MLH error with jump markers.

    Shows ``[min, max]`` geodesic error (w.r.t. GT) of surviving possible
    hypotheses as a transparent colored band, the MLH geodesic rotation error
    as the central line, and green circles at every hypothesis-testing jump for
    both Control and AAP.

    Returns:
        Path to saved figure.
    """
    n = len(pairs)
    ncols = 4
    nrows = int(np.ceil((n + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(19.5, 4.25 * nrows + 1.0), dpi=200)
    ax_list = list(axes.flat)

    # Panel 0: Pooled mean breadth & MLH error across all episodes
    ax0 = ax_list[0]
    global_max = max(
        max(
            int(p["control"]["monty_matching_steps"]),
            int(p["aap"]["monty_matching_steps"]),
        )
        for p in pairs
    )
    grid_x = np.arange(1, global_max + 1)
    c_mlh_mat = np.full((n, len(grid_x)), np.nan)
    c_min_mat = np.full((n, len(grid_x)), np.nan)
    c_max_mat = np.full((n, len(grid_x)), np.nan)
    a_mlh_mat = np.full((n, len(grid_x)), np.nan)
    a_min_mat = np.full((n, len(grid_x)), np.nan)
    a_max_mat = np.full((n, len(grid_x)), np.nan)

    for idx, pair in enumerate(pairs):
        for mats, key in (
            ((c_mlh_mat, c_min_mat, c_max_mat), "control"),
            ((a_mlh_mat, a_min_mat, a_max_mat), "aap"),
        ):
            xs, mlh, gmin, gmax, _, _, _ = _extract_geodesic_series(pair[key])
            by_st = {
                int(st): (m, lo, hi)
                for st, m, lo, hi in zip(xs, mlh, gmin, gmax, strict=True)
            }
            last_vals = (
                (float(mlh[-1]), float(gmin[-1]), float(gmax[-1]))
                if len(xs)
                else (np.nan, np.nan, np.nan)
            )
            for t_i, st in enumerate(grid_x):
                m_v, lo_v, hi_v = by_st.get(int(st), last_vals)
                mats[0][idx, t_i] = m_v
                mats[1][idx, t_i] = lo_v
                mats[2][idx, t_i] = hi_v

    ax0.fill_between(
        grid_x,
        np.nanmean(c_min_mat, axis=0),
        np.nanmean(c_max_mat, axis=0),
        color=COLOR_CTRL,
        alpha=0.18,
        zorder=1,
    )
    ax0.fill_between(
        grid_x,
        np.nanmean(a_min_mat, axis=0),
        np.nanmean(a_max_mat, axis=0),
        color=COLOR_AAP,
        alpha=0.22,
        zorder=2,
    )
    ax0.plot(
        grid_x,
        np.nanmean(c_mlh_mat, axis=0),
        color=COLOR_CTRL,
        linewidth=2.0,
        label="Control MLH (band: mean min-max)",
        zorder=4,
    )
    ax0.plot(
        grid_x,
        np.nanmean(a_mlh_mat, axis=0),
        color=COLOR_AAP,
        linewidth=2.2,
        label="AAP MLH (band: mean min-max)",
        zorder=5,
    )
    ax0.set_xlim(1, global_max)
    ax0.set_ylim(-4, 186)
    ax0.set_yticks([0, 45, 90, 135, 180])
    ax0.tick_params(labelsize=10)
    ax0.set_title(f"Pooled Mean Across All {n} Episodes", fontsize=11.5, pad=6)
    ax0.set_xlabel("Matching Step", fontsize=10.5)
    ax0.set_ylabel("Geodesic Rotation Error\nw.r.t. GT (°)", fontsize=10.5)
    ax0.legend(
        loc="upper right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
    )

    # Individual episode panels
    for idx, pair in enumerate(pairs):
        ax = ax_list[idx + 1]
        cx, c_mlh, c_lo, c_hi, c_jx, c_jy, _ = _extract_geodesic_series(pair["control"])
        ax_x, a_mlh, a_lo, a_hi, a_jx, a_jy, a_aap_x = _extract_geodesic_series(
            pair["aap"]
        )

        # Transparent geodesic hypothesis-space breadth bands
        ax.fill_between(
            cx, c_lo, c_hi, color=COLOR_CTRL, alpha=0.16, linewidth=0, zorder=1
        )
        ax.fill_between(
            ax_x, a_lo, a_hi, color=COLOR_AAP, alpha=0.22, linewidth=0, zorder=2
        )

        # Subtle vertical orange dotted lines where an AAP actually fired
        for st in a_aap_x:
            ax.axvline(
                st,
                color=COLOR_AAP_EVENT,
                linestyle=":",
                linewidth=1.0,
                alpha=0.65,
                zorder=3,
            )

        # Central MLH geodesic rotation error lines
        ax.plot(
            cx,
            c_mlh,
            color=COLOR_CTRL,
            linewidth=1.7,
            label=f"Control ({pair['control']['monty_matching_steps']} st)",
            zorder=4,
        )
        ax.plot(
            ax_x,
            a_mlh,
            color=COLOR_AAP,
            linewidth=2.0,
            label=f"AAP ({pair['aap']['monty_matching_steps']} st)",
            zorder=5,
        )

        # Green circles on EVERY hypothesis-testing jump (both Control and AAP)
        if c_jx:
            ax.scatter(
                c_jx,
                c_jy,
                marker="o",
                s=26,
                color=COLOR_HANDLE,
                edgecolors=COLOR_CTRL,
                linewidths=0.8,
                alpha=0.85,
                zorder=6,
            )
        if a_jx:
            ax.scatter(
                a_jx,
                a_jy,
                marker="o",
                s=30,
                color=COLOR_HANDLE,
                edgecolors=COLOR_AAP,
                linewidths=0.9,
                alpha=0.95,
                zorder=7,
            )

        # Convergence endpoint markers
        ax.scatter(
            [cx[-1]],
            [c_mlh[-1]],
            marker="s",
            s=32,
            color=COLOR_CTRL,
            edgecolors="white",
            linewidths=0.6,
            zorder=8,
        )
        ax.scatter(
            [ax_x[-1]],
            [a_mlh[-1]],
            marker="D",
            s=34,
            color=COLOR_AAP,
            edgecolors="white",
            linewidths=0.6,
            zorder=8,
        )

        ax.set_ylim(-4, 186)
        ax.set_yticks([0, 45, 90, 135, 180])
        ax.tick_params(labelsize=10)
        ax.set_title(
            f"{short_exp_label(pair['experiment'])} (ep {pair['episode']})",
            fontsize=11.0,
            pad=6,
        )
        ax.set_xlabel("Matching Step", fontsize=10.5)
        if (idx + 1) % ncols == 0:
            ax.set_ylabel("Geodesic Error (°)", fontsize=10.5)
        ax.legend(
            loc="upper right",
            fontsize=8.5,
            frameon=True,
            facecolor="white",
            edgecolor="#cccccc",
            framealpha=0.95,
        )

    for extra_ax in ax_list[n + 1 :]:
        extra_ax.set_visible(False)

    # Shared legend at bottom
    legend_handles = [
        mlines.Line2D(
            [], [], color=COLOR_CTRL, linewidth=2.0, label="Control MLH Error"
        ),
        mlines.Line2D([], [], color=COLOR_AAP, linewidth=2.2, label="AAP MLH Error"),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=COLOR_CTRL,
            alpha=0.22,
            label="Control Hypothesis Breadth (min-max geodesic)",
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=COLOR_AAP,
            alpha=0.26,
            label="AAP Hypothesis Breadth (min-max geodesic)",
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=6.8,
            markerfacecolor=COLOR_HANDLE,
            markeredgecolor="#1E293B",
            markeredgewidth=0.8,
            label="Hypothesis-Testing Jump (Control or AAP)",
        ),
        mlines.Line2D(
            [],
            [],
            color=COLOR_AAP_EVENT,
            linestyle=":",
            linewidth=1.3,
            label="Absent Attended Percept Step",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.008),
    )

    fig.suptitle(
        "Mug Geodesic Rotation Hypothesis Breadth & MLH Error Over Time "
        "(Control vs. AAP, rse=40)",
        fontsize=13.5,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.945])
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--episodes",
        type=str,
        default=None,
        help="Optional comma-separated '<experiment>:<episode>' pairs "
        "(defaults to the 8 strong mug rse=40 candidates).",
    )
    parser.add_argument(
        "--rse",
        type=int,
        default=DEFAULT_RSE,
        help="Value of required_symmetry_evidence (default: 40).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for logged episode JSONs and generated plots.",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Force re-running simulations even if cached JSON logs exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes:
        ep_list: list[tuple[str, int]] = []
        for tok in args.episodes.split(","):
            exp_s, idx_s = tok.strip().split(":")
            ep_list.append((exp_s.strip(), int(idx_s.strip())))
    else:
        ep_list = list(DEFAULT_EPISODES)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "logged_episodes"

    pairs = [
        load_or_run_episode_pair(
            exp_name,
            ep_idx,
            cache_dir,
            required_symmetry_evidence=args.rse,
            rerun=args.rerun,
        )
        for exp_name, ep_idx in ep_list
    ]

    fig1 = plot_all_candidates_grid(
        pairs, args.output_dir / "01_rotation_space_all_candidates.png"
    )
    fig2 = plot_coverage_summary(
        pairs, args.output_dir / "02_rotation_coverage_summary.png"
    )
    fig3 = plot_geodesic_breadth_and_jumps(
        pairs, args.output_dir / "03_geodesic_breadth_and_jumps.png"
    )

    print(f"\nLogged episode JSONs saved in: {cache_dir}")
    print(f"Saved figures:\n  - {fig1}\n  - {fig2}\n  - {fig3}")


if __name__ == "__main__":
    main()
