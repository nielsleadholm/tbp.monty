# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Per-episode geodesic hypothesis-space visualization (Control vs. AAP).

For each selected ``mug`` episode (``required_symmetry_evidence=40``), runs both
the offspring-only Control and AAP conditions, caches rich per-step telemetry to
JSON, and renders a standalone side-by-side PNG (Control on the left, AAP on the
right) showing:

* Each ``possible`` ``mug`` hypothesis as a semi-transparent point whose y-value
  is its geodesic rotation distance (0 deg to 180 deg) from ground truth.
* Standard hypothesis-testing jumps as blue vertical dashed lines.
* Absent Attended Percept (AAP) steps as pink vertical dashed lines with an
  ``X`` marker at the geodesic error of the MLH rotation that informed the jump.
* Newly spawned offspring hypotheses (``sample_offspring_on_goal``) in green.
* Pre-existing ``possible`` hypotheses affected/eliminated by an AAP in pink.
* Just-spawned offspring immediately affected/eliminated by an AAP in yellow.

The JSON cache logs both:
* ``all_affected``: every ``possible`` hypothesis hard-culled
  (``<= cull_radius``) or taper-penalized (``< max_match_distance``) on an AAP
  step (plus non-possible counts for completeness).
* ``dropped`` (Option A): ``possible`` hypotheses that were hard-culled OR
  taper-penalized out of the ``possible`` set on that AAP step.

Usage::

    .venv/bin/python \
        tools/AAP_scripts/plot_mug_geodesic_hypotheses.py
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import hydra
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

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

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = str((REPO_ROOT / "src" / "tbp" / "monty" / "conf").resolve())
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT.parent
    / "results"
    / "AAP_analysis"
    / "script_outputs"
    / "mug_geodesic_hypotheses"
)
DEFAULT_RSE = 40

# Same 8 mug (rse=40) episodes from the rotation-space analysis.
CANDIDATE_EPISODES: list[tuple[str, int, str]] = [
    ("base_10simobj_surf_agent", 100, "base_10sim_surf ep 100"),
    ("randrot_noise_10simobj_dist_agent", 80, "rr_noise_10sim_dist ep 80"),
    ("randrot_noise_10distinctobj_surf_agent", 0, "rr_noise_10dist_surf ep 0"),
    ("randrot_noise_10distinctobj_surf_agent", 60, "rr_noise_10dist_surf ep 60"),
    ("randrot_10distinctobj_surf_agent", 30, "rr_10dist_surf ep 30"),
    ("randrot_noise_10simobj_surf_agent", 50, "rr_noise_10sim_surf ep 50"),
    ("randrot_noise_10simobj_dist_agent", 40, "rr_noise_10sim_dist ep 40"),
    ("randrot_noise_77obj_surf_agent", 0, "rr_noise_77obj_surf ep 0"),
]

# Official TBP Scientific Notation Palette
TBP_BLUE = "#00a0df"
TBP_PINK = "#f737bd"
TBP_PURPLE = "#5d11bf"
TBP_GREEN = "#008e42"
TBP_GOLD = "#ffbe31"

COLOR_BASELINE = "#475569"  # neutral slate for semi-transparent possible hypotheses
COLOR_STD_JUMP = TBP_BLUE  # blue vertical dashed line for standard hyp test
COLOR_AAP_LINE = TBP_PINK  # pink vertical dashed line for AAP
COLOR_AAP_ELIM = TBP_PINK  # pink points for AAP-affected/eliminated hypotheses
COLOR_OFFSPRING = TBP_GREEN  # green points for new offspring hypotheses
COLOR_OFF_ELIM = TBP_GOLD  # gold points for offspring immediately hit by AAP
COLOR_OFF_ELIM_EDGE = "#854D0E"  # dark amber edge so gold is crisp on white
COLOR_AAP_MLH_X = TBP_PURPLE  # purple for informing MLH 'X' marker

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
# Geometry & AAP classification helpers
# ---------------------------------------------------------------------------


def _poses_geodesic_deg(
    poses: np.ndarray,
    indices: list[int] | np.ndarray,
    target_rot: Rotation,
) -> list[float]:
    """Return geodesic rotation errors (degrees) for selected hypothesis indices."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    if idx_arr.size == 0:
        return []
    pred_rots = Rotation.from_quat(rotations_to_quats(poses[idx_arr], invert=True))
    pose_errs = np.asarray(compute_pose_errors(pred_rots, target_rot)).reshape(-1)
    errs = np.degrees(pose_errs)
    return [round(float(x), 2) for x in errs]


def _mlh_geodesic_deg(mlh_dict: dict[str, Any], target_rot: Rotation) -> float | None:
    """Return geodesic rotation error (degrees) of an MLH dict vs. target_rot."""
    rot = mlh_dict.get("rotation")
    if rot is None:
        return None
    if isinstance(rot, Rotation):
        pred_rot = rot.inv()
    else:
        pred_rot = Rotation.from_matrix(np.asarray(rot, dtype=np.float64)).inv()
    err = float(np.degrees(compute_pose_errors(pred_rot, target_rot)))
    return round(err, 2)


def _classify_aap_step(
    *,
    tel: dict[str, Any],
    pre_poses: np.ndarray,
    pre_count: int,
    pre_poss_set: set[int],
    post_poss_set: set[int],
    prev_offspring_set: set[int],
    target_rot: Rotation,
) -> tuple[dict[str, list[float]], set[int]]:
    """Split AAP-affected pre-step hypotheses by offspring & possible membership.

    Returns:
        Tuple of ``(geo_buckets_dict, post_affected_poss_ids)``.
    """
    cull_ids = set(
        np.asarray(
            tel.get("absent_attended_percept_removed_ids", []),
            dtype=np.int64,
        ).tolist()
    )
    pen_ids = set(
        np.asarray(
            tel.get("absent_attended_percept_penalized_ids", []),
            dtype=np.int64,
        ).tolist()
    )

    surv_pre_to_post: dict[int, int] = {}
    post_i = 0
    for old_i in range(pre_count):
        if old_i not in cull_ids:
            surv_pre_to_post[old_i] = post_i
            post_i += 1

    idx_buckets: dict[str, list[int]] = {
        "aap_culled_poss_non_off_geo": [],
        "aap_culled_nonposs_non_off_geo": [],
        "aap_pen_drop_non_off_geo": [],
        "aap_pen_surv_non_off_geo": [],
        "aap_pen_nonposs_non_off_geo": [],
        "aap_culled_poss_off_geo": [],
        "aap_culled_nonposs_off_geo": [],
        "aap_pen_drop_off_geo": [],
        "aap_pen_surv_off_geo": [],
        "aap_pen_nonposs_off_geo": [],
    }
    post_affected_poss_ids: set[int] = set()

    for old_i in sorted(cull_ids):
        suffix = "off" if old_i in prev_offspring_set else "non_off"
        scope = "poss" if old_i in pre_poss_set else "nonposs"
        idx_buckets[f"aap_culled_{scope}_{suffix}_geo"].append(old_i)

    for old_i in sorted(pen_ids):
        suffix = "off" if old_i in prev_offspring_set else "non_off"
        new_i = surv_pre_to_post.get(old_i)
        in_post_poss = new_i is not None and new_i in post_poss_set
        if in_post_poss and new_i is not None:
            post_affected_poss_ids.add(new_i)
        if old_i not in pre_poss_set:
            idx_buckets[f"aap_pen_nonposs_{suffix}_geo"].append(old_i)
        elif in_post_poss:
            idx_buckets[f"aap_pen_surv_{suffix}_geo"].append(old_i)
        else:
            idx_buckets[f"aap_pen_drop_{suffix}_geo"].append(old_i)

    geo_buckets = {
        key: _poses_geodesic_deg(pre_poses, idxs, target_rot)
        for key, idxs in idx_buckets.items()
    }
    return geo_buckets, post_affected_poss_ids


def _empty_aap_buckets() -> dict[str, list[float]]:
    """Return an empty dictionary matching ``_classify_aap_step`` keys."""
    return {
        "aap_culled_poss_non_off_geo": [],
        "aap_culled_nonposs_non_off_geo": [],
        "aap_pen_drop_non_off_geo": [],
        "aap_pen_surv_non_off_geo": [],
        "aap_pen_nonposs_non_off_geo": [],
        "aap_culled_poss_off_geo": [],
        "aap_culled_nonposs_off_geo": [],
        "aap_pen_drop_off_geo": [],
        "aap_pen_surv_off_geo": [],
        "aap_pen_nonposs_off_geo": [],
    }


# ---------------------------------------------------------------------------
# Experiment runner & rich per-step logger
# ---------------------------------------------------------------------------


def _record_matching_step(
    *,
    lm: Any,
    object_name: str,
    mstep_num: int,
    is_aap: bool,
    pre_poses: np.ndarray | None,
    pre_count: int,
    pre_poss_set: set[int],
    jump_state: dict[str, Any],
    t_rot: Rotation,
) -> dict[str, Any]:
    """Build one per-step log record and advance ``jump_state`` in place.

    Returns:
        Step telemetry dictionary ready for JSON serialization.
    """
    was_jump = bool(jump_state["pending"])
    informing_mlh_geo = (
        jump_state["mlh_geo"] if was_jump else jump_state["last_goal_mlh_geo"]
    )
    informing_mlh_graph = (
        jump_state["mlh_graph"] if was_jump else jump_state["last_goal_mlh_graph"]
    )
    prev_offspring_set: set[int] = (
        set(jump_state["offspring_ids"]) if was_jump else set()
    )

    hyps = lm._hypotheses.get(object_name)
    tel = lm.hypotheses_updater_telemetry.get(object_name) or {}

    emitted_goal = bool(lm.gsg is not None and lm.gsg.output_goals())
    raw_off_added = tel.get("offspring_added_ids") if emitted_goal else None
    new_off_ids: set[int] = (
        set(np.asarray(raw_off_added, dtype=np.int64).tolist())
        if raw_off_added is not None and len(raw_off_added) > 0
        else set()
    )

    post_poses = (
        np.asarray(hyps.poses, dtype=np.float64)
        if (hyps is not None and hyps.count > 0)
        else np.empty((0, 3, 3), dtype=np.float64)
    )
    post_poss_all = (
        lm.get_possible_hypothesis_ids(object_name).tolist()
        if (hyps is not None and hyps.count > 0)
        else []
    )
    post_poss_set = set(post_poss_all)

    new_off_all_geo = _poses_geodesic_deg(post_poses, sorted(new_off_ids), t_rot)
    new_off_poss_geo = _poses_geodesic_deg(
        post_poses, sorted(new_off_ids & post_poss_set), t_rot
    )

    if is_aap and pre_poses is not None and pre_count > 0:
        aap_buckets, post_affected_poss_ids = _classify_aap_step(
            tel=tel,
            pre_poses=pre_poses,
            pre_count=pre_count,
            pre_poss_set=pre_poss_set,
            post_poss_set=post_poss_set,
            prev_offspring_set=prev_offspring_set,
            target_rot=t_rot,
        )
    else:
        aap_buckets = _empty_aap_buckets()
        post_affected_poss_ids = set()

    baseline_poss_ids = sorted(post_poss_set - new_off_ids)
    baseline_poss_excl_aap_ids = sorted(
        post_poss_set - new_off_ids - post_affected_poss_ids
    )
    baseline_poss_geo = _poses_geodesic_deg(post_poses, baseline_poss_ids, t_rot)
    baseline_poss_excl_aap_geo = _poses_geodesic_deg(
        post_poses, baseline_poss_excl_aap_ids, t_rot
    )

    mlh_geo = None
    if hyps is not None and hyps.count > 0:
        mlh_idx = int(np.argmax(hyps.evidence))
        mlh_geo = _poses_geodesic_deg(post_poses, [mlh_idx], t_rot)[0]

    # Advance jump state for the next non-location-only step
    if emitted_goal:
        cur_mlh = lm.current_mlh or {}
        mlh_g = cur_mlh.get("graph_id")
        g_err = _mlh_geodesic_deg(cur_mlh, t_rot)
        jump_state["pending"] = True
        jump_state["mlh_geo"] = g_err
        jump_state["mlh_graph"] = mlh_g
        jump_state["offspring_ids"] = set(new_off_ids)
        jump_state["last_goal_mlh_geo"] = g_err
        jump_state["last_goal_mlh_graph"] = mlh_g
    else:
        jump_state["pending"] = False
        jump_state["mlh_geo"] = None
        jump_state["mlh_graph"] = None
        jump_state["offspring_ids"] = set()

    record: dict[str, Any] = {
        "mstep": mstep_num,
        "is_aap": bool(is_aap),
        "is_std_jump": bool(was_jump and not is_aap),
        "was_jump": bool(was_jump),
        "emitted_goal": bool(emitted_goal),
        "informing_mlh_geo": informing_mlh_geo if is_aap else None,
        "informing_mlh_graph": informing_mlh_graph if is_aap else None,
        "n_hyps": int(hyps.count) if hyps is not None else 0,
        "n_poss": len(post_poss_all),
        "mlh_geo": mlh_geo,
        "baseline_poss_geo": baseline_poss_geo,
        "baseline_poss_excl_aap_geo": baseline_poss_excl_aap_geo,
        "new_offspring_all_geo": new_off_all_geo,
        "new_offspring_poss_geo": new_off_poss_geo,
    }
    record.update(aap_buckets)
    return record


def run_and_log_condition(
    exp_name: str,
    ep_idx: int,
    *,
    required_symmetry_evidence: int = DEFAULT_RSE,
    object_name: str = "mug",
) -> dict[str, Any]:
    """Run one episode for one condition and log per-step geodesic telemetry.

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
                "learning_module_0."
                f"required_symmetry_evidence={required_symmetry_evidence}",
            ],
        )
    ep_cfg = copy.deepcopy(
        generate_parallel_eval_configs(
            cfg.experiment, cfg.experiment.config.logging.run_name
        )[ep_idx]
    )
    scratch = Path(tempfile.mkdtemp(prefix="geo_hyp_log_"))
    ep_cfg["config"]["logging"]["output_dir"] = scratch

    steps_log: list[dict[str, Any]] = []
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            with instantiate_experiment(ep_cfg) as exp:
                exp.save_state_dir = lambda output_dir=None: None  # noqa: ARG005
                lm = exp.model.learning_modules[0]
                orig_match = lm.matching_step
                mstep = {"n": 0}
                jump_state: dict[str, Any] = {
                    "pending": False,
                    "mlh_geo": None,
                    "mlh_graph": None,
                    "offspring_ids": set(),
                    "last_goal_mlh_geo": None,
                    "last_goal_mlh_graph": None,
                }

                def wrapped_match(ctx, percepts):
                    is_aap = any(p.is_absent_attended_percept() for p in percepts)
                    is_loc_only = (not is_aap) and all(
                        not p.process_features_in_lm for p in percepts if p.is_from_sm()
                    )
                    t_rot = Rotation.from_quat(
                        np.asarray(lm.primary_target_rotation_quat, dtype=np.float64)
                    )

                    pre_hyps = lm._hypotheses.get(object_name)
                    pre_poses: np.ndarray | None = None
                    pre_poss_set: set[int] = set()
                    pre_count = 0
                    if pre_hyps is not None and pre_hyps.count > 0:
                        pre_count = int(pre_hyps.count)
                        pre_poses = np.asarray(pre_hyps.poses, dtype=np.float64).copy()
                        pre_poss_set = set(
                            lm.get_possible_hypothesis_ids(object_name).tolist()
                        )

                    res = orig_match(ctx, percepts)

                    if not is_loc_only:
                        mstep["n"] += 1
                        steps_log.append(
                            _record_matching_step(
                                lm=lm,
                                object_name=object_name,
                                mstep_num=mstep["n"],
                                is_aap=is_aap,
                                pre_poses=pre_poses,
                                pre_count=pre_count,
                                pre_poss_set=pre_poss_set,
                                jump_state=jump_state,
                                t_rot=t_rot,
                            )
                        )

                    return res

                lm.matching_step = wrapped_match
                exp.run()

                final_rot_err = steps_log[-1]["mlh_geo"] if steps_log else None
                result_meta = {
                    "exp_name": exp_name,
                    "ep_idx": ep_idx,
                    "n_matching_steps": len(steps_log),
                    "terminal_state": str(lm.terminal_state),
                    "final_mlh_geo": final_rot_err,
                    "n_aaps": sum(1 for s in steps_log if s["is_aap"]),
                    "n_std_jumps": sum(1 for s in steps_log if s["is_std_jump"]),
                    "steps": steps_log,
                }
    finally:
        for p in sorted(scratch.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink(missing_ok=True)
            elif p.is_dir():
                p.rmdir()
        if scratch.exists():
            scratch.rmdir()

    return result_meta


def load_or_log_episode(
    exp_name: str,
    ep_idx: int,
    cache_dir: Path,
    *,
    required_symmetry_evidence: int = DEFAULT_RSE,
    force_rerun: bool = False,
) -> dict[str, Any]:
    """Load cached Control + AAP geodesic logs, or run and cache them.

    Returns:
        Dictionary containing ``control`` and ``aap`` step logs and metadata.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = (
        cache_dir / f"{exp_name}_ep{ep_idx}_rse{required_symmetry_evidence}.json"
    )
    if cache_file.exists() and not force_rerun:
        return json.loads(cache_file.read_text())

    print(f"  Running Control: no_absent_attended_percept/{exp_name} ep {ep_idx} ...")
    ctrl = run_and_log_condition(
        f"no_absent_attended_percept/{exp_name}",
        ep_idx,
        required_symmetry_evidence=required_symmetry_evidence,
    )
    print(
        f"    -> {ctrl['n_matching_steps']} steps, "
        f"{ctrl['n_std_jumps']} std jumps, final MLH err={ctrl['final_mlh_geo']}°"
    )

    print(f"  Running AAP    : {exp_name} ep {ep_idx} ...")
    aap = run_and_log_condition(
        exp_name,
        ep_idx,
        required_symmetry_evidence=required_symmetry_evidence,
    )
    print(
        f"    -> {aap['n_matching_steps']} steps, "
        f"{aap['n_aaps']} AAPs, {aap['n_std_jumps']} std jumps, "
        f"final MLH err={aap['final_mlh_geo']}°"
    )

    payload = {
        "exp_name": exp_name,
        "ep_idx": ep_idx,
        "required_symmetry_evidence": required_symmetry_evidence,
        "control": ctrl,
        "aap": aap,
    }
    cache_file.write_text(json.dumps(payload))
    return payload


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _extract_aap_points(
    step: dict[str, Any],
    *,
    aap_mode: str,
) -> tuple[list[float], list[float]]:
    """Return ``(pink_non_off_geo, yellow_off_geo)`` for ``possible`` AAP hits.

    Args:
        step: Per-step dictionary from the JSON log.
        aap_mode: Either ``"all_affected"`` (all ``possible`` hypotheses culled
            or taper-penalized by the AAP) or ``"dropped"`` (Option A:
            ``possible`` hypotheses hard-culled or taper-penalized out of
            ``possible`` on that step).

    Returns:
        Tuple of ``(non_offspring_geos, offspring_geos)``.
    """
    if aap_mode == "dropped":
        pink = step["aap_culled_poss_non_off_geo"] + step["aap_pen_drop_non_off_geo"]
        yellow = step["aap_culled_poss_off_geo"] + step["aap_pen_drop_off_geo"]
        return pink, yellow

    # Default: "all_affected" (all possible hypotheses culled or taper-penalized)
    pink = (
        step["aap_culled_poss_non_off_geo"]
        + step["aap_pen_drop_non_off_geo"]
        + step["aap_pen_surv_non_off_geo"]
    )
    yellow = (
        step["aap_culled_poss_off_geo"]
        + step["aap_pen_drop_off_geo"]
        + step["aap_pen_surv_off_geo"]
    )
    return pink, yellow


def _plot_condition_panel(
    ax: plt.Axes,
    cond_data: dict[str, Any],
    *,
    title: str,
    max_x: int,
    aap_mode: str,
) -> None:
    """Plot one condition (Control or AAP) on ``ax``."""
    steps = cond_data["steps"]

    base_x: list[int] = []
    base_y: list[float] = []
    off_x: list[int] = []
    off_y: list[float] = []
    pink_x: list[int] = []
    pink_y: list[float] = []
    yellow_x: list[int] = []
    yellow_y: list[float] = []

    std_jump_steps: list[int] = []
    aap_steps: list[int] = []
    aap_mlh_x: list[int] = []
    aap_mlh_y: list[float] = []

    for s in steps:
        t = int(s["mstep"])
        if s["is_std_jump"]:
            std_jump_steps.append(t)
        if s["is_aap"]:
            aap_steps.append(t)
            if s["informing_mlh_geo"] is not None:
                aap_mlh_x.append(t)
                aap_mlh_y.append(float(s["informing_mlh_geo"]))

        if s["is_aap"] and aap_mode == "all_affected":
            b_geos = s["baseline_poss_excl_aap_geo"]
        else:
            b_geos = s["baseline_poss_geo"]
        if b_geos:
            base_x.extend([t] * len(b_geos))
            base_y.extend(b_geos)

        off_geos = s["new_offspring_poss_geo"]
        if off_geos:
            off_x.extend([t] * len(off_geos))
            off_y.extend(off_geos)

        if s["is_aap"]:
            p_geos, y_geos = _extract_aap_points(s, aap_mode=aap_mode)
            if p_geos:
                pink_x.extend([t] * len(p_geos))
                pink_y.extend(p_geos)
            if y_geos:
                yellow_x.extend([t] * len(y_geos))
                yellow_y.extend(y_geos)

    for t in std_jump_steps:
        ax.axvline(
            t,
            color=COLOR_STD_JUMP,
            linestyle="--",
            linewidth=1.15,
            alpha=0.55,
            zorder=2,
        )
    for t in aap_steps:
        ax.axvline(
            t,
            color=COLOR_AAP_LINE,
            linestyle="--",
            linewidth=1.45,
            alpha=0.75,
            zorder=2,
        )

    # 1) Baseline possible hypotheses (semi-transparent)
    if base_x:
        ax.scatter(
            base_x,
            base_y,
            s=12,
            color=COLOR_BASELINE,
            alpha=0.25,
            edgecolors="none",
            rasterized=True,
            zorder=3,
        )

    # 2) New offspring hypotheses (green) -- plotted after baseline
    if off_x:
        ax.scatter(
            off_x,
            off_y,
            s=18,
            color=COLOR_OFFSPRING,
            alpha=0.72,
            edgecolors="#065F46",
            linewidths=0.25,
            zorder=4,
        )

    # 3) Pre-existing possible hypotheses affected/eliminated by AAP (pink)
    if pink_x:
        ax.scatter(
            pink_x,
            pink_y,
            s=22,
            color=COLOR_AAP_ELIM,
            alpha=0.84,
            edgecolors="#9D174D",
            linewidths=0.3,
            zorder=5,
        )

    # 4) Offspring immediately affected/eliminated by AAP (yellow)
    if yellow_x:
        ax.scatter(
            yellow_x,
            yellow_y,
            s=24,
            color=COLOR_OFF_ELIM,
            alpha=0.92,
            edgecolors=COLOR_OFF_ELIM_EDGE,
            linewidths=0.55,
            zorder=6,
        )

    # 5) AAP informing MLH rotation 'X' markers
    if aap_mlh_x:
        ax.scatter(
            aap_mlh_x,
            aap_mlh_y,
            s=95,
            marker="X",
            color=COLOR_AAP_MLH_X,
            edgecolors="white",
            linewidths=0.9,
            zorder=8,
        )

    end_step = cond_data["n_matching_steps"]
    ax.axvline(
        end_step + 0.4,
        color="#0F172A",
        linestyle="-",
        linewidth=1.1,
        alpha=0.35,
        zorder=2,
    )

    ax.set_xlim(0, max_x + 2)
    ax.set_ylim(-5, 185)
    ax.set_yticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_yticklabels(["0°", "30°", "60°", "90°", "120°", "150°", "180°"], fontsize=10)
    ax.tick_params(axis="x", labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Matching Step", fontsize=11.5)
    ax.set_title(title, fontsize=11.5, pad=8)


def plot_episode_pair(
    ep_data: dict[str, Any],
    label: str,
    out_path: Path,
    *,
    aap_mode: str = "all_affected",
) -> None:
    """Save a standalone side-by-side Control vs. AAP PNG for one episode."""
    ctrl = ep_data["control"]
    aap = ep_data["aap"]
    max_x = max(ctrl["n_matching_steps"], aap["n_matching_steps"])

    fig, (ax_ctrl, ax_aap) = plt.subplots(
        1,
        2,
        figsize=(14.5, 5.4),
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )

    ctrl_title = (
        f"Control (No AAP) — {ctrl['n_matching_steps']} steps  |  "
        f"{ctrl['n_std_jumps']} hyp-test jumps  |  "
        f"final MLH err: {ctrl['final_mlh_geo']:.1f}°"
    )
    aap_title = (
        f"AAP — {aap['n_matching_steps']} steps  |  "
        f"{aap['n_aaps']} AAP{'s' if aap['n_aaps'] != 1 else ''}, "
        f"{aap['n_std_jumps']} std jumps  |  "
        f"final MLH err: {aap['final_mlh_geo']:.1f}°"
    )

    _plot_condition_panel(
        ax_ctrl, ctrl, title=ctrl_title, max_x=max_x, aap_mode=aap_mode
    )
    _plot_condition_panel(
        ax_aap, aap, title=aap_title, max_x=max_x, aap_mode=aap_mode
    )

    ax_ctrl.set_ylabel(
        "Geodesic Distance from Ground-Truth Rotation",
        fontsize=11.5,
    )

    aap_label = (
        "AAP-affected hypotheses (culled + penalized)"
        if aap_mode == "all_affected"
        else "AAP-eliminated hypotheses (culled + dropped from possible)"
    )
    off_elim_label = (
        "Offspring immediately affected by AAP"
        if aap_mode == "all_affected"
        else "Offspring immediately eliminated by AAP"
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_BASELINE,
            markeredgecolor="none",
            alpha=0.55,
            markersize=6.5,
            label="Possible mug hypotheses (baseline)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_OFFSPRING,
            markeredgecolor="#065F46",
            markersize=6.5,
            label="New offspring hypotheses (on goal)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_AAP_ELIM,
            markeredgecolor="#9D174D",
            markersize=6.8,
            label=aap_label,
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_OFF_ELIM,
            markeredgecolor=COLOR_OFF_ELIM_EDGE,
            markersize=7.0,
            label=off_elim_label,
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_STD_JUMP,
            linestyle="--",
            linewidth=1.4,
            label="Standard hypothesis test",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_AAP_LINE,
            linestyle="--",
            linewidth=1.6,
            label="AAP step",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="none",
            markerfacecolor=COLOR_AAP_MLH_X,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9.5,
            label="MLH rotation informing AAP jump",
        ),
    ]

    fig.suptitle(
        f"Mug Hypothesis-Space Geodesic Error Over Time: {label} (rse=40)",
        fontsize=13.0,
        y=0.985,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=9.0,
    )
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.06, right=0.985)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Log and plot per-episode geodesic hypothesis-space trajectories "
            "(Control vs. AAP side-by-side)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--rse",
        type=int,
        default=DEFAULT_RSE,
        help=f"required_symmetry_evidence value (default: {DEFAULT_RSE})",
    )
    parser.add_argument(
        "--aap-mode",
        choices=["all_affected", "dropped"],
        default="all_affected",
        help=(
            "Which possible hypotheses to color pink/yellow on AAP steps: "
            "'all_affected' (culled + all taper-penalized, default) or "
            "'dropped' (Option A: culled + taper-penalized out of possible)."
        ),
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Re-run simulations even if cached JSON logs exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = args.output_dir / "logged_episodes"
    suffix = "" if args.aap_mode == "all_affected" else f"_{args.aap_mode}"

    print(
        f"Generating {len(CANDIDATE_EPISODES)} per-episode PNGs "
        f"(rse={args.rse}, aap_mode={args.aap_mode}) -> {args.output_dir}"
    )
    for idx, (exp_name, ep_idx, label) in enumerate(CANDIDATE_EPISODES, start=1):
        print(f"\n[{idx}/{len(CANDIDATE_EPISODES)}] {label}")
        ep_data = load_or_log_episode(
            exp_name,
            ep_idx,
            cache_dir,
            required_symmetry_evidence=args.rse,
            force_rerun=args.force_rerun,
        )

        for s in ep_data["aap"]["steps"]:
            if s["is_aap"]:
                p_all, y_all = _extract_aap_points(s, aap_mode="all_affected")
                p_drop, y_drop = _extract_aap_points(s, aap_mode="dropped")
                print(
                    f"    AAP mstep={s['mstep']:2d} "
                    f"(mlh_geo={s['informing_mlh_geo']}°, "
                    f"graph={s['informing_mlh_graph']}): "
                    f"all_affected=[pink={len(p_all)}, yellow={len(y_all)}]  "
                    f"dropped(OptA)=[pink={len(p_drop)}, yellow={len(y_drop)}]"
                )

        out_png = args.output_dir / f"{idx:02d}_{exp_name}_ep{ep_idx}{suffix}.png"
        plot_episode_pair(ep_data, label, out_png, aap_mode=args.aap_mode)
        print(f"  Saved: {out_png}")


if __name__ == "__main__":
    main()
