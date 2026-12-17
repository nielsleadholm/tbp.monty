# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Step-by-step diagnostic tracer for null-observation failure cases.

Replays specific episode indices under both the Offspring Control and
Null Observations + Offspring conditions with lightweight runtime hooks on:
  - ``TopDownAbsentAttendedPerceptPolicy.__call__`` (hit / occluded / miss, all 7 SM
    locations & on_object flags, distances to top-down voxel center, ray geometry)
  - ``BurstSamplingHypothesesUpdater.process_absent_attended_percept`` (exact pre/post
    evidence, culled/penalized/clamped counts, and nearest-node distances for the
    ground-truth object and the predicted/MLH object)
  - ``EvidenceGraphLM.matching_step`` (per-step MLH, GT evidence & rank, goal
    proposals, motor-only step counts between goal and evaluation)

Does NOT modify any library source files; all instrumentation is done via
monkey-patching on the instantiated objects within this script.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import OmegaConf

from tbp.monty.frameworks.run_env import setup_env

setup_env()

from scipy.spatial.transform import Rotation as ScipyRotation

from tbp.monty.frameworks.run_parallel import generate_parallel_eval_configs  # noqa: E402
from tbp.monty.hydra import instantiate_experiment  # noqa: E402

CONF_DIR = str(Path(__file__).resolve().parents[2] / "src/tbp/monty/conf")


def _min_pose_error_deg(poses: np.ndarray, euler_deg) -> tuple[float, int]:
    """Compute minimum rotation error (deg) among a set of hypothesis poses."""
    if len(poses) == 0 or euler_deg is None:
        return float("nan"), -1
    target_mat = ScipyRotation.from_euler(
        "xyz", np.asarray(euler_deg, dtype=float), degrees=True
    ).as_matrix()
    # poses has shape (H, 3, 3) representing object->world or world->object
    # Check both R and R.T to match Monty's convention cleanly
    best_err = 999.0
    best_idx = -1
    for i in range(len(poses)):
        tr = float(np.trace(poses[i] @ target_mat))
        cos_theta = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
        err = float(np.degrees(np.arccos(cos_theta)))
        if err < best_err:
            best_err = err
            best_idx = i
    return best_err, best_idx


def run_traced_episode(
    experiment_name: str,
    episode_idx: int,
    output_root: Path,
) -> dict[str, Any]:
    """Instantiate and run a single episode with full null-obs diagnostics."""
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="experiment",
            overrides=[
                f"experiment={experiment_name}",
                "logging=basic_warning_monty_runs",
                f"experiment.config.logging.output_dir={output_root}",
            ],
        )

    run_name = cfg.experiment.config.logging.run_name
    eval_configs = generate_parallel_eval_configs(cfg.experiment, run_name)
    ep_cfg = eval_configs[episode_idx]
    out_dir = Path(ep_cfg["config"]["logging"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    exp = instantiate_experiment(ep_cfg)

    trace: dict[str, Any] = {
        "experiment": experiment_name,
        "episode": episode_idx,
        "events": [],
        "null_policy_evals": [],
        "null_lm_updates": [],
        "step_timeline": [],
    }

    with exp:
        lm = exp.model.learning_modules[0]
        attn = exp.model._attention_system
        updater = lm.hypotheses_updater
        displacer = updater._hypotheses_displacer

        # Track goal proposals and motor-only steps between proposal and attend
        state = {
            "matching_step_idx": 0,
            "monty_step_idx": 0,
            "motor_only_since_goal": 0,
            "last_goal_info": None,
            "pending_null_eval": None,
        }

        # Hook aggregate_sensory_inputs to track monty_step & motor_only_step
        orig_agg = exp.model.aggregate_sensory_inputs

        def wrapped_agg(ctx, observations, proprioceptive_state):
            state["monty_step_idx"] += 1
            if exp.model.is_motor_only_step and state["last_goal_info"] is not None:
                state["motor_only_since_goal"] += 1
            return orig_agg(ctx, observations, proprioceptive_state)

        exp.model.aggregate_sensory_inputs = wrapped_agg

        # Hook TopDownAbsentAttendedPerceptPolicy if present
        null_policy = getattr(attn, "_absent_attended_percept_policy", None)
        if null_policy is not None and hasattr(null_policy, "_is_occluded"):
            orig_policy_call = null_policy.__call__

            def wrapped_policy_call(
                voxel_grid, percepts, telemetry=None, sensor_positions=None
            ):
                td = voxel_grid.top_down_voxels()
                eval_record = None
                if not td.empty:
                    target = td["weight"].idxmax()
                    weight = float(td.loc[target, "weight"])
                    center = voxel_grid.voxel_centers([target])[0]
                    vsize = float(voxel_grid.voxel_size)

                    sm_details = []
                    for p in percepts:
                        if p is None or not p.is_from_sm():
                            continue
                        loc = (
                            np.asarray(p.location, dtype=float)
                            if p.location is not None
                            else None
                        )
                        dist_to_center = (
                            float(np.linalg.norm(loc - center))
                            if loc is not None
                            else None
                        )
                        in_td = (
                            bool(
                                voxel_grid.top_down_at_points(
                                    np.array([loc], dtype=np.float64)
                                )[0]
                            )
                            if loc is not None
                            else False
                        )
                        cam = (
                            np.asarray(sensor_positions[p.sender_id], dtype=float)
                            if sensor_positions and p.sender_id in sensor_positions
                            else None
                        )
                        z_obs = None
                        d_goal = None
                        perp_dist = None
                        if cam is not None and loc is not None:
                            to_goal = center - cam
                            d_goal = float(np.linalg.norm(to_goal))
                            if d_goal > 1e-9:
                                ray_dir = to_goal / d_goal
                                to_obs = loc - cam
                                z_obs = float(np.dot(to_obs, ray_dir))
                                perp_dist = float(
                                    np.linalg.norm(to_obs - z_obs * ray_dir)
                                )
                        sm_details.append(
                            {
                                "sender_id": p.sender_id,
                                "on_object": bool(p.get_on_object()),
                                "process_features": bool(p.process_features_in_lm),
                                "loc": loc.tolist() if loc is not None else None,
                                "dist_to_td_center_mm": (
                                    round(dist_to_center * 1000, 2)
                                    if dist_to_center is not None
                                    else None
                                ),
                                "in_td_voxel": in_td,
                                "d_goal_mm": (
                                    round(d_goal * 1000, 2)
                                    if d_goal is not None
                                    else None
                                ),
                                "z_obs_mm": (
                                    round(z_obs * 1000, 2)
                                    if z_obs is not None
                                    else None
                                ),
                                "perp_dist_mm": (
                                    round(perp_dist * 1000, 2)
                                    if perp_dist is not None
                                    else None
                                ),
                            }
                        )

                    res = orig_policy_call(
                        voxel_grid, percepts, telemetry, sensor_positions
                    )
                    # Determine outcome from telemetry or result
                    telem_ev = (
                        telemetry._absent_attended_percepts[-1]
                        if telemetry is not None and telemetry._absent_attended_percepts
                        else {}
                    )
                    eval_record = {
                        "monty_step": state["monty_step_idx"],
                        "matching_step_before": state["matching_step_idx"],
                        "motor_only_steps_since_goal": state["motor_only_since_goal"],
                        "goal_info": state["last_goal_info"],
                        "voxel_size_mm": round(vsize * 1000, 2),
                        "num_td_voxels": len(td),
                        "target_center": [round(x, 5) for x in center.tolist()],
                        "weight": round(weight, 4),
                        "hit": bool(telem_ev.get("hit", False)),
                        "occluded": bool(telem_ev.get("occluded", False)),
                        "emitted_null": res is not None,
                        "sm_details": sm_details,
                    }
                    trace["null_policy_evals"].append(eval_record)
                    state["pending_null_eval"] = eval_record
                    state["last_goal_info"] = None
                    state["motor_only_since_goal"] = 0
                    return res
                return orig_policy_call(
                    voxel_grid, percepts, telemetry, sensor_positions
                )

            attn._absent_attended_percept_policy = wrapped_policy_call

        # Hook process_absent_attended_percept on updater
        orig_proc_null = updater.process_absent_attended_percept

        def wrapped_proc_null(hypotheses, graph_id, input_channel, cull_distance=None):
            # Capture GT object name from experiment
            gt_obj = exp.eval_env_interface.primary_target.object_name
            target_rot = exp.eval_env_interface.primary_target.euler_rotation
            mlh_before = lm.current_mlh["graph_id"] if lm.current_mlh else None

            pre_info = None
            if (
                input_channel in updater.graph_memory.get_input_channels_in_graph(graph_id)
                and hypotheses.count > 0
                and graph_id in (gt_obj, mlh_before)
            ):
                dists = displacer.nearest_node_distances(
                    hypotheses, graph_id, input_channel
                )
                taper_r = displacer.max_match_distance
                cull_r = taper_r / 2.0 if cull_distance is None else cull_distance
                top_idx = int(np.argmax(hypotheses.evidence))
                top_ev = float(hypotheses.evidence[top_idx])
                top_d = float(dists[top_idx])
                # Also check best-pose hyp on GT object
                best_pose_err = None
                best_pose_d = None
                best_pose_ev = None
                if graph_id == gt_obj:
                    err, bp_idx = _min_pose_error_deg(hypotheses.poses, target_rot)
                    if bp_idx >= 0:
                        best_pose_err = round(err, 2)
                        best_pose_d = round(float(dists[bp_idx]) * 1000, 2)
                        best_pose_ev = round(float(hypotheses.evidence[bp_idx]), 3)
                pre_info = {
                    "graph_id": graph_id,
                    "is_gt": graph_id == gt_obj,
                    "is_mlh_before": graph_id == mlh_before,
                    "pre_count": int(hypotheses.count),
                    "pre_max_ev": round(top_ev, 3),
                    "pre_top1_dist_mm": round(top_d * 1000, 2),
                    "n_would_cull": int((dists <= cull_r).sum()),
                    "n_would_penalize": int(((dists > cull_r) & (dists < taper_r)).sum()),
                    "n_would_clamp": int((dists >= taper_r).sum()),
                    "cull_r_mm": round(cull_r * 1000, 2),
                    "taper_r_mm": round(taper_r * 1000, 2),
                    "best_pose_err_deg": best_pose_err,
                    "best_pose_dist_mm": best_pose_d,
                    "best_pose_ev": best_pose_ev,
                }

            updated, telemetry = orig_proc_null(
                hypotheses, graph_id, input_channel, cull_distance=cull_distance
            )

            if pre_info is not None and updated is not None:
                post_max_ev = (
                    round(float(np.max(updated.evidence)), 3)
                    if updated.count > 0
                    else None
                )
                post_best_pose_err = None
                if graph_id == gt_obj and updated.count > 0:
                    err2, _ = _min_pose_error_deg(updated.poses, target_rot)
                    post_best_pose_err = round(err2, 2)
                pre_info.update(
                    {
                        "monty_step": state["monty_step_idx"],
                        "matching_step": state["matching_step_idx"],
                        "post_count": int(updated.count),
                        "post_max_ev": post_max_ev,
                        "ev_drop": (
                            round(post_max_ev - pre_info["pre_max_ev"], 3)
                            if post_max_ev is not None
                            else None
                        ),
                        "n_null_removed": len(telemetry.get("absent_attended_percept_removed_ids", [])),
                        "n_null_penalized": len(telemetry.get("absent_attended_percept_penalized_ids", [])),
                        "post_best_pose_err_deg": post_best_pose_err,
                    }
                )
                trace["null_lm_updates"].append(pre_info)
            return updated, telemetry

        updater.process_absent_attended_percept = wrapped_proc_null

        # Hook matching_step on LM to record timeline & goal proposals
        orig_matching = lm.matching_step

        def wrapped_matching(ctx, percepts):
            state["matching_step_idx"] += 1
            is_absent = any(
                getattr(p, "is_absent_attended_percept", lambda: False)()
                for p in percepts
            )
            is_loc_only = (not is_absent) and not any(
                p.process_features_in_lm for p in percepts if p.is_from_sm()
            )
            orig_matching(ctx, percepts)

            if is_loc_only:
                return

            gt_obj = exp.eval_env_interface.primary_target.object_name
            target_rot = exp.eval_env_interface.primary_target.euler_rotation
            mlh = lm.current_mlh
            mlh_id = mlh["graph_id"] if mlh else None
            mlh_ev = round(float(mlh["evidence"]), 3) if mlh else None

            gt_hyps = lm._hypotheses.get(gt_obj)
            gt_ev = (
                round(float(np.max(gt_hyps.evidence)), 3)
                if gt_hyps is not None and gt_hyps.count > 0
                else None
            )
            gt_count = int(gt_hyps.count) if gt_hyps is not None else 0
            gt_best_pose = None
            if gt_hyps is not None and gt_hyps.count > 0:
                err, _ = _min_pose_error_deg(gt_hyps.poses, target_rot)
                gt_best_pose = round(err, 2)

            # Rank of GT object by max evidence
            max_evs = {
                gid: float(np.max(h.evidence))
                for gid, h in lm._hypotheses.items()
                if h.count > 0
            }
            sorted_objs = sorted(max_evs.items(), key=lambda kv: kv[1], reverse=True)
            gt_rank = next(
                (i + 1 for i, (g, _) in enumerate(sorted_objs) if g == gt_obj), None
            )
            top3 = [(g, round(v, 2)) for g, v in sorted_objs[:3]]

            goals = lm.gsg.output_goals() if lm.gsg is not None else []
            goal_loc = (
                [round(float(x), 5) for x in goals[0].location] if goals else None
            )
            if goals:
                state["last_goal_info"] = {
                    "proposed_at_matching_step": state["matching_step_idx"],
                    "proposed_at_monty_step": state["monty_step_idx"],
                    "mlh_at_proposal": mlh_id,
                    "mlh_ev": mlh_ev,
                    "gt_ev": gt_ev,
                    "gt_rank": gt_rank,
                    "goal_loc": goal_loc,
                }
                state["motor_only_since_goal"] = 0

            trace["step_timeline"].append(
                {
                    "mstep": state["matching_step_idx"],
                    "monty_step": state["monty_step_idx"],
                    "is_absent_attended_percept": is_absent,
                    "mlh": mlh_id,
                    "mlh_ev": mlh_ev,
                    "gt_obj": gt_obj,
                    "gt_ev": gt_ev,
                    "gt_rank": gt_rank,
                    "gt_count": gt_count,
                    "gt_best_pose_deg": gt_best_pose,
                    "n_possible": len(lm.possible_matches),
                    "top3": top3,
                    "goal_loc": goal_loc,
                    "last_loc": (
                        [round(float(x), 5) for x in lm.buffer.last_location]
                        if lm.buffer.last_location is not None
                        else None
                    ),
                }
            )

        lm.matching_step = wrapped_matching

        exp.run()

        # Pull final stats from the saved CSV
        csv_path = out_dir / "eval_stats.csv"
        if csv_path.exists():
            import pandas as pd

            row = pd.read_csv(csv_path).iloc[0].to_dict()
            trace["summary"] = {
                "target_object": row.get("primary_target_object"),
                "performance": row.get("primary_performance"),
                "result": row.get("result"),
                "monty_matching_steps": row.get("monty_matching_steps"),
                "monty_steps": row.get("monty_steps"),
                "rotation_error": row.get("rotation_error"),
                "goal_states_attempted": row.get("goal_states_attempted"),
                "goal_state_achieved": row.get("goal_state_achieved"),
            }

    return trace


def main() -> None:
    out_root = (
        Path(__file__).resolve().parents[3]
        / "results"
        / "AAP_analysis"
        / "script_outputs"
        / "v11_failure_analysis"
        / "traces"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    cases = [
        (
            "exp1_rawnoise_10dist_surf",
            "no_absent_attended_percept/randomrot_rawnoise_10distinctobj_surf_agent",
            "randomrot_rawnoise_10distinctobj_surf_agent",
            [19, 29, 45, 59, 78, 79, 99],
        ),
        (
            "exp2_77obj_dist",
            "no_absent_attended_percept/randrot_noise_77obj_dist_agent",
            "randrot_noise_77obj_dist_agent",
            [18, 190, 204, 214],
        ),
        (
            "exp3_10simobj_surf",
            "no_absent_attended_percept/randrot_noise_10simobj_surf_agent",
            "randrot_noise_10simobj_surf_agent",
            [39, 3, 22, 83],
        ),
    ]

    all_results = {}
    for case_name, ctrl_exp, null_exp, ep_list in cases:
        print(f"\n================ {case_name} ================", flush=True)
        case_out = {}
        for ep in ep_list:
            print(f"  Running episode {ep} (control & null_obs)...", flush=True)
            t_ctrl = run_traced_episode(ctrl_exp, ep, out_root / case_name / "ctrl")
            t_null = run_traced_episode(null_exp, ep, out_root / case_name / "null")
            case_out[str(ep)] = {"control": t_ctrl, "null_obs": t_null}
            sc = t_ctrl.get("summary", {})
            sn = t_null.get("summary", {})
            n_evals = len(t_null["null_policy_evals"])
            n_nulls = sum(1 for e in t_null["null_policy_evals"] if e["emitted_null"])
            n_hits = sum(1 for e in t_null["null_policy_evals"] if e["hit"])
            n_occl = sum(1 for e in t_null["null_policy_evals"] if e["occluded"])
            print(
                f"    ep {ep:3d} ({sc.get('target_object')}): "
                f"CTRL={sc.get('performance')}({sc.get('result')}, {sc.get('monty_matching_steps')}st, rot={sc.get('rotation_error')}) | "
                f"NULL={sn.get('performance')}({sn.get('result')}, {sn.get('monty_matching_steps')}st, rot={sn.get('rotation_error')}) | "
                f"td_evals={n_evals} (hit={n_hits}, occl={n_occl}, NULL={n_nulls})",
                flush=True,
            )
        all_results[case_name] = case_out
        with (out_root / f"{case_name}_traces.json").open("w") as f:
            json.dump(case_out, f, indent=2, default=str)

    print(f"\nAll traces saved to {out_root}")


if __name__ == "__main__":
    main()
