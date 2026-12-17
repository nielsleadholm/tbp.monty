# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Visualize an edge-grazing hypothesis-testing jump on YCB 'spoon'.

Captures episode 3 (``spoon``), matching step 19 of
``base_config_10distinctobj_surf_agent``, where a 3.7-degree pose error on the
MLH causes a hypothesis-testing jump to graze past the thin edge of the spoon
into empty space, emitting a ``AbsentAttendedPercept`` that force-deletes both the 3.7°
MLH and the exact 0.0° ground-truth pose hypothesis (because both lie within
``max_match_distance = 10 mm`` of the spoon's stored nodes).

Usage:
    MONTY_DATA=~/tbp/data MONTY_MODELS=~/tbp/results/monty/pretrained_models \
        python tools/absent_attended_percept_demo/plot_spoon_edge_graze.py \
        --output-dir tools/absent_attended_percept_demo/output
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np

from tbp.monty.geometry import Rotation
from tbp.monty.hydra import instantiate_experiment

HYDRA_ROOT = Path(__file__).resolve().parents[2] / "src" / "tbp" / "monty" / "conf"


def _rot_err_deg(r1: Rotation, r2: Rotation) -> float:
    return float(np.degrees((r1.inv() * r2).magnitude()))


def capture_spoon_graze() -> dict:
    """Run base_config_10distinctobj_surf_agent up to ep=3 ('spoon') null step.

    Returns:
        Snapshot dictionary containing camera images, 3D world/model geometry,
        and pre/post hypothesis arrays.

    Raises:
        RuntimeError: If the expected spoon null-observation step is not reached.
    """
    outdir = tempfile.mkdtemp()
    snapshot: dict = {}
    try:
        with hydra.initialize_config_dir(
            version_base=None, config_dir=str(HYDRA_ROOT)
        ):
            cfg = hydra.compose(
                config_name="experiment",
                overrides=[
                    "experiment=base_config_10distinctobj_surf_agent",
                    f"experiment.config.logging.output_dir={outdir}",
                    "experiment.config.n_eval_epochs=1",
                    "experiment.config.logging.python_log_level=ERROR",
                    "logging=basic_warning_monty_runs",
                ],
            )
        exp = instantiate_experiment(cfg.experiment)
        ep = [0]
        last_goal = [None]
        with exp:
            logging.getLogger("tbp.monty.simulators.mujoco.agents").setLevel(
                logging.ERROR
            )
            lm = exp.model.learning_modules[0]
            orig_step = exp.model._matching_step
            orig_post = exp.post_episode

            def post_ep() -> None:
                ep[0] += 1
                orig_post()

            exp.post_episode = post_ep

            def trace(ctx, obs, prop):
                td = exp.model._attention_system._grid.top_down_voxels()
                had_td = not td.empty
                gt = lm.primary_target
                pre_state = None
                if (
                    had_td
                    and ep[0] == 3
                    and gt == "spoon"
                    and gt in lm._hypotheses
                    and lm._hypotheses[gt].count > 0
                ):
                    h = lm._hypotheses[gt]
                    pre_state = {
                        "ev": h.evidence.copy(),
                        "locs": h.locations.copy(),
                        "poses": h.poses.copy(),
                        "last_loc": lm.buffer.last_location.copy(),
                        "td_voxels": list(td.index),
                        "td_weights": td["weight"].to_numpy().copy(),
                        "voxel_size": exp.model._attention_system._grid.voxel_size,
                        "goal": last_goal[0],
                    }

                res = orig_step(ctx, obs, prop)

                if pre_state is not None:
                    raw = exp.model.sensor_module_outputs[0]
                    att = exp.model._attended_percepts[0]
                    if att.is_absent_attended_percept() and not snapshot:
                        gt_rot = Rotation.from_quat(lm.primary_target_rotation_quat)
                        disp = att.location - pre_state["last_loc"]
                        # Compute displaced locations for ALL pre-step spoon hyps
                        rotated_disps = pre_state["poses"].dot(disp)
                        disp_locs = pre_state["locs"] + rotated_disps

                        # Nearest distance to spoon model graph for each displaced hyp
                        graph = lm.graph_memory.get_graph("spoon", "patch")
                        nn_dists = graph.find_nearest_neighbors(
                            disp_locs, num_neighbors=1, return_distance=True
                        ).reshape(-1)
                        removed_mask = nn_dists <= lm.max_match_distance

                        pre_errs = np.array(
                            [
                                _rot_err_deg(Rotation.from_matrix(p).inv(), gt_rot)
                                for p in pre_state["poses"]
                            ]
                        )

                        # Agent world pose and gaze direction (-Z in agent frame)
                        agent_state = prop["agent_id_0"]
                        cam_pos = np.asarray(agent_state.position, dtype=np.float64)
                        q_agent = agent_state.rotation
                        # qt.quaternion -> w, x, y, z
                        q_wxyz = np.array([q_agent.w, q_agent.x, q_agent.y, q_agent.z])
                        cam_rot = Rotation.from_quat(q_wxyz)
                        cam_forward = cam_rot.apply(np.array([0.0, 0.0, -1.0]))

                        # Spoon graph transformed into true world frame
                        model_nodes = lm.graph_memory.get_locations_in_graph(
                            "spoon", "patch"
                        ).copy()
                        # Align model graph to true world pose using the 0-deg hyp!
                        best_idx = int(np.argmin(pre_errs))
                        best_rot = Rotation.from_matrix(
                            pre_state["poses"][best_idx]
                        ).inv()
                        world_nodes = (
                            best_rot.apply(model_nodes - pre_state["locs"][best_idx])
                            + pre_state["last_loc"]
                        )

                        vf_rgba = obs["agent_id_0"]["view_finder"]["rgba"][:, :, :3]
                        patch_rgba = obs["agent_id_0"]["patch"]["rgba"][:, :, :3]
                        vf_depth = obs["agent_id_0"]["view_finder"]["depth"]
                        c_vf_d = float(
                            vf_depth[vf_depth.shape[0] // 2, vf_depth.shape[1] // 2]
                        )

                        snapshot.update(
                            {
                                "step": exp._recognition_ctx.matching_steps,
                                "vf_rgb": vf_rgba.copy(),
                                "patch_rgb": patch_rgba.copy(),
                                "vf_depth_m": c_vf_d,
                                "raw_on_object": bool(raw.get_on_object()),
                                "goal_loc": pre_state["goal"].location.copy(),
                                "null_loc": att.location.copy(),
                                "prev_loc": pre_state["last_loc"].copy(),
                                "cam_pos": cam_pos,
                                "cam_forward": cam_forward,
                                "model_nodes": model_nodes,
                                "world_nodes": world_nodes,
                                "disp_locs": disp_locs,
                                "nn_dists": nn_dists,
                                "removed_mask": removed_mask,
                                "pre_ev": pre_state["ev"],
                                "pre_errs": pre_errs,
                                "max_match_distance": lm.max_match_distance,
                                "post_cnt": lm._hypotheses["spoon"].count,
                                "td_voxels": pre_state["td_voxels"],
                                "voxel_size": pre_state["voxel_size"],
                            }
                        )

                if exp.model._goals:
                    last_goal[0] = exp.model._goals[0]
                return res

            exp.model._matching_step = trace
            exp.run()
    finally:
        shutil.rmtree(outdir)

    if not snapshot:
        raise RuntimeError("Failed to capture spoon edge-graze snapshot.")
    return snapshot


def plot_spoon_edge_graze(snap: dict, output_path: Path) -> None:
    """Render 2x2 diagnostic figure of the spoon edge-grazing null observation."""
    fig = plt.figure(figsize=(15.5, 11.5), dpi=150)

    pre_ev = snap["pre_ev"]
    pre_errs = snap["pre_errs"]
    removed = snap["removed_mask"]
    mlh_idx = int(np.argmax(pre_ev))
    true_idx = int(np.argmin(pre_errs))
    mmd_mm = snap["max_match_distance"] * 1000.0

    # --- Panel 1: MuJoCo Viewfinder + Patch RGB at the jumped pose ---
    ax_img = fig.add_subplot(2, 2, 1)
    vf = snap["vf_rgb"]
    patch = snap["patch_rgb"]
    sep = np.full((vf.shape[0], 4, 3), 255, dtype=np.uint8)
    combined = np.concatenate([vf, sep, patch], axis=1)
    ax_img.imshow(combined)
    h, w = vf.shape[:2]
    # Center crosshairs on viewfinder (left) and zoomed patch (right)
    ax_img.plot(w / 2, h / 2, "+", color="#f737bd", markersize=18, markeredgewidth=2.2)
    ax_img.plot(
        w + 4 + w / 2,
        h / 2,
        "+",
        color="#f737bd",
        markersize=18,
        markeredgewidth=2.2,
    )
    ax_img.text(
        w / 2,
        4,
        "view_finder (zoom=1x)",
        color="white",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        bbox={"facecolor": "black", "alpha": 0.6, "pad": 2},
    )
    ax_img.text(
        w + 4 + w / 2,
        4,
        "patch (zoom=10x)",
        color="white",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        bbox={"facecolor": "black", "alpha": 0.6, "pad": 2},
    )
    ax_img.set_title(
        f"MuJoCo Camera After Jump (ep=3 'spoon', step={snap['step']})\n"
        f"3.7° MLH pose error grazes just past spoon edge -> center hits void",
        fontsize=10.5,
    )
    ax_img.axis("off")

    # --- Panel 2: World-Frame 3D Geometry (Spoon + Jump Ray + 15 mm Cube) ---
    ax_w = fig.add_subplot(2, 2, 2, projection="3d")
    wn = snap["world_nodes"] * 1000.0
    goal_mm = snap["goal_loc"] * 1000.0
    null_mm = snap["null_loc"] * 1000.0
    cam_mm = snap["cam_pos"] * 1000.0
    ray_end = cam_mm + snap["cam_forward"] * 65.0
    # Center coordinates around goal_mm for clean mm axes
    wn_c = wn - goal_mm
    cam_c = cam_mm - goal_mm
    ray_end_c = ray_end - goal_mm
    null_c = null_mm - goal_mm

    ax_w.scatter(
        wn_c[:, 0],
        wn_c[:, 2],
        wn_c[:, 1],
        s=6,
        alpha=0.25,
        color="#607d8b",
        label="True 'spoon' surface (world frame)",
    )
    # Draw jump camera & gaze ray passing right past the spoon edge
    ax_w.scatter(
        [cam_c[0]],
        [cam_c[2]],
        [cam_c[1]],
        s=90,
        marker="^",
        color="#00a0df",
        label="Jumped camera pose",
        zorder=8,
    )
    ax_w.plot(
        [cam_c[0], ray_end_c[0]],
        [cam_c[2], ray_end_c[2]],
        [cam_c[1], ray_end_c[1]],
        color="#f737bd",
        linewidth=2.4,
        linestyle="--",
        label="Center gaze ray (misses into void)",
        zorder=7,
    )
    ax_w.scatter(
        [0.0],
        [0.0],
        [0.0],
        s=130,
        marker="*",
        color="#111111",
        label="Proposed goal (from 3.7° MLH)",
        zorder=9,
    )
    ax_w.scatter(
        [null_c[0]],
        [null_c[2]],
        [null_c[1]],
        s=110,
        marker="s",
        facecolors="none",
        edgecolors="#5d11bf",
        linewidths=2.2,
        label="AbsentAttendedPercept location (center voxel)",
        zorder=9,
    )
    # Closest true spoon point to goal
    goal_to_spoon_mm = float(np.min(np.linalg.norm(wn_c, axis=1)))
    ax_w.set_xlim(-60, 60)
    ax_w.set_ylim(-60, 60)
    ax_w.set_zlim(-60, 60)
    ax_w.set_xlabel("X rel. goal (mm)")
    ax_w.set_ylabel("Z rel. goal (mm)")
    ax_w.set_zlabel("Y rel. goal (mm)")
    ax_w.set_title(
        "World-Frame Jump Geometry\n"
        f"Goal is only {goal_to_spoon_mm:.1f} mm from spoon surface, "
        "but ray clears the thin edge",
        fontsize=10.5,
    )
    ax_w.legend(loc="upper left", fontsize=7.5)
    ax_w.view_init(elev=22, azim=-45)

    # --- Panel 3: Spoon Model-Frame Displaced Hypotheses + Deletion Radius ---
    ax_m = fig.add_subplot(2, 2, 3, projection="3d")
    mn = snap["model_nodes"] * 1000.0
    dl = snap["disp_locs"] * 1000.0
    true_dl = dl[true_idx]
    mlh_dl = dl[mlh_idx]
    # Center view on the displaced true hypothesis
    mn_c = mn - true_dl
    dl_c = dl - true_dl
    mlh_c = mlh_dl - true_dl

    ax_m.scatter(
        mn_c[:, 0],
        mn_c[:, 2],
        mn_c[:, 1],
        s=8,
        alpha=0.25,
        color="#607d8b",
        label="'spoon' model nodes",
    )
    if np.any(removed):
        ax_m.scatter(
            dl_c[removed, 0],
            dl_c[removed, 2],
            dl_c[removed, 1],
            s=55,
            marker="X",
            color="#f737bd",
            alpha=0.85,
            label=f"Deleted hyps (n={int(removed.sum())}, d <= {mmd_mm:.0f} mm)",
            zorder=6,
        )
    if np.any(~removed):
        ax_m.scatter(
            dl_c[~removed, 0],
            dl_c[~removed, 2],
            dl_c[~removed, 1],
            s=55,
            marker="o",
            color="#008e42",
            edgecolors="black",
            linewidths=0.6,
            label=f"Surviving hyps (n={int((~removed).sum())}, d > {mmd_mm:.0f} mm)",
            zorder=6,
        )
    # Highlight the 0.0° exact ground-truth hypothesis and its 10 mm deletion sphere
    ax_m.scatter(
        [0.0],
        [0.0],
        [0.0],
        s=160,
        marker="*",
        color="#ffbe31",
        edgecolors="black",
        linewidths=1.0,
        label=(
            f"0.0° true pose (d={snap['nn_dists'][true_idx]*1000:.1f} mm -> DELETED!)"
        ),
        zorder=10,
    )
    ax_m.scatter(
        [mlh_c[0]],
        [mlh_c[2]],
        [mlh_c[1]],
        s=110,
        marker="D",
        color="#5d11bf",
        edgecolors="black",
        linewidths=0.8,
        label=(
            f"3.7° MLH (d={snap['nn_dists'][mlh_idx]*1000:.1f} mm -> DELETED)"
        ),
        zorder=9,
    )
    # Translucent wireframe sphere of radius max_match_distance around 0° hyp
    u_s = np.linspace(0, 2 * np.pi, 20)
    v_s = np.linspace(0, np.pi, 14)
    sx = mmd_mm * np.outer(np.cos(u_s), np.sin(v_s))
    sy = mmd_mm * np.outer(np.sin(u_s), np.sin(v_s))
    sz = mmd_mm * np.outer(np.ones_like(u_s), np.cos(v_s))
    ax_m.plot_wireframe(sx, sy, sz, color="#5d11bf", alpha=0.22, linewidth=0.6)

    ax_m.set_xlim(-35, 35)
    ax_m.set_ylim(-35, 35)
    ax_m.set_zlim(-35, 35)
    ax_m.set_xlabel("Model X rel. 0° hyp (mm)")
    ax_m.set_ylabel("Model Z rel. 0° hyp (mm)")
    ax_m.set_zlabel("Model Y rel. 0° hyp (mm)")
    ax_m.set_title(
        "Model-Frame Displaced Hypotheses at Null Step\n"
        f"Red sphere = {mmd_mm:.0f} mm deletion radius around 0° pose",
        fontsize=10.5,
    )
    ax_m.legend(loc="upper left", fontsize=7.5)
    ax_m.view_init(elev=22, azim=-50)

    # --- Panel 4: Rotation Error vs Evidence (Before -> After Null Step) ---
    ax_sc = fig.add_subplot(2, 2, 4)
    ax_sc.scatter(
        pre_errs[removed],
        pre_ev[removed],
        s=70,
        marker="X",
        color="#f737bd",
        alpha=0.9,
        label=f"Force-deleted on null step (n={int(removed.sum())})",
        zorder=4,
    )
    ax_sc.scatter(
        pre_errs[~removed],
        pre_ev[~removed],
        s=75,
        marker="o",
        color="#008e42",
        edgecolors="black",
        linewidths=0.7,
        label=f"Survived null step (n={int((~removed).sum())})",
        zorder=5,
    )
    # Annotate key hypotheses
    ax_sc.annotate(
        f"Pre-null MLH ({pre_errs[mlh_idx]:.1f}°, ev={pre_ev[mlh_idx]:.1f}) DELETED",
        xy=(pre_errs[mlh_idx], pre_ev[mlh_idx]),
        xytext=(pre_errs[mlh_idx] + 24, pre_ev[mlh_idx] + 0.6),
        fontsize=8.5,
        fontweight="bold",
        color="#5d11bf",
        arrowprops={"arrowstyle": "->", "color": "#5d11bf", "lw": 1.3},
    )
    ax_sc.annotate(
        f"Exact 0.0° pose (ev={pre_ev[true_idx]:.1f}) DELETED!",
        xy=(pre_errs[true_idx], pre_ev[true_idx]),
        xytext=(pre_errs[true_idx] + 24, pre_ev[true_idx] - 2.6),
        fontsize=8.5,
        fontweight="bold",
        color="#5d11bf",
        arrowprops={"arrowstyle": "->", "color": "#5d11bf", "lw": 1.3},
    )
    if np.any(~removed):
        surv_idxs = np.flatnonzero(~removed)
        post_mlh_idx = surv_idxs[int(np.argmax(pre_ev[surv_idxs]))]
        ax_sc.annotate(
            f"Post-null MLH\n({pre_errs[post_mlh_idx]:.1f}° flipped!,\n"
            f"ev={pre_ev[post_mlh_idx]:.1f})",
            xy=(pre_errs[post_mlh_idx], pre_ev[post_mlh_idx]),
            xytext=(pre_errs[post_mlh_idx] - 68, pre_ev[post_mlh_idx] + 2.2),
            fontsize=8.5,
            fontweight="bold",
            color="#008e42",
            arrowprops={"arrowstyle": "->", "color": "#008e42", "lw": 1.3},
        )

    ax_sc.set_xlim(-8, 188)
    ax_sc.set_ylim(8, 27.5)
    ax_sc.set_xlabel("Hypothesis Rotation Error vs. Ground Truth (degrees)")
    ax_sc.set_ylabel("Hypothesis Evidence (Pre-Null)")
    ax_sc.set_title(
        "All 'spoon' Hypotheses Before vs. After Single Grazing Null\n"
        "Entire accurate-pose cluster (0°-15°) wiped out; only flipped poses survive",
        fontsize=10.5,
    )
    ax_sc.grid(visible=True, alpha=0.3)
    ax_sc.legend(loc="lower center", fontsize=8.5)

    fig.suptitle(
        "Why Hard Deletion Hurts Rotation Error: Edge-Grazing Jump on YCB 'spoon'",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tools/absent_attended_percept_demo/output"),
        help="Directory to write generated figures.",
    )
    args = parser.parse_args()

    snap = capture_spoon_graze()
    out_file = args.output_dir / "spoon_edge_graze_null.png"
    plot_spoon_edge_graze(snap, out_file)
    print(f"Saved figure to {out_file}")
    mlh_i = int(np.argmax(snap["pre_ev"]))
    true_i = int(np.argmin(snap["pre_errs"]))
    print(
        f"Pre-null: {len(snap['pre_ev'])} spoon hyps | "
        f"MLH err={snap['pre_errs'][mlh_i]:.1f} deg (ev={snap['pre_ev'][mlh_i]:.2f}, "
        f"nn_dist={snap['nn_dists'][mlh_i]*1000:.2f} mm) | "
        f"0-deg err={snap['pre_errs'][true_i]:.1f} deg "
        f"(ev={snap['pre_ev'][true_i]:.2f}, "
        f"nn_dist={snap['nn_dists'][true_i]*1000:.2f} mm)"
    )
    surv = ~snap["removed_mask"]
    print(
        f"Post-null: {int(surv.sum())} survived, "
        f"{int(snap['removed_mask'].sum())} deleted | "
        f"surviving rot errs: {np.round(snap['pre_errs'][surv], 1).tolist()}"
    )


if __name__ == "__main__":
    main()
