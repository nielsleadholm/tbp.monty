# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Visualize the surface-agent 5 cm depth-clip false null on ep=8 ('sugar_box').

Captures episode 8 (``sugar_box``) of ``randrot_noise_10simobj_surf_agent``
under both Baseline (``NoopAttentionSystem``) and Null Observations, rendering:
  1. Actual MuJoCo ``view_finder`` RGB, ``patch`` RGB, and clipped ``patch``
     depth at step 11 right after the hypothesis-testing jump.
  2. A 2D ray cross-section showing ``view_finder`` (-30 mm), ``patch`` (0 mm),
     the jump goal standoff (37.5 mm = 1.5 * 25 mm), the 50 mm depth-clip wall,
     and the actual ``sugar_box`` front surface sitting at 54.1 mm (4.1 mm past
     the clip wall).
  3. A 3D world-frame view of the ``sugar_box`` surface, camera pose, 50 mm
     patch reach ray, and 15x15x15 mm top-down attention cube.
  4. Evidence curves for the true (<20 deg) vs. 180-deg-flipped (>160 deg)
     poses showing how step 11's false null triggers the 178-deg symmetry flip.

Usage:
    MONTY_DATA=~/tbp/data MONTY_MODELS=~/tbp/results/monty/pretrained_models \
        python tools/absent_attended_percept_demo/plot_depth_clip_jump.py \
        --output-dir tools/absent_attended_percept_demo/output
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import shutil
import tempfile
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from tbp.monty.attention.attention_system import NoopAttentionSystem
from tbp.monty.geometry import Rotation
from tbp.monty.hydra import instantiate_experiment

HYDRA_ROOT = Path(__file__).resolve().parents[2] / "src" / "tbp" / "monty" / "conf"


class _StopAfterEp8(Exception):
    """Internal control-flow exception to stop right after episode 8."""


def _rot_err_deg(r1: Rotation, r2: Rotation) -> float:
    return float(np.degrees((r1.inv() * r2).magnitude()))


def _capture_ep8(*, use_noop: bool) -> dict:
    """Run randrot_noise_10simobj_surf_agent up to ep=8 and collect step data.

    Returns:
        Dictionary of per-step evidence curves and (when ``not use_noop``) a
        detailed geometry + image snapshot at step 11's depth-clip null.
    """
    outdir = tempfile.mkdtemp()
    curves: dict[str, list[float]] = {
        "step": [],
        "good_ev": [],
        "flip_ev": [],
        "is_null": [],
    }
    snap: dict = {}
    end_info: dict = {}
    try:
        with hydra.initialize_config_dir(
            version_base=None, config_dir=str(HYDRA_ROOT)
        ):
            cfg = hydra.compose(
                config_name="experiment",
                overrides=[
                    "experiment=randrot_noise_10simobj_surf_agent",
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
            if use_noop:
                exp.model._attention_system = NoopAttentionSystem()
            lm = exp.model.learning_modules[0]
            orig_post = exp.post_episode
            orig_step = exp.model._matching_step

            def post_ep() -> None:
                if ep[0] == 8:
                    gt_rot = Rotation.from_quat(lm.primary_target_rotation_quat)
                    det_rot = lm.current_mlh["rotation"].inv()
                    end_info.update(
                        {
                            "terminal_state": lm.terminal_state,
                            "detected_object": lm.detected_object,
                            "steps": exp._recognition_ctx.matching_steps,
                            "rot_err": _rot_err_deg(det_rot, gt_rot),
                        }
                    )
                    orig_post()
                    raise _StopAfterEp8
                ep[0] += 1
                orig_post()

            exp.post_episode = post_ep

            def trace(ctx, obs, prop):
                if ep[0] != 8:
                    return orig_step(ctx, obs, prop)

                td = (
                    exp.model._attention_system._grid.top_down_voxels()
                    if hasattr(exp.model._attention_system, "_grid")
                    else None
                )
                had_td = td is not None and not td.empty
                pre_last_loc = (
                    lm.buffer.last_location.copy()
                    if lm.buffer.last_location is not None
                    else None
                )

                res = orig_step(ctx, obs, prop)

                gt = lm.primary_target
                gt_rot = Rotation.from_quat(lm.primary_target_rotation_quat)
                if (
                    lm.buffer.get_last_obs_processed()
                    and gt in lm._hypotheses
                    and lm._hypotheses[gt].count > 0
                ):
                    h = lm._hypotheses[gt]
                    errs = np.array(
                        [
                            _rot_err_deg(Rotation.from_matrix(p).inv(), gt_rot)
                            for p in h.poses
                        ]
                    )
                    g_m = errs < 20.0
                    f_m = errs > 160.0
                    att0 = exp.model._attended_percepts[0]
                    curves["step"].append(float(exp._recognition_ctx.matching_steps))
                    curves["good_ev"].append(
                        float(np.max(h.evidence[g_m])) if np.any(g_m) else np.nan
                    )
                    curves["flip_ev"].append(
                        float(np.max(h.evidence[f_m])) if np.any(f_m) else np.nan
                    )
                    curves["is_null"].append(
                        1.0 if (att0 is not None and att0.is_absent_attended_percept()) else 0.0
                    )

                if had_td and not snap and not use_noop:
                    raw0 = exp.model.sensor_module_outputs[0]
                    att0 = exp.model._attended_percepts[0]
                    if att0 is not None and att0.is_absent_attended_percept() and not raw0.get_on_object():
                        agent_state = prop["agent_id_0"]
                        cam_pos = np.asarray(agent_state.position, dtype=np.float64)
                        q = agent_state.rotation
                        cam_rot = Rotation.from_quat(np.array([q.w, q.x, q.y, q.z]))
                        cam_forward = cam_rot.apply(np.array([0.0, 0.0, -1.0]))
                        cam_right = cam_rot.apply(np.array([1.0, 0.0, 0.0]))
                        cam_up = cam_rot.apply(np.array([0.0, 1.0, 0.0]))

                        # View-finder sits at [0, 0, +0.03] in agent frame (30 mm back)
                        vf_pos = cam_pos - 0.03 * cam_forward

                        vf_obs = obs["agent_id_0"]["view_finder"]
                        p_obs = obs["agent_id_0"]["patch"]
                        vf_d = vf_obs["depth"]
                        p_d = p_obs["depth"]
                        c_vf_d = float(vf_d[vf_d.shape[0] // 2, vf_d.shape[1] // 2])
                        c_p_d = float(p_d[p_d.shape[0] // 2, p_d.shape[1] // 2])

                        # Extract actual 3D object surface points seen by view_finder
                        vf_3d = vf_obs["semantic_3d"]
                        on_obj_mask = vf_3d[:, 3] > 0
                        vf_surface_pts = vf_3d[on_obj_mask, :3].copy()

                        snap.update(
                            {
                                "step": exp._recognition_ctx.matching_steps,
                                "vf_rgb": vf_obs["rgba"][:, :, :3].copy(),
                                "patch_rgb": p_obs["rgba"][:, :, :3].copy(),
                                "patch_depth_mm": p_d.copy() * 1000.0,
                                "vf_depth_mm": c_vf_d * 1000.0,
                                "patch_center_d_mm": c_p_d * 1000.0,
                                "actual_patch_to_surface_mm": (c_vf_d - 0.03) * 1000.0,
                                "cam_pos": cam_pos,
                                "vf_pos": vf_pos,
                                "cam_forward": cam_forward,
                                "cam_right": cam_right,
                                "cam_up": cam_up,
                                "goal_loc": last_goal[0].location.copy(),
                                "null_loc": att0.location.copy(),
                                "prev_loc": pre_last_loc,
                                "vf_surface_pts": vf_surface_pts,
                                "clip_mm": 50.0,
                                "desired_dist_mm": 25.0,
                                "standoff_mm": 37.5,
                            }
                        )

                if exp.model._goals:
                    last_goal[0] = exp.model._goals[0]
                return res

            exp.model._matching_step = trace
            with contextlib.suppress(_StopAfterEp8):
                exp.run()
    finally:
        shutil.rmtree(outdir)

    return {"curves": curves, "snap": snap, "end": end_info}


def plot_depth_clip_jump(
    base_data: dict, null_data: dict, output_path: Path
) -> None:
    """Render 2x2 diagnostic figure of the 5 cm depth-clip false null."""
    snap = null_data["snap"]
    fig = plt.figure(figsize=(16.5, 11.5), dpi=150)

    # --- Panel 1 (Top-Left): Actual MuJoCo camera views at step 11 ---
    gs_top_left = fig.add_gridspec(1, 3, left=0.04, right=0.47, top=0.90, bottom=0.55)
    ax_vf = fig.add_subplot(gs_top_left[0, 0])
    ax_prgb = fig.add_subplot(gs_top_left[0, 1])
    ax_pd = fig.add_subplot(gs_top_left[0, 2])

    h, w = snap["vf_rgb"].shape[:2]
    ax_vf.imshow(snap["vf_rgb"])
    ax_vf.plot(w / 2, h / 2, "+", color="#f737bd", markersize=14, markeredgewidth=2.0)
    ax_vf.set_title(
        f"view_finder RGB\n(center depth = {snap['vf_depth_mm']:.1f} mm)", fontsize=9
    )
    ax_vf.axis("off")

    ax_prgb.imshow(snap["patch_rgb"])
    ax_prgb.plot(w / 2, h / 2, "+", color="#f737bd", markersize=14, markeredgewidth=2.0)
    ax_prgb.set_title(
        "patch RGB (zoom=10x)\n"
        f"(surface at {snap['actual_patch_to_surface_mm']:.1f} mm)",
        fontsize=9,
    )
    ax_prgb.axis("off")

    im_d = ax_pd.imshow(snap["patch_depth_mm"], cmap="magma", vmin=20.0, vmax=55.0)
    ax_pd.plot(w / 2, h / 2, "+", color="#00a0df", markersize=14, markeredgewidth=2.0)
    ax_pd.set_title(
        f"patch Depth (clipped at {snap['clip_mm']:.0f} mm)\n"
        "(center pixel clipped -> on_object=False)",
        fontsize=9,
    )
    ax_pd.axis("off")
    fig.colorbar(im_d, ax=ax_pd, fraction=0.046, pad=0.03, label="Depth (mm)")

    fig.text(
        0.255,
        0.925,
        f"Step {snap['step']} Camera Observations Right After Jump ('sugar_box')",
        ha="center",
        fontsize=10.5,
        fontweight="bold",
    )

    # --- Panel 2 (Top-Right): 2D Side-View Cross-Section Along Jump Ray ---
    ax_ray = fig.add_subplot(2, 2, 2)
    cam_pos = snap["cam_pos"]
    fwd = snap["cam_forward"]
    up = snap["cam_up"]
    right = snap["cam_right"]

    # Project view_finder 3D surface points into (depth along ray, lateral up) in mm
    rel_pts = (snap["vf_surface_pts"] - cam_pos) * 1000.0
    depth_along_ray = rel_pts @ fwd
    lat_up = rel_pts @ up
    lat_right = rel_pts @ right
    # Keep a central vertical slice |lat_right| < 18 mm for a clean cross-section
    slice_mask = np.abs(lat_right) < 18.0

    # Shaded zones: Patch valid reach [0, 50 mm] vs Clipped blind zone [50, 95 mm]
    ax_ray.axvspan(
        0.0,
        snap["clip_mm"],
        color="#008e42",
        alpha=0.10,
        label="Patch depth reach (0-50 mm)",
    )
    ax_ray.axvspan(
        snap["clip_mm"],
        95.0,
        color="#f737bd",
        alpha=0.10,
        label="Clipped blind zone (>50 mm -> on_object=False)",
    )
    ax_ray.axvline(
        snap["clip_mm"],
        color="#f737bd",
        linewidth=2.4,
        linestyle="--",
        label="Hard depth clip_value = 50.0 mm",
        zorder=5,
    )

    # Draw actual sugar_box front surface points from the vertical slice
    ax_ray.scatter(
        depth_along_ray[slice_mask],
        lat_up[slice_mask],
        s=14,
        color="#00a0df",
        alpha=0.8,
        label="Actual sugar_box surface (from view_finder)",
        zorder=6,
    )

    # Project goal and 15x15 mm Gaussian-like attention cube onto the ray plane
    goal_rel = (snap["goal_loc"] - cam_pos) * 1000.0
    goal_d = float(goal_rel @ fwd)
    goal_u = float(goal_rel @ up)
    null_rel = (snap["null_loc"] - cam_pos) * 1000.0
    null_d = float(null_rel @ fwd)
    null_u = float(null_rel @ up)

    # 15x15 mm top-down attention cube centered at null_loc
    ax_ray.add_patch(
        Rectangle(
            (null_d - 7.5, null_u - 7.5),
            15.0,
            15.0,
            facecolor="#5d11bf",
            alpha=0.22,
            edgecolor="#5d11bf",
            linewidth=1.5,
            label="15x15 mm top-down attention cube",
            zorder=4,
        )
    )
    ax_ray.add_patch(
        Rectangle(
            (null_d - 2.5, null_u - 2.5),
            5.0,
            5.0,
            facecolor="#ffbe31",
            alpha=0.75,
            edgecolor="#5d11bf",
            linewidth=1.2,
            label="5x5 mm center voxel (AbsentAttendedPercept)",
            zorder=5,
        )
    )

    # Plot view_finder (-30 mm), patch (0 mm), goal (37.5 mm), and center ray
    ax_ray.scatter(
        [-30.0],
        [0.0],
        s=110,
        marker="s",
        color="#333333",
        zorder=8,
        label="view_finder (-30 mm behind patch)",
    )
    ax_ray.scatter(
        [0.0],
        [0.0],
        s=140,
        marker=">",
        color="#008e42",
        zorder=9,
        label="patch sensor (0 mm)",
    )
    ax_ray.scatter(
        [goal_d],
        [goal_u],
        s=150,
        marker="*",
        color="#111111",
        zorder=10,
        label=f"Proposed goal ({goal_d:.1f} mm = 1.5 x 25 mm)",
    )

    # Draw patch 10x FOV cone (half-angle = atan(0.1) = 5.71 deg) up to 50 mm
    fov_half = 0.1
    ax_ray.plot(
        [0.0, 50.0], [0.0, 50.0 * fov_half], color="#008e42", lw=1.2, ls=":"
    )
    ax_ray.plot(
        [0.0, 50.0], [0.0, -50.0 * fov_half], color="#008e42", lw=1.2, ls=":"
    )
    # Center gaze ray to actual surface
    surf_d = snap["actual_patch_to_surface_mm"]
    ax_ray.plot([0.0, 50.0], [0.0, 0.0], color="#008e42", lw=2.2, zorder=7)
    ax_ray.plot(
        [50.0, surf_d], [0.0, 0.0], color="#f737bd", lw=2.5, ls="--", zorder=7
    )
    ax_ray.scatter([surf_d], [0.0], s=80, color="#f737bd", zorder=9)

    # Callout annotations showing exact millimeter budget!
    ax_ray.annotate(
        f"Only {50.0 - goal_d:.1f} mm headroom\nbefore 50 mm clip!",
        xy=((goal_d + 50.0) / 2.0, 1.5),
        xytext=(2.0, 28.0),
        fontsize=8.5,
        fontweight="bold",
        color="#b34700",
        arrowprops={"arrowstyle": "->", "color": "#b34700", "lw": 1.3},
    )
    ax_ray.annotate(
        f"Actual box face at {surf_d:.1f} mm\n"
        f"({surf_d - 50.0:.1f} mm past clip!)\n"
        f"view_finder sees it at {snap['vf_depth_mm']:.1f} mm",
        xy=(surf_d, 0.0),
        xytext=(56.0, 24.0),
        fontsize=8.5,
        fontweight="bold",
        color="#a50e0e",
        arrowprops={"arrowstyle": "->", "color": "#a50e0e", "lw": 1.4},
    )

    ax_ray.set_xlim(-38.0, 95.0)
    ax_ray.set_ylim(-50.0, 50.0)
    ax_ray.set_xlabel("Distance Along Gaze Ray from Patch Sensor (mm)")
    ax_ray.set_ylabel("Vertical Offset in Camera Plane (mm)")
    ax_ray.set_title(
        "Side-View Ray Geometry at Jump (Step 11)\n"
        "1.5x jump standoff (37.5 mm) leaves only 12.5 mm margin before 50 mm clip",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_ray.grid(visible=True, alpha=0.25)
    ax_ray.legend(loc="lower left", fontsize=7.2, framealpha=0.92)

    # --- Panel 3 (Bottom-Left): 3D World-Frame Scene ---
    ax3d = fig.add_subplot(2, 2, 3, projection="3d")
    pts_mm = (snap["vf_surface_pts"] - cam_pos) * 1000.0
    # Subsample for crisp 3D scatter
    step_sub = max(1, len(pts_mm) // 900)
    p_sub = pts_mm[::step_sub]
    ax3d.scatter(
        p_sub[:, 0],
        p_sub[:, 2],
        p_sub[:, 1],
        s=5,
        alpha=0.35,
        color="#1a73e8",
        label="sugar_box 3D surface",
    )
    vf_rel = (snap["vf_pos"] - cam_pos) * 1000.0
    ax3d.scatter(
        [vf_rel[0]],
        [vf_rel[2]],
        [vf_rel[1]],
        s=80,
        marker="s",
        color="#333333",
        label="view_finder",
        zorder=8,
    )
    ax3d.scatter(
        [0.0],
        [0.0],
        [0.0],
        s=110,
        marker="^",
        color="#0d652d",
        label="patch camera",
        zorder=9,
    )
    p50 = fwd * 50.0
    psurf = fwd * surf_d
    ax3d.plot(
        [0.0, p50[0]],
        [0.0, p50[2]],
        [0.0, p50[1]],
        color="#0d652d",
        lw=2.5,
        label="50 mm patch reach",
    )
    ax3d.plot(
        [p50[0], psurf[0]],
        [p50[2], psurf[2]],
        [p50[1], psurf[1]],
        color="#d93025",
        lw=2.5,
        ls="--",
        label=f"{surf_d - 50.0:.1f} mm clipped gap",
    )
    ax3d.scatter(
        [goal_rel[0]],
        [goal_rel[2]],
        [goal_rel[1]],
        s=130,
        marker="*",
        color="#111111",
        label="Proposed goal (37.5 mm)",
        zorder=10,
    )
    ax3d.scatter(
        [null_rel[0]],
        [null_rel[2]],
        [null_rel[1]],
        s=120,
        marker="s",
        facecolors="none",
        edgecolors="#6a0dad",
        linewidths=2.0,
        label="Top-down attention center",
        zorder=9,
    )
    ax3d.set_xlabel("World X rel. patch (mm)")
    ax3d.set_ylabel("World Z rel. patch (mm)")
    ax3d.set_zlabel("World Y rel. patch (mm)")
    ax3d.set_title(
        "3D World-Frame View of Jumped Agent vs. 'sugar_box'\n"
        "Patch ray stops 4.1 mm short of the box face due to 50 mm clip",
        fontsize=10.5,
        fontweight="bold",
    )
    ax3d.legend(loc="upper left", fontsize=7.5)
    ax3d.view_init(elev=20, azim=-40)

    # --- Panel 4 (Bottom-Right): Evidence Curves Baseline vs. Null Obs ---
    ax_ev = fig.add_subplot(2, 2, 4)
    bc = base_data["curves"]
    nc = null_data["curves"]

    # Highlight step 11 false null (depth-clip) and subsequent true-void nulls
    null_steps = [
        s for s, flag in zip(nc["step"], nc["is_null"], strict=True) if flag > 0.5
    ]
    for i, ns in enumerate(null_steps):
        color = "#f737bd" if i == 0 else "#5d11bf"
        lbl = (
            "Step 11 depth-clip false null"
            if i == 0
            else ("Later void nulls (flipped MLH)" if i == 1 else None)
        )
        ax_ev.axvspan(ns - 0.5, ns + 0.5, color=color, alpha=0.18, label=lbl)

    ax_ev.plot(
        bc["step"],
        bc["good_ev"],
        color="#00a0df",
        lw=2.0,
        ls=":",
        alpha=0.85,
        label=f"Baseline true pose (ends step {base_data['end']['steps']}, "
        f"{base_data['end']['rot_err']:.1f}°)",
    )
    ax_ev.plot(
        nc["step"],
        nc["good_ev"],
        color="#00a0df",
        lw=2.4,
        marker="o",
        markersize=3,
        label="NullObs true pose (<20°)",
    )
    ax_ev.plot(
        nc["step"],
        nc["flip_ev"],
        color="#ffbe31",
        lw=2.4,
        ls="--",
        marker="s",
        markersize=3,
        label=(
            f"NullObs 180°-flipped twin "
            f"(wins step {null_data['end']['steps']}, "
            f"{null_data['end']['rot_err']:.1f}°)"
        ),
    )
    ax_ev.annotate(
        "5 cm clip -> false null\n"
        "drops true pose 10.0 -> 8.5\n"
        "(below 9.4 flipped twin!)",
        xy=(11.0, 8.5),
        xytext=(16.5, 4.0),
        fontsize=8.5,
        fontweight="bold",
        color="#a50e0e",
        arrowprops={"arrowstyle": "->", "color": "#a50e0e", "lw": 1.4},
    )
    ax_ev.set_xlabel("Matching Step")
    ax_ev.set_ylabel("Max Hypothesis Evidence ('sugar_box')")
    ax_ev.set_title(
        "Consequence on Evidence: True Pose vs. 180°-Flipped Twin\n"
        "A single 4.1 mm depth-clip miss flips the pose & doubles episode length",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_ev.grid(visible=True, alpha=0.3)
    ax_ev.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Surface-Agent 5 cm Depth-Clip False Null: "
        "'sugar_box' (ep=8, randrot_noise_10simobj)",
        fontsize=13,
        fontweight="bold",
    )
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

    print("Capturing Baseline ep=8 ('sugar_box')...")
    base_data = _capture_ep8(use_noop=True)
    print(f"  Baseline end: {base_data['end']}")
    print("Capturing Null-Observation ep=8 ('sugar_box')...")
    null_data = _capture_ep8(use_noop=False)
    print(f"  NullObs  end: {null_data['end']}")

    out_file = args.output_dir / "sugar_box_depth_clip_jump.png"
    plot_depth_clip_jump(base_data, null_data, out_file)
    print(f"Saved figure to {out_file}")


if __name__ == "__main__":
    main()
