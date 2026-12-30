# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Render textured YCB 'mug' and 'e_cups' side-by-side at 1:1 physical scale.

Uses MuJoCo offscreen orthographic cameras (side view and top-down view) so
both textured meshes sit on the same baseline with zero perspective distortion,
highlighting their distinct physical dimensions (height, body diameter, and
taper) in addition to the handle and shade of red.

Usage:
    .venv/bin/python tools/AAP_scripts/plot_ycb_mug_vs_e_cup.py \
        --output-path ../results/AAP_analysis/script_outputs/ycb_mug_vs_e_cup.png
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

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


def _load_obj_vertices(obj_path: Path) -> np.ndarray:
    """Parse vertex coordinates (in meters) from a Wavefront OBJ file.

    Returns:
        Array of shape ``(N, 3)`` containing ``(x, y, z)`` vertices.
    """
    verts: list[list[float]] = []
    with obj_path.open() as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(verts, dtype=np.float64)


def _measure_object(obj_path: Path, *, is_mug: bool) -> dict[str, float]:
    """Compute physical dimensions (cm) and alignment parameters (m / rad).

    Returns:
        Dictionary with centroid, z_min, handle angle (for mug), and cm dimensions.
    """
    v = _load_obj_vertices(obj_path)
    z_min = float(v[:, 2].min())
    z_max = float(v[:, 2].max())
    height_cm = (z_max - z_min) * 100.0

    z_rel = v[:, 2] - z_min
    top_xy = v[z_rel > (z_max - z_min) * 0.92, :2]
    # Cylinder center from the circular rim (unaffected by the handle below the rim)
    cx = float(0.5 * (top_xy[:, 0].min() + top_xy[:, 0].max()))
    cy = float(0.5 * (top_xy[:, 1].min() + top_xy[:, 1].max()))
    rel_xy = v[:, :2] - np.array([cx, cy])
    r = np.linalg.norm(rel_xy, axis=1)

    info: dict[str, float] = {
        "cx": cx,
        "cy": cy,
        "z_min": z_min,
        "height_cm": height_cm,
    }
    if is_mug:
        handle_pts = rel_xy[r > np.percentile(r, 94)]
        handle_angle = float(
            np.arctan2(handle_pts[:, 1].mean(), handle_pts[:, 0].mean())
        )
        h_dir = np.array([np.cos(handle_angle), np.sin(handle_angle)])
        perp = np.array([-h_dir[1], h_dir[0]])
        proj_h = rel_xy @ h_dir
        proj_p = rel_xy @ perp
        info["handle_angle_rad"] = handle_angle
        info["total_width_cm"] = float((proj_h.max() - proj_h.min()) * 100.0)
        info["body_diam_cm"] = float((proj_p.max() - proj_p.min()) * 100.0)
    else:
        top_r = np.linalg.norm(rel_xy[z_rel > (z_max - z_min) * 0.90], axis=1)
        bot_r = np.linalg.norm(rel_xy[z_rel < (z_max - z_min) * 0.10], axis=1)
        info["rim_diam_cm"] = float(2.0 * np.percentile(top_r, 95) * 100.0)
        info["base_diam_cm"] = float(2.0 * np.percentile(bot_r, 95) * 100.0)
    return info


def _quat_z(angle_rad: float) -> str:
    """Return a MuJoCo ``w x y z`` quaternion string for rotation about +Z."""
    return f"{np.cos(angle_rad / 2.0):.8f} 0 0 {np.sin(angle_rad / 2.0):.8f}"


def _build_mujoco_xml(
    mug_dir: Path,
    cup_dir: Path,
    mug_info: dict[str, float],
    cup_info: dict[str, float],
    *,
    mug_x: float,
    cup_x: float,
    side_fovy_m: float,
    side_z_center_m: float,
    top_fovy_m: float,
) -> str:
    """Build an MJCF XML placing textured mug and e_cups side-by-side at z=0.

    Returns:
        MJCF XML string.
    """
    # Rotate mug so its handle points cleanly along -X (left, away from e_cups)
    mug_rot_z = np.pi - mug_info["handle_angle_rad"]
    cos_m, sin_m = np.cos(mug_rot_z), np.sin(mug_rot_z)
    # Offset so the rotated mug body center sits at (mug_x, 0) and base at z=0
    rot_cx = cos_m * mug_info["cx"] - sin_m * mug_info["cy"]
    rot_cy = sin_m * mug_info["cx"] + cos_m * mug_info["cy"]
    mug_pos = f"{mug_x - rot_cx:.6f} {-rot_cy:.6f} {-mug_info['z_min']:.6f}"
    mug_quat = _quat_z(mug_rot_z)

    # Center e_cups body at (cup_x, 0) and base at z=0
    cup_pos = f"{cup_x - cup_info['cx']:.6f} {-cup_info['cy']:.6f} {-cup_info['z_min']:.6f}"

    mug_obj = (mug_dir / "textured.obj").resolve()
    mug_tex = (mug_dir / "texture_map.png").resolve()
    cup_obj = (cup_dir / "textured.obj").resolve()
    cup_tex = (cup_dir / "texture_map.png").resolve()

    return f"""
    <mujoco model="ycb_mug_vs_e_cup">
      <visual>
        <global offwidth="1600" offheight="1200"/>
        <headlight diffuse="0.55 0.55 0.55" ambient="0.45 0.45 0.45" specular="0.15 0.15 0.15"/>
        <rgba haze="1 1 1 0"/>
      </visual>
      <asset>
        <texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>
        <mesh name="mug_mesh" file="{mug_obj}"/>
        <texture name="mug_tex" type="2d" file="{mug_tex}"/>
        <material name="mug_mat" texture="mug_tex" specular="0.15" shininess="0.2" reflectance="0"/>
        <mesh name="cup_mesh" file="{cup_obj}"/>
        <texture name="cup_tex" type="2d" file="{cup_tex}"/>
        <material name="cup_mat" texture="cup_tex" specular="0.15" shininess="0.2" reflectance="0"/>
      </asset>
      <worldbody>
        <light pos="0.0 -0.8 0.6" dir="0 0.8 -0.5" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1" castshadow="false"/>
        <light pos="-0.6 -0.4 0.5" dir="0.6 0.4 -0.5" diffuse="0.30 0.30 0.30" specular="0.05 0.05 0.05" castshadow="false"/>
        <light pos="0.6 -0.4 0.5" dir="-0.6 0.4 -0.5" diffuse="0.30 0.30 0.30" specular="0.05 0.05 0.05" castshadow="false"/>

        <camera name="side_ortho" mode="fixed" projection="orthographic"
                pos="0.0 -0.60 {side_z_center_m:.6f}"
                xyaxes="1 0 0 0 0 1"
                fovy="{side_fovy_m:.6f}"/>
        <camera name="top_ortho" mode="fixed" projection="orthographic"
                pos="0.0 0.0 0.60"
                xyaxes="1 0 0 0 1 0"
                fovy="{top_fovy_m:.6f}"/>

        <body name="mug" pos="{mug_pos}" quat="{mug_quat}">
          <geom type="mesh" mesh="mug_mesh" material="mug_mat"/>
        </body>
        <body name="e_cups" pos="{cup_pos}">
          <geom type="mesh" mesh="cup_mesh" material="cup_mat"/>
        </body>
      </worldbody>
    </mujoco>
    """


def render_comparison(
    ycb_dir: Path,
    output_path: Path,
) -> tuple[Path, dict[str, float], dict[str, float]]:
    """Render side and top-down orthographic comparisons and save PNG.

    Returns:
        Tuple of ``(output_path, mug_info, cup_info)``.
    """
    mug_dir = ycb_dir / "mug"
    cup_dir = ycb_dir / "e_cups"
    mug_info = _measure_object(mug_dir / "textured.obj", is_mug=True)
    cup_info = _measure_object(cup_dir / "textured.obj", is_mug=False)

    # Horizontal centers (m): mug body at -5.8 cm (handle extends left to ~-12.5 cm),
    # e_cups body at +6.8 cm (extends from ~+3.0 cm to ~+10.6 cm)
    mug_x = -0.058
    cup_x = 0.068

    # Orthographic camera vertical spans (m) and image aspect ratios
    side_w, side_h = 1400, 760
    side_fovy_m = 0.145  # 14.5 cm vertical span
    side_z_center_m = 0.048  # center at z = 4.8 cm (so z spans [-2.45, 12.05] cm)
    side_fovx_m = side_fovy_m * (side_w / side_h)

    top_w, top_h = 1400, 760
    top_fovy_m = 0.145  # 14.5 cm vertical span (Y: [-7.25, +7.25] cm)
    top_fovx_m = top_fovy_m * (top_w / top_h)

    xml = _build_mujoco_xml(
        mug_dir,
        cup_dir,
        mug_info,
        cup_info,
        mug_x=mug_x,
        cup_x=cup_x,
        side_fovy_m=side_fovy_m,
        side_z_center_m=side_z_center_m,
        top_fovy_m=top_fovy_m,
    )

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    with mujoco.Renderer(model, height=side_h, width=side_w) as renderer:
        renderer.update_scene(data, camera="side_ortho")
        side_img = renderer.render().copy()
        renderer.update_scene(data, camera="top_ortho")
        top_img = renderer.render().copy()

    # Convert extents to cm for exact physical axes
    side_xmin = -side_fovx_m * 50.0
    side_xmax = side_fovx_m * 50.0
    side_zmin = (side_z_center_m - side_fovy_m / 2.0) * 100.0
    side_zmax = (side_z_center_m + side_fovy_m / 2.0) * 100.0

    top_xmin = -top_fovx_m * 50.0
    top_xmax = top_fovx_m * 50.0
    top_ymin = -top_fovy_m * 50.0
    top_ymax = top_fovy_m * 50.0

    fig, (ax_side, ax_top) = plt.subplots(
        1,
        2,
        figsize=(14.5, 5.4),
        dpi=220,
        gridspec_kw={"wspace": 0.18},
    )

    # --- Panel A: Side Orthographic View ---
    ax_side.imshow(
        side_img,
        extent=[side_xmin, side_xmax, side_zmin, side_zmax],
        origin="upper",
        aspect="equal",
    )

    mug_h = mug_info["height_cm"]
    cup_h = cup_info["height_cm"]
    ax_side.text(
        mug_x * 100.0 - 0.8,
        mug_h + 0.6,
        f"YCB mug\nheight: {mug_h:.1f} cm\nbody Ø: {mug_info['body_diam_cm']:.1f} cm "
        f"(with handle: {mug_info['total_width_cm']:.1f} cm)",
        ha="center",
        va="bottom",
        fontsize=9.5,
    )
    ax_side.text(
        cup_x * 100.0,
        cup_h + 0.6,
        f'YCB "e" cup\nheight: {cup_h:.1f} cm\nrim Ø: {cup_info["rim_diam_cm"]:.1f} cm '
        f"(base Ø: {cup_info['base_diam_cm']:.1f} cm)",
        ha="center",
        va="bottom",
        fontsize=9.5,
    )

    ax_side.set_xlim(-13.5, 13.0)
    ax_side.set_ylim(-0.5, 12.2)
    ax_side.set_yticks([0, 2, 4, 6, 8, 10])
    ax_side.set_xlabel("Horizontal Position (cm)", fontsize=11.0)
    ax_side.set_ylabel("Height (cm)", fontsize=11.0)
    ax_side.set_title("Side View (Orthographic, 1:1 Scale)", fontsize=12.0, pad=8)

    # --- Panel B: Top-Down Orthographic View ---
    ax_top.imshow(
        top_img,
        extent=[top_xmin, top_xmax, top_ymin, top_ymax],
        origin="upper",
        aspect="equal",
    )
    ax_top.text(
        mug_x * 100.0 - 0.8,
        5.3,
        f"YCB mug (body Ø {mug_info['body_diam_cm']:.1f} cm)",
        ha="center",
        va="bottom",
        fontsize=9.5,
    )
    ax_top.text(
        cup_x * 100.0,
        5.3,
        f'YCB "e" cup (rim Ø {cup_info["rim_diam_cm"]:.1f} cm)',
        ha="center",
        va="bottom",
        fontsize=9.5,
    )
    ax_top.set_xlim(-13.5, 13.0)
    ax_top.set_ylim(-6.8, 6.8)
    ax_top.set_yticks([-6, -4, -2, 0, 2, 4, 6])
    ax_top.set_xlabel("Horizontal Position (cm)", fontsize=11.0)
    ax_top.set_ylabel("Depth (cm)", fontsize=11.0)
    ax_top.set_title("Top-Down View (Orthographic, 1:1 Scale)", fontsize=12.0, pad=8)

    fig.suptitle(
        'Physical Dimension Comparison: YCB "mug" vs. YCB "e" cup',
        fontsize=13.5,
        y=0.96,
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.06, right=0.98, wspace=0.18)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path, mug_info, cup_info


def main() -> None:
    default_ycb = (
        Path(os.environ.get("MONTY_DATA", "~/tbp/data")).expanduser()
        / "mujoco"
        / "objects"
        / "ycb"
    )
    default_out = (
        Path(__file__).resolve().parents[3]
        / "results"
        / "AAP_analysis"
        / "script_outputs"
        / "ycb_mug_vs_e_cup.png"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ycb-dir",
        type=Path,
        default=default_ycb,
        help="Directory containing MuJoCo YCB object folders (mug/, e_cups/).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=default_out,
        help="Destination path for the rendered PNG figure.",
    )
    args = parser.parse_args()

    out, mug_info, cup_info = render_comparison(args.ycb_dir, args.output_path)
    print(
        f"YCB mug   : height={mug_info['height_cm']:.2f} cm, "
        f"body_diam={mug_info['body_diam_cm']:.2f} cm, "
        f"total_width={mug_info['total_width_cm']:.2f} cm"
    )
    print(
        f"YCB e_cups: height={cup_info['height_cm']:.2f} cm, "
        f"rim_diam={cup_info['rim_diam_cm']:.2f} cm, "
        f"base_diam={cup_info['base_diam_cm']:.2f} cm"
    )
    print(f"Saved figure: {out}")


if __name__ == "__main__":
    main()
