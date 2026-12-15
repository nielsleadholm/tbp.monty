# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Visualize the 3x3x3 Gaussian-like top-down attention voxel cube.

Demonstrates ``GraphLM.propose_region()`` using ``AttentionRegion.gaussian_like``
voxelized by ``DefaultAttentionSystem(voxel_size=0.005)``:
  - A 15x15x15 mm cube of 27 top-down voxels:
    - 1 center 5x5x5 mm voxel at ``MAX_WEIGHT = 1.0``
    - 26 neighboring 5x5x5 mm voxels (faces, edges, corners) at ``0.5``
  - On-object percepts landing anywhere inside the 27-voxel cube count as hits.
  - Misses emit a ``AbsentAttendedPercept`` located at the center of the highest-weight
    (center) voxel and clear the ``top_down`` tag on all 27 voxels.

Usage:
    python tools/absent_attended_percept_demo/plot_gaussian_like_attention.py \
        --output-dir tools/absent_attended_percept_demo/output
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from tbp.monty.attention.attention_system import DefaultAttentionSystem
from tbp.monty.attention.absent_attended_percept import (
    TopDownAbsentAttendedPerceptPolicy,
)
from tbp.monty.cmp import Goal, Message
from tbp.monty.frameworks.models.graph_matching import GraphLM
from tbp.monty.geometry import SurfaceNormal, SurfacePoseVectors


def _make_sm_message(
    location: np.ndarray, *, on_object: bool = True, sender_id: str = "patch"
) -> Message:
    return Message(
        location=location,
        morphological_features={
            "pose_vectors": SurfacePoseVectors(np.eye(3)),
            "pose_fully_defined": True,
            "on_object": float(on_object),
        },
        non_morphological_features={},
        confidence=1.0,
        pass_message=True,
        sender_id=sender_id,
        sender_type="SM",
        process_features_in_lm=on_object,
    )


def run_demo() -> dict:
    """Build a Gaussian-like top-down attention grid from a GraphLM goal.

    Returns:
        Dictionary with the voxel grid, goal location, hit/miss examples, and
        resulting ``AbsentAttendedPercept`` location.
    """
    voxel_size = 0.005  # 5 mm voxels -> 3x3x3 = 15x15x15 mm cube
    goal_loc = np.array([0.0112, 0.0238, 0.0309])  # off-center inside voxel (2, 4, 6)

    lm = GraphLM()
    lm._goals = [
        Goal(
            location=goal_loc,
            morphological_features={
                "pose_vectors": SurfaceNormal(np.array([0.0, 0.0, 1.0])),
                "pose_fully_defined": None,
                "on_object": 1,
            },
            non_morphological_features=None,
            confidence=1.0,
            pass_message=True,
            sender_id="LM_0",
            sender_type="GSG",
            process_features_in_lm=True,
            goal_tolerances=None,
        )
    ]

    region = lm.propose_region()
    system = DefaultAttentionSystem(
        voxel_size=voxel_size,
        absent_attended_percept_policy=TopDownAbsentAttendedPerceptPolicy(),
    )
    system.step(lm._goals, [region])
    grid_df = system._grid.to_pandas().copy()

    # Example 1: On-object percept landing in a neighbor voxel (4.2 mm from goal) -> HIT
    neighbor_hit_loc = np.array([0.0154, 0.0265, 0.0325])
    hit_out = system.attend([_make_sm_message(neighbor_hit_loc, on_object=True)])
    assert hit_out[0] is not None and not hit_out[0].is_absent_attended_percept()

    # Re-propose same region and test Example 2: percept outside the 15 mm cube -> MISS
    system.step(lm._goals, [region])
    miss_loc = np.array([0.0245, 0.0290, 0.0325])
    miss_out = system.attend([_make_sm_message(miss_loc, on_object=False)])
    assert miss_out[0] is not None and miss_out[0].is_absent_attended_percept()

    return {
        "voxel_size": voxel_size,
        "goal_loc": goal_loc,
        "grid_df": grid_df,
        "neighbor_hit_loc": neighbor_hit_loc,
        "miss_loc": miss_loc,
        "null_msg_loc": miss_out[0].location.copy(),
        "null_msg_voxel": miss_out[0].info["voxel"],
        "null_msg_weight": miss_out[0].info["weight"],
    }


def plot_gaussian_like_attention(data: dict, output_path: Path) -> None:
    """Render 3-panel visualization of the 15x15x15 mm Gaussian-like attention cube."""
    voxel_size = data["voxel_size"]
    grid_df = data["grid_df"]
    goal_loc = data["goal_loc"]
    hit_loc = data["neighbor_hit_loc"]
    miss_loc = data["miss_loc"]
    null_loc = data["null_msg_loc"]

    coords = np.array(list(grid_df.index), dtype=int)
    weights = grid_df["weight"].to_numpy()
    min_idx = coords.min(axis=0)
    rel = coords - min_idx  # 0..2 along each axis

    # Build 3x3x3 occupancy and color arrays (coordinates in mm relative to cube center)
    center_mm = (min_idx + 1.5) * voxel_size * 1000.0
    filled_outer = np.zeros((3, 3, 3), dtype=bool)
    filled_center = np.zeros((3, 3, 3), dtype=bool)
    slice_weights = np.zeros((3, 3), dtype=np.float64)

    for (ix, iy, iz), w in zip(rel, weights, strict=True):
        if np.isclose(w, 1.0):
            filled_center[ix, iy, iz] = True
        else:
            filled_outer[ix, iy, iz] = True
        if iz == 1:
            slice_weights[iy, ix] = w

    # Edge coordinates in mm relative to center voxel center ([-7.5, -2.5, +2.5, +7.5])
    edges_1d = np.linspace(-7.5, 7.5, 4)
    xg, yg, zg = np.meshgrid(edges_1d, edges_1d, edges_1d, indexing="ij")

    goal_rel_mm = goal_loc * 1000.0 - center_mm
    hit_rel_mm = hit_loc * 1000.0 - center_mm
    miss_rel_mm = miss_loc * 1000.0 - center_mm
    null_rel_mm = null_loc * 1000.0 - center_mm

    fig = plt.figure(figsize=(16.5, 5.5), dpi=150)

    # --- Panel 1: 3D voxel cube (15x15x15 mm outer @ 0.5, 5x5x5 mm center @ 1.0) ---
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    ax3d.voxels(
        xg,
        yg,
        zg,
        filled_outer,
        facecolors="#5d11bf26",
        edgecolors="#5d11bf66",
        linewidth=0.6,
    )
    ax3d.voxels(
        xg,
        yg,
        zg,
        filled_center,
        facecolors="#ffbe31dd",
        edgecolors="#5d11bf",
        linewidth=1.2,
    )
    ax3d.scatter(
        [goal_rel_mm[0]],
        [goal_rel_mm[1]],
        [goal_rel_mm[2]],
        s=110,
        marker="*",
        color="#111111",
        zorder=10,
        label="Proposed goal location",
    )
    ax3d.scatter(
        [hit_rel_mm[0]],
        [hit_rel_mm[1]],
        [hit_rel_mm[2]],
        s=75,
        marker="o",
        color="#008e42",
        edgecolors="black",
        linewidths=0.7,
        zorder=10,
        label="Neighbor percept (HIT)",
    )
    ax3d.scatter(
        [miss_rel_mm[0]],
        [miss_rel_mm[1]],
        [miss_rel_mm[2]],
        s=85,
        marker="X",
        color="#f737bd",
        zorder=10,
        label="Outside cube (MISS)",
    )
    ax3d.set_xlabel("X rel. center (mm)")
    ax3d.set_ylabel("Y rel. center (mm)")
    ax3d.set_zlabel("Z rel. center (mm)")
    ax3d.set_xlim(-10.0, 14.0)
    ax3d.set_ylim(-10.0, 10.0)
    ax3d.set_zlim(-10.0, 10.0)
    ax3d.set_box_aspect((24.0, 20.0, 20.0))
    ax3d.set_title(
        "3D Top-Down Attention Cube\n"
        "15x15x15 mm (26 neighbors @ 0.5) + 5x5x5 mm center @ 1.0",
        fontsize=10,
    )
    ax3d.view_init(elev=22, azim=-52)
    cube_handles = [
        Patch(facecolor="#ffbe31dd", edgecolor="#5d11bf", label="Center voxel (w=1.0)"),
        Patch(
            facecolor="#5d11bf33",
            edgecolor="#5d11bf",
            label="26 neighbors (w=0.5)",
        ),
    ]
    h_pts, _ = ax3d.get_legend_handles_labels()
    ax3d.legend(
        handles=cube_handles + h_pts,
        loc="upper left",
        fontsize=7.5,
    )

    # --- Panel 2: 2D XY mid-plane slice (z = center voxel) ---
    ax2d = fig.add_subplot(1, 3, 2)
    tbp_cmap = LinearSegmentedColormap.from_list(
        "tbp_attn", ["#ffffff", "#00a0df", "#5d11bf", "#ffbe31"]
    )
    im = ax2d.imshow(
        slice_weights,
        origin="lower",
        extent=(-7.5, 7.5, -7.5, 7.5),
        cmap=tbp_cmap,
        vmin=0.0,
        vmax=1.0,
    )
    for edge in edges_1d:
        ax2d.axvline(edge, color="#333333", linewidth=1.0)
        ax2d.axhline(edge, color="#333333", linewidth=1.0)
    cell_centers = [-5.0, 0.0, 5.0]
    for iy, cy in enumerate(cell_centers):
        for ix, cx in enumerate(cell_centers):
            w = slice_weights[iy, ix]
            ax2d.text(
                cx,
                cy - 1.5,
                f"w={w:.1f}",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold" if np.isclose(w, 1.0) else "normal",
                color="#111111" if np.isclose(w, 1.0) else "#ffffff",
            )

    ax2d.scatter(
        [goal_rel_mm[0]],
        [goal_rel_mm[1]],
        s=150,
        marker="*",
        color="#111111",
        zorder=6,
        label="Goal location",
    )
    ax2d.scatter(
        [null_rel_mm[0]],
        [null_rel_mm[1]],
        s=120,
        marker="s",
        facecolors="none",
        edgecolors="#5d11bf",
        linewidths=2.4,
        zorder=7,
        label="AbsentAttendedPercept location (max-w center)",
    )
    ax2d.scatter(
        [hit_rel_mm[0]],
        [hit_rel_mm[1]],
        s=85,
        marker="o",
        color="#008e42",
        edgecolors="black",
        zorder=6,
        label=f"Hit in neighbor ({np.linalg.norm(hit_loc - goal_loc)*1000:.1f} mm)",
    )
    ax2d.scatter(
        [miss_rel_mm[0]],
        [miss_rel_mm[1]],
        s=95,
        marker="X",
        color="#f737bd",
        zorder=6,
        label="Miss outside cube",
    )
    ax2d.annotate(
        "",
        xy=(null_rel_mm[0], null_rel_mm[1]),
        xytext=(miss_rel_mm[0], miss_rel_mm[1]),
        arrowprops={"arrowstyle": "->", "color": "#5d11bf", "lw": 1.8, "ls": "--"},
        zorder=5,
    )
    ax2d.set_xlim(-9.5, 14.5)
    ax2d.set_ylim(-9.5, 9.5)
    ax2d.set_aspect("equal")
    ax2d.set_xlabel("X rel. center voxel (mm)")
    ax2d.set_ylabel("Y rel. center voxel (mm)")
    ax2d.set_title(
        "Mid-Plane Cross-Section (z = center)\n"
        "Neighbors absorb landing error; misses report center voxel",
        fontsize=10,
    )
    ax2d.legend(loc="lower right", fontsize=7.5)
    fig.colorbar(im, ax=ax2d, fraction=0.046, pad=0.04, label="Attention weight")

    # --- Panel 3: Weight profile across 3x3x3 cube ---
    ax_bar = fig.add_subplot(1, 3, 3)
    categories = [
        "Center voxel\n(5x5x5 mm)",
        "Face neighbors\n(6 voxels)",
        "Edge neighbors\n(12 voxels)",
        "Corner neighbors\n(8 voxels)",
    ]
    bar_weights = [1.0, 0.5, 0.5, 0.5]
    bar_colors = ["#ffbe31", "#5d11bf", "#00a0df", "#008e42"]
    bars = ax_bar.bar(categories, bar_weights, color=bar_colors, edgecolor="#333333")
    for bar, w, cnt in zip(bars, bar_weights, [1, 6, 12, 8], strict=True):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            w + 0.03,
            f"w={w:.1f}\n(n={cnt})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_bar.set_ylim(0, 1.25)
    ax_bar.set_ylabel("Top-Down Attention Weight")
    ax_bar.set_title(
        "Voxel Weight Distribution (Total = 27 Voxels)\n"
        "Unique peak at center -> unambiguous AbsentAttendedPercept location",
        fontsize=10,
    )
    ax_bar.grid(visible=True, axis="y", alpha=0.3)

    fig.suptitle(
        "GraphLM.propose_region(): Gaussian-Like 15x15x15 mm Top-Down Attention Cube",
        fontsize=12.5,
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

    data = run_demo()
    out_file = args.output_dir / "gaussian_like_top_down_attention.png"
    plot_gaussian_like_attention(data, out_file)
    print(f"Saved figure to {out_file}")
    print(f"Total voxels: {len(data['grid_df'])}")
    print(
        f"AbsentAttendedPercept location: {np.round(data['null_msg_loc'], 5).tolist()} "
        f"(voxel={data['null_msg_voxel']}, weight={data['null_msg_weight']})"
    )


if __name__ == "__main__":
    main()
