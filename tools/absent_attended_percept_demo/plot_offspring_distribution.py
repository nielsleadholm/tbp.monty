# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Visualize the Difference-of-Gaussians offspring hypothesis sampling distribution.

Plots both the SO(3) rotation perturbation distribution and the 3D object-frame
location (xyz) perturbation distribution used by ``OffspringHypothesisSampler``:
  - Row 1 (SO(3) Rotation Space):
      1. Analytical radial DoG PDF vs. outer half-normal envelope, empirical
         histogram (Monte Carlo), and rug plot of ``num_offspring`` draws.
      2. 3D axis-angle scatter of the sampled rotation vectors around the MLH.
      3. Tangent-plane projection of how a reference surface normal fans out
         under the sampled SO(3) perturbations.
  - Row 2 (3D Object Location Space, xyz):
      1. Analytical radial DoG PDF (mm) vs. outer half-normal envelope,
         empirical histogram, and rug plot of ``num_offspring`` draws, with
         reference lines for ``cull_radius`` (5 mm) and ``max_match_distance``
         (10 mm).
      2. 3D scatter of the sampled ``(dx, dy, dz)`` offsets around the MLH.
      3. Joint ``(θ, ||Δx||)`` perturbation density contour with the ``N``
         sampled offspring, showing the carved-out low-density region near the
         MLH origin ``(0°, 0 mm)``.

Usage:
    python tools/absent_attended_percept_demo/plot_offspring_distribution.py \
        --output-dir tools/absent_attended_percept_demo/output
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

from tbp.monty.frameworks.models.evidence_matching.offspring_sampling import (
    OffspringHypothesisSampler,
    sample_dog_3d_offsets,
    sample_dog_radii,
    sample_dog_so3_rotations,
)
from tbp.monty.geometry import Rotation


def dog_radial_pdf(
    radii: np.ndarray,
    sigma_outer: float,
    sigma_inner: float,
    dip_weight: float = 1.0,
    max_radius: float | None = None,
) -> np.ndarray:
    """Evaluate the normalized 1D radial Difference-of-Gaussians PDF on r >= 0.

    Returns:
        Normalized PDF values with the same shape as ``radii``.
    """
    r = np.asarray(radii, dtype=np.float64)
    unnorm = np.exp(-0.5 * (r / sigma_outer) ** 2) - dip_weight * np.exp(
        -0.5 * (r / sigma_inner) ** 2
    )
    valid = r >= 0.0
    if max_radius is not None:
        valid = valid & (r <= max_radius)
        norm = math.sqrt(math.pi / 2.0) * (
            sigma_outer * float(erf(max_radius / (math.sqrt(2.0) * sigma_outer)))
            - dip_weight
            * sigma_inner
            * float(erf(max_radius / (math.sqrt(2.0) * sigma_inner)))
        )
    else:
        norm = math.sqrt(math.pi / 2.0) * (sigma_outer - dip_weight * sigma_inner)
    return np.where(valid, unnorm / norm, 0.0)


def dog_radial_mode(
    sigma_outer: float,
    sigma_inner: float,
    dip_weight: float = 1.0,
) -> float:
    """Return the analytical mode of the radial DoG PDF on r >= 0."""
    ratio = dip_weight * (sigma_outer / sigma_inner) ** 2
    if ratio <= 1.0:
        return 0.0
    inv_diff = (1.0 / sigma_inner**2) - (1.0 / sigma_outer**2)
    return math.sqrt(2.0 * math.log(ratio) / inv_diff)


def dog_radial_mean(
    sigma_outer: float,
    sigma_inner: float,
    dip_weight: float = 1.0,
) -> float:
    """Return the analytical mean of the untruncated radial DoG PDF on r >= 0."""
    return (
        math.sqrt(2.0 / math.pi)
        * (sigma_outer**2 - dip_weight * sigma_inner**2)
        / (sigma_outer - dip_weight * sigma_inner)
    )


def _half_normal_pdf(r: np.ndarray, sigma: float) -> np.ndarray:
    return np.sqrt(2.0 / np.pi) / sigma * np.exp(-0.5 * (r / sigma) ** 2)


def _draw_wireframe_sphere(
    ax: plt.Axes, radius: float, color: str, alpha: float = 0.18
) -> None:
    u = np.linspace(0.0, 2.0 * np.pi, 24)
    v = np.linspace(0.0, np.pi, 16)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, color=color, alpha=alpha, linewidth=0.5)


def plot_offspring_distribution(
    *,
    num_offspring: int = 50,
    num_mc_samples: int = 25_000,
    rot_sigma_outer_deg: float = 5.0,
    rot_sigma_inner_deg: float = 1.0,
    loc_sigma_outer: float = 0.0025,
    loc_sigma_inner: float = 0.0005,
    dip_weight: float = 1.0,
    seed: int = 42,
    output_dir: Path = Path("tools/absent_attended_percept_demo/output"),
) -> Path:
    """Render and save the parameterized offspring sampling distribution figure.

    Returns:
        Path to the saved PNG image.
    """
    rng = np.random.RandomState(seed)
    sampler = OffspringHypothesisSampler(
        num_offspring=num_offspring,
        rotation_sigma_outer_deg=rot_sigma_outer_deg,
        rotation_sigma_inner_deg=rot_sigma_inner_deg,
        location_sigma_outer=loc_sigma_outer,
        location_sigma_inner=loc_sigma_inner,
        dip_weight=dip_weight,
    )

    # Sample the actual offspring batch around identity rotation & origin
    base_loc = np.zeros(3, dtype=np.float64)
    base_rot = Rotation.identity()
    offspring = sampler.sample(
        mlh_location=base_loc,
        mlh_rotation=base_rot,
        initial_evidence=0.0,
        rng=rng,
    )

    # Extract offspring SO(3) rotation vectors (deg) and xyz offsets (mm)
    rot_vecs_deg = np.array(
        [Rotation.from_matrix(m).as_rotvec(degrees=True) for m in offspring.poses]
    )
    rot_angles_deg = np.linalg.norm(rot_vecs_deg, axis=1)
    loc_offsets_mm = offspring.locations * 1000.0
    loc_dists_mm = np.linalg.norm(loc_offsets_mm, axis=1)

    # Large Monte Carlo draws to validate empirical histograms against analytical PDFs
    mc_rot_deg = sample_dog_radii(
        num_samples=num_mc_samples,
        sigma_outer=rot_sigma_outer_deg,
        sigma_inner=rot_sigma_inner_deg,
        rng=rng,
        dip_weight=dip_weight,
        max_radius=180.0,
    )
    loc_outer_mm = loc_sigma_outer * 1000.0
    loc_inner_mm = loc_sigma_inner * 1000.0
    mc_loc_offsets_mm = (
        sample_dog_3d_offsets(
            num_samples=num_mc_samples,
            sigma_outer=loc_sigma_outer,
            sigma_inner=loc_sigma_inner,
            rng=rng,
            dip_weight=dip_weight,
        )
        * 1000.0
    )
    mc_loc_dists_mm = np.linalg.norm(mc_loc_offsets_mm, axis=1)
    mc_rot_mats = sample_dog_so3_rotations(
        base_rotation=base_rot,
        num_samples=2_000,
        sigma_outer_deg=rot_sigma_outer_deg,
        sigma_inner_deg=rot_sigma_inner_deg,
        rng=rng,
        dip_weight=dip_weight,
    )

    fig = plt.figure(figsize=(17.5, 10.2), constrained_layout=True)
    fig.suptitle(
        "Offspring Hypothesis Sampling Distribution "
        "(Radial Difference-of-Gaussians)\n"
        f"N = {num_offspring} offspring | dip_weight = {dip_weight:.2f} | "
        f"SO(3): $\\sigma_{{outer}}$ = {rot_sigma_outer_deg:.1f}°, "
        f"$\\sigma_{{inner}}$ = {rot_sigma_inner_deg:.1f}° | "
        f"xyz: $\\sigma_{{outer}}$ = {loc_outer_mm:.1f} mm, "
        f"$\\sigma_{{inner}}$ = {loc_inner_mm:.1f} mm",
        fontsize=13,
        fontweight="bold",
    )

    # =====================================================================
    # Row 1: SO(3) Rotation Space
    # =====================================================================
    rot_max_plot = max(rot_sigma_outer_deg * 3.2, float(np.max(rot_angles_deg)) * 1.15)
    r_deg = np.linspace(0.0, rot_max_plot, 600)
    rot_pdf = dog_radial_pdf(
        r_deg,
        sigma_outer=rot_sigma_outer_deg,
        sigma_inner=rot_sigma_inner_deg,
        dip_weight=dip_weight,
        max_radius=180.0,
    )
    rot_mode = dog_radial_mode(rot_sigma_outer_deg, rot_sigma_inner_deg, dip_weight)
    rot_mean = dog_radial_mean(rot_sigma_outer_deg, rot_sigma_inner_deg, dip_weight)
    rot_p95 = float(np.percentile(mc_rot_deg, 95))

    ax1 = fig.add_subplot(2, 3, 1)
    ax1.hist(
        mc_rot_deg,
        bins=60,
        range=(0.0, rot_max_plot),
        density=True,
        color="#3b82f6",
        alpha=0.35,
        label=f"Empirical MC (n={num_mc_samples:,})",
    )
    ax1.plot(
        r_deg,
        rot_pdf,
        color="#1d4ed8",
        linewidth=2.3,
        label="DoG radial PDF",
    )
    ax1.plot(
        r_deg,
        _half_normal_pdf(r_deg, rot_sigma_outer_deg),
        color="#64748b",
        linestyle="--",
        linewidth=1.3,
        label=f"Outer half-normal ($\\sigma$={rot_sigma_outer_deg:.1f}°)",
    )
    ax1.axvline(
        rot_mode,
        color="#0f766e",
        linestyle=":",
        linewidth=1.5,
        label=f"Mode = {rot_mode:.2f}°",
    )
    ax1.axvline(
        rot_mean,
        color="#b45309",
        linestyle="-.",
        linewidth=1.5,
        label=f"Mean = {rot_mean:.2f}° (p95 = {rot_p95:.1f}°)",
    )
    ax1.plot(
        rot_angles_deg,
        np.zeros_like(rot_angles_deg),
        "|",
        color="#dc2626",
        markersize=10,
        markeredgewidth=1.2,
        label=f"Sampled offspring (N={num_offspring})",
    )
    ax1.set_title("SO(3): Geodesic Rotation Angle PDF")
    ax1.set_xlabel("Geodesic angle from MLH θ (degrees)")
    ax1.set_ylabel("Probability density (deg⁻¹)")
    ax1.set_xlim(0.0, rot_max_plot)
    ax1.set_ylim(bottom=0.0)
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(alpha=0.25)

    # Panel (1, 2): 3D axis-angle scatter
    ax2 = fig.add_subplot(2, 3, 2, projection="3d")
    sc2 = ax2.scatter(
        rot_vecs_deg[:, 0],
        rot_vecs_deg[:, 1],
        rot_vecs_deg[:, 2],
        c=rot_angles_deg,
        cmap="viridis",
        s=36,
        alpha=0.9,
        depthshade=True,
    )
    ax2.scatter(
        [0.0], [0.0], [0.0], color="#dc2626", marker="*", s=180, label="MLH (0°)"
    )
    _draw_wireframe_sphere(ax2, rot_sigma_inner_deg, color="#dc2626", alpha=0.25)
    _draw_wireframe_sphere(ax2, rot_sigma_outer_deg, color="#3b82f6", alpha=0.14)
    lim_rot = max(rot_sigma_outer_deg * 2.4, float(np.max(np.abs(rot_vecs_deg))) * 1.15)
    ax2.set_xlim(-lim_rot, lim_rot)
    ax2.set_ylim(-lim_rot, lim_rot)
    ax2.set_zlim(-lim_rot, lim_rot)
    ax2.set_box_aspect([1, 1, 1])
    ax2.set_title(f"SO(3): Axis-Angle Cluster (N={num_offspring})")
    ax2.set_xlabel("ω_x (deg)")
    ax2.set_ylabel("ω_y (deg)")
    ax2.set_zlabel("ω_z (deg)")
    fig.colorbar(sc2, ax=ax2, shrink=0.68, pad=0.08, label="Angle θ (deg)")

    # Panel (1, 3): Perturbed surface-normal tangent projection (MC + N offspring)
    ref_normal = np.array([0.0, 0.0, 1.0])
    mc_normals = mc_rot_mats @ ref_normal
    offspring_normals = offspring.poses @ ref_normal
    # Angular deviation in tangent plane (small-angle degrees along x, y)
    mc_nx_deg = np.rad2deg(np.arcsin(np.clip(mc_normals[:, 0], -1.0, 1.0)))
    mc_ny_deg = np.rad2deg(np.arcsin(np.clip(mc_normals[:, 1], -1.0, 1.0)))
    off_nx_deg = np.rad2deg(np.arcsin(np.clip(offspring_normals[:, 0], -1.0, 1.0)))
    off_ny_deg = np.rad2deg(np.arcsin(np.clip(offspring_normals[:, 1], -1.0, 1.0)))

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.scatter(
        mc_nx_deg,
        mc_ny_deg,
        s=6,
        alpha=0.22,
        color="#3b82f6",
        label="MC perturbed normals (2,000)",
    )
    ax3.scatter(
        off_nx_deg,
        off_ny_deg,
        s=34,
        color="#1d4ed8",
        edgecolor="white",
        linewidth=0.5,
        label=f"Offspring (N={num_offspring})",
    )
    ax3.scatter(
        [0.0], [0.0], color="#dc2626", marker="*", s=160, zorder=5, label="MLH normal"
    )
    theta_c = np.linspace(0.0, 2.0 * np.pi, 200)
    for rad, ls, col, lbl in [
        (
            rot_sigma_inner_deg,
            "--",
            "#dc2626",
            f"$\\sigma_{{inner}}$ ({rot_sigma_inner_deg:.1f}°)",
        ),
        (
            rot_sigma_outer_deg,
            "-.",
            "#0f766e",
            f"$\\sigma_{{outer}}$ ({rot_sigma_outer_deg:.1f}°)",
        ),
    ]:
        ax3.plot(
            rad * np.cos(theta_c),
            rad * np.sin(theta_c),
            linestyle=ls,
            color=col,
            linewidth=1.3,
            label=lbl,
        )
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xlim(-lim_rot, lim_rot)
    ax3.set_ylim(-lim_rot, lim_rot)
    ax3.set_title("SO(3): Perturbed Surface Normal Projection")
    ax3.set_xlabel("Normal tilt Δθ_x (deg)")
    ax3.set_ylabel("Normal tilt Δθ_y (deg)")
    ax3.legend(fontsize=8.0, loc="upper right")
    ax3.grid(alpha=0.25)

    # =====================================================================
    # Row 2: 3D Object Location Space (xyz)
    # =====================================================================
    loc_max_plot = max(loc_outer_mm * 3.2, 11.0, float(np.max(loc_dists_mm)) * 1.15)
    r_mm = np.linspace(0.0, loc_max_plot, 600)
    loc_pdf = dog_radial_pdf(
        r_mm,
        sigma_outer=loc_outer_mm,
        sigma_inner=loc_inner_mm,
        dip_weight=dip_weight,
    )
    loc_mode = dog_radial_mode(loc_outer_mm, loc_inner_mm, dip_weight)
    loc_mean = dog_radial_mean(loc_outer_mm, loc_inner_mm, dip_weight)
    loc_p95 = float(np.percentile(mc_loc_dists_mm, 95))

    ax4 = fig.add_subplot(2, 3, 4)
    ax4.hist(
        mc_loc_dists_mm,
        bins=60,
        range=(0.0, loc_max_plot),
        density=True,
        color="#10b981",
        alpha=0.35,
        label=f"Empirical MC (n={num_mc_samples:,})",
    )
    ax4.plot(
        r_mm,
        loc_pdf,
        color="#047857",
        linewidth=2.3,
        label="DoG radial PDF",
    )
    ax4.plot(
        r_mm,
        _half_normal_pdf(r_mm, loc_outer_mm),
        color="#64748b",
        linestyle="--",
        linewidth=1.3,
        label=f"Outer half-normal ($\\sigma$={loc_outer_mm:.1f} mm)",
    )
    ax4.axvline(
        loc_mode,
        color="#0f766e",
        linestyle=":",
        linewidth=1.5,
        label=f"Mode = {loc_mode:.2f} mm",
    )
    ax4.axvline(
        loc_mean,
        color="#b45309",
        linestyle="-.",
        linewidth=1.5,
        label=f"Mean = {loc_mean:.2f} mm (p95 = {loc_p95:.1f} mm)",
    )
    ax4.axvline(
        5.0,
        color="#7c3aed",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        label="Typical cull_radius (5 mm)",
    )
    ax4.axvline(
        10.0,
        color="#991b1b",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        label="Typical max_match_distance (10 mm)",
    )
    ax4.plot(
        loc_dists_mm,
        np.zeros_like(loc_dists_mm),
        "|",
        color="#dc2626",
        markersize=10,
        markeredgewidth=1.2,
        label=f"Sampled offspring (N={num_offspring})",
    )
    ax4.set_title("xyz Location: Euclidean Offset Distance PDF")
    ax4.set_xlabel("Distance from MLH ||Δx|| (mm)")
    ax4.set_ylabel("Probability density (mm⁻¹)")
    ax4.set_xlim(0.0, loc_max_plot)
    ax4.set_ylim(bottom=0.0)
    ax4.legend(fontsize=8.0, loc="upper right")
    ax4.grid(alpha=0.25)

    # Panel (2, 2): 3D xyz scatter
    ax5 = fig.add_subplot(2, 3, 5, projection="3d")
    sc5 = ax5.scatter(
        loc_offsets_mm[:, 0],
        loc_offsets_mm[:, 1],
        loc_offsets_mm[:, 2],
        c=loc_dists_mm,
        cmap="plasma",
        s=36,
        alpha=0.9,
        depthshade=True,
    )
    ax5.scatter(
        [0.0], [0.0], [0.0], color="#dc2626", marker="*", s=180, label="MLH (0 mm)"
    )
    _draw_wireframe_sphere(ax5, loc_inner_mm, color="#dc2626", alpha=0.25)
    _draw_wireframe_sphere(ax5, loc_outer_mm, color="#10b981", alpha=0.14)
    lim_loc = max(loc_outer_mm * 2.4, float(np.max(np.abs(loc_offsets_mm))) * 1.15)
    ax5.set_xlim(-lim_loc, lim_loc)
    ax5.set_ylim(-lim_loc, lim_loc)
    ax5.set_zlim(-lim_loc, lim_loc)
    ax5.set_box_aspect([1, 1, 1])
    ax5.set_title(f"xyz Location: 3D Offset Cluster (N={num_offspring})")
    ax5.set_xlabel("Δx (mm)")
    ax5.set_ylabel("Δy (mm)")
    ax5.set_zlabel("Δz (mm)")
    fig.colorbar(sc5, ax=ax5, shrink=0.68, pad=0.08, label="Distance ||Δx|| (mm)")

    # Panel (2, 3): Joint (SO(3) angle vs xyz distance) density + N offspring
    ax6 = fig.add_subplot(2, 3, 6)
    rot_grid = np.linspace(0.0, rot_max_plot, 180)
    loc_grid = np.linspace(0.0, loc_max_plot, 180)
    rr, dd = np.meshgrid(rot_grid, loc_grid)
    joint_pdf = dog_radial_pdf(
        rr,
        sigma_outer=rot_sigma_outer_deg,
        sigma_inner=rot_sigma_inner_deg,
        dip_weight=dip_weight,
        max_radius=180.0,
    ) * dog_radial_pdf(
        dd,
        sigma_outer=loc_outer_mm,
        sigma_inner=loc_inner_mm,
        dip_weight=dip_weight,
    )
    ax6.contourf(rr, dd, joint_pdf, levels=16, cmap="YlGnBu", alpha=0.75)
    ax6.scatter(
        rot_angles_deg,
        loc_dists_mm,
        s=36,
        color="#111827",
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
        label=f"Offspring (N={num_offspring})",
    )
    ax6.scatter(
        [0.0],
        [0.0],
        color="#dc2626",
        marker="*",
        s=190,
        zorder=5,
        label="MLH (0°, 0 mm)",
    )
    ax6.axhline(
        5.0,
        color="#7c3aed",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        label="cull_radius (5 mm)",
    )
    ax6.axhline(
        10.0,
        color="#991b1b",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        label="max_match_distance (10 mm)",
    )
    ax6.set_xlim(0.0, rot_max_plot)
    ax6.set_ylim(0.0, loc_max_plot)
    ax6.set_title("Joint SO(3) x xyz Perturbation Density")
    ax6.set_xlabel("Geodesic rotation angle θ (degrees)")
    ax6.set_ylabel("Location offset ||Δx|| (mm)")
    ax6.legend(fontsize=8.0, loc="upper right")
    ax6.grid(alpha=0.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "offspring_sampling_distribution.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot parameterized Difference-of-Gaussians offspring distributions."
        )
    )
    parser.add_argument("--num-offspring", type=int, default=50)
    parser.add_argument("--num-mc-samples", type=int, default=25_000)
    parser.add_argument("--rot-sigma-outer", type=float, default=5.0)
    parser.add_argument("--rot-sigma-inner", type=float, default=1.0)
    parser.add_argument("--loc-sigma-outer", type=float, default=0.0025)
    parser.add_argument("--loc-sigma-inner", type=float, default=0.0005)
    parser.add_argument("--dip-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tools/absent_attended_percept_demo/output"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    saved = plot_offspring_distribution(
        num_offspring=args.num_offspring,
        num_mc_samples=args.num_mc_samples,
        rot_sigma_outer_deg=args.rot_sigma_outer,
        rot_sigma_inner_deg=args.rot_sigma_inner,
        loc_sigma_outer=args.loc_sigma_outer,
        loc_sigma_inner=args.loc_sigma_inner,
        dip_weight=args.dip_weight,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Saved offspring distribution plot to {saved}")
