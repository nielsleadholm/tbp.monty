# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Generate the ``subgraph_objects`` 3D mesh dataset for Monty.

Creates four MuJoCo-ready 3D Wavefront OBJ objects (``textured.obj``,
``textured.mtl``, ``texture_map.png``, ``metadata.json``) forming two strict
subgraph pairs under ``$MONTY_DATA/subgraph_objects`` (default
``~/tbp/data/subgraph_objects``):

1. ``vertical_bar`` vs. ``letter_i`` (~3.1 cm tall):
   - ``vertical_bar``: smooth elongated 3D pill (capsule).
   - ``letter_i``: exact same pill stem + detached smooth 3D sphere dot above it.
2. ``cup`` vs. ``mug`` (10.0 cm tall):
   - ``cup``: smooth cylindrical body with filleted top/bottom rims, no handle.
   - ``mug``: exact same body + smooth C-shaped 3D torus-arc handle on ``+X``.

Both pairs use high-contrast, non-uniform greyscale marble textures that break
rotational and vertical symmetry while remaining strictly identical across the
shared geometry of each subgraph pair.

Usage:
    python tools/absent_attended_percept_demo/generate_subgraph_objects.py
    python tools/absent_attended_percept_demo/generate_subgraph_objects.py \
        --output-dir ~/tbp/data/subgraph_objects \
        --preview-path tools/absent_attended_percept_demo/output/subgraph_objects_preview.png
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.environments.environment import SemanticID
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig, SensorID
from tbp.monty.geometry import Rotation
from tbp.monty.simulators.mujoco.agents import SurfaceAgent
from tbp.monty.simulators.mujoco.simulator import MuJoCoSimulator

# ---------------------------------------------------------------------------
# Geometric parameters (SI meters)
# ---------------------------------------------------------------------------

# Pair 1: vertical_bar & letter_i (~4.8 cm tall full 'i', 3.3 cm stem)
STEM_RADIUS = 0.0038  # 7.6 mm diameter (unchanged width)
STEM_Y_BOT_CENTER = -0.0198  # bottom hemisphere center -> min y = -0.0236
STEM_Y_TOP_CENTER = 0.0058  # top hemisphere center    -> max y = +0.0096
# Total stem length = 3.32 cm (2x original 1.66 cm)
DOT_RADIUS = 0.0038  # 7.6 mm diameter
DOT_Y_CENTER = 0.0202  # spans y in [+0.0164, +0.0240]
# Surface-to-surface gap = 6.8 mm (> 5 mm voxel);
# stem top to dot center = 10.6 mm (> 10 mm max_match_distance).

# Pair 2: cup & mug (10.0 cm tall)
BODY_RADIUS = 0.040  # 8.0 cm diameter
BODY_HEIGHT = 0.100  # 10.0 cm tall, y in [-0.050, +0.050]
BODY_FILLET_R = 0.004  # 4 mm smooth rim fillet
HANDLE_ATTACH_X = BODY_RADIUS - 0.004
HANDLE_MAJOR_R = 0.032
HANDLE_TUBE_R = 0.0060  # ~30% thinner than original 0.0085 m (12 mm vs 17 mm)

# UV strip partitioning: shared body/stem in [0, U_MAIN_MAX],
# extra component (handle/dot) in [U_EXTRA_MIN, U_EXTRA_MAX].
U_MAIN_MAX = 0.78
U_EXTRA_MIN = 0.83
U_EXTRA_MAX = 0.99

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]
Tri = tuple[int, int, int]


# ---------------------------------------------------------------------------
# Procedural greyscale marble texture synthesis
# ---------------------------------------------------------------------------


def _periodic_fbm(
    rng: np.random.Generator,
    height: int,
    width: int,
    octaves: list[tuple[float, float, float]],
) -> np.ndarray:
    """Generate a smooth 2D field periodic in x (azimuth) via FFT band-passing.

    Args:
        rng: NumPy random generator.
        height: Output rows (v / elevation).
        width: Output columns (u / azimuth, periodic).
        octaves: List of ``(k_center, k_sigma, weight)`` spatial frequency bands.

    Returns:
        Zero-mean, unit-std float64 array of shape ``(height, width)``.
    """
    white = rng.standard_normal((height, width))
    spec = np.fft.rfft2(white)
    ky = np.fft.fftfreq(height)[:, None] * height
    kx = np.fft.rfftfreq(width)[None, :] * width
    k = np.sqrt(kx**2 + ky**2)

    power = np.zeros_like(k)
    for k_c, k_s, w in octaves:
        power += w * np.exp(-0.5 * ((k - k_c) / k_s) ** 2)
    power[0, 0] = 0.0

    field = np.fft.irfft2(spec * power, s=(height, width))
    return (field - field.mean()) / (field.std() + 1e-8)


def _generate_marble_texture(
    path: Path,
    *,
    seed: int,
    size: int = 512,
    spots: list[tuple[float, float, float, float, float]],
) -> None:
    """Create a non-uniform, high-contrast greyscale marble texture PNG.

    Combines domain-warped diagonal marble veins with multi-scale cloudy
    turbulence and asymmetric regional luminance hot/cold spots so every
    azimuth and height has a unique greyscale signature while remaining
    strictly greyscale (R == G == B).
    """
    rng = np.random.default_rng(seed)
    n_u = round(size * U_MAIN_MAX)

    # Periodic coordinates for main body/stem strip u in [0, U_MAIN_MAX)
    u_lin = np.linspace(0.0, 1.0, n_u, endpoint=False)[None, :]
    v_lin = np.linspace(1.0, 0.0, size)[:, None]  # v=1 at top of image, v=0 at bottom
    theta = 2.0 * np.pi * u_lin

    # Multi-scale turbulence (periodic in azimuth u)
    turb_coarse = _periodic_fbm(
        rng, size, n_u, [(2.5, 1.2, 1.0), (5.0, 2.0, 0.65)]
    )
    turb_fine = _periodic_fbm(
        rng, size, n_u, [(9.0, 3.5, 0.8), (18.0, 6.0, 0.45)]
    )
    turb = 0.72 * turb_coarse + 0.28 * turb_fine

    # Two families of domain-warped marble veins (periodic in theta via cos/sin)
    phase_a = (
        2.0 * np.sin(theta + 0.6)
        + 1.5 * np.cos(2.0 * theta - 0.4)
        + 7.5 * v_lin
        + 2.4 * turb
    )
    phase_b = (
        1.8 * np.cos(theta - 1.1)
        - 1.2 * np.sin(3.0 * theta + 0.8)
        + 5.0 * v_lin
        - 1.9 * turb_coarse
        + 0.9 * turb_fine
    )
    veins_a = np.abs(np.sin(phase_a)) ** 0.55
    veins_b = np.abs(np.sin(phase_b)) ** 0.70
    marble = 0.52 * veins_a + 0.28 * veins_b + 0.20 * (0.5 + 0.22 * turb_coarse)

    # Smooth asymmetric regional luminance modulation to strongly break symmetry
    regional = np.zeros((size, n_u), dtype=np.float64)
    for th0, v0, s_th, s_v, amp in spots:
        dth = np.arctan2(np.sin(theta - th0), np.cos(theta - th0))
        dv = v_lin - v0
        regional += amp * np.exp(-0.5 * ((dth / s_th) ** 2 + (dv / s_v) ** 2))

    combined = marble + 0.42 * regional
    c_min, c_max = float(combined.min()), float(combined.max())
    norm = (combined - c_min) / max(c_max - c_min, 1e-6)

    lum = np.full((size, size), 140, dtype=np.uint8)
    lum[:, :n_u] = np.clip(22.0 + 220.0 * norm, 18.0, 245.0).astype(np.uint8)

    # Periodic seam padding just past u = U_MAIN_MAX to prevent bilinear bleed
    pad = min(8, round(size * U_EXTRA_MIN) - n_u)
    if pad > 0:
        lum[:, n_u : n_u + pad] = lum[:, :pad]

    # Secondary marble strip for the extra component (handle or dot)
    u_ex_start = round(size * U_EXTRA_MIN)
    n_ex = size - u_ex_start
    turb_ex = _periodic_fbm(
        rng, size, n_ex, [(3.0, 1.5, 1.0), (8.0, 3.0, 0.55)]
    )
    u_ex = np.linspace(0.0, 1.0, n_ex, endpoint=False)[None, :]
    th_ex = 2.0 * np.pi * u_ex
    vein_ex = np.abs(np.sin(2.0 * np.sin(th_ex) + 8.0 * v_lin + 2.2 * turb_ex)) ** 0.6
    reg_ex = (
        0.35 * np.cos(th_ex - 0.9) * np.exp(-0.5 * ((v_lin - 0.65) / 0.25) ** 2)
        - 0.35 * np.sin(th_ex + 0.4) * np.exp(-0.5 * ((v_lin - 0.30) / 0.25) ** 2)
    )
    comb_ex = vein_ex + reg_ex
    ex_span = max(float(comb_ex.max() - comb_ex.min()), 1e-6)
    ex_norm = (comb_ex - comb_ex.min()) / ex_span
    lum[:, u_ex_start:] = np.clip(28.0 + 210.0 * ex_norm, 22.0, 242.0).astype(np.uint8)

    rgb = np.stack([lum, lum, lum], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(path)


# ---------------------------------------------------------------------------
# Smooth 3D mesh builders (with outward analytical vertex normals)
# ---------------------------------------------------------------------------


def _build_revolution_mesh(
    profile_r: np.ndarray,
    profile_y: np.ndarray,
    profile_nr: np.ndarray,
    profile_ny: np.ndarray,
    profile_v: np.ndarray,
    *,
    n_theta: int = 64,
    u_min: float = 0.0,
    u_max: float = U_MAIN_MAX,
    base_idx: int = 1,
) -> tuple[list[Vec3], list[Vec3], list[Vec2], list[Tri]]:
    """Build a closed smooth surface of revolution around the Y axis.

    The profile runs from bottom pole (r=0) to top pole (r=0) monotonically in
    arc length so outward normals follow ``(nr * cos(t), ny, nr * sin(t))``.

    Returns:
        ``(verts, normals, uvs, faces)`` using 1-based OBJ indices starting at
        ``base_idx``.
    """
    verts: list[Vec3] = []
    normals: list[Vec3] = []
    uvs: list[Vec2] = []
    faces: list[Tri] = []

    n_rings = len(profile_r)
    stride = n_theta + 1
    for ir in range(n_rings):
        r = float(profile_r[ir])
        y = float(profile_y[ir])
        nr = float(profile_nr[ir])
        ny = float(profile_ny[ir])
        v_coord = float(profile_v[ir])
        for it in range(n_theta + 1):
            frac = it / n_theta
            theta = 2.0 * np.pi * frac
            ct, st = float(np.cos(theta)), float(np.sin(theta))
            verts.append((r * ct, y, r * st))
            n_vec = np.array([nr * ct, ny, nr * st], dtype=np.float64)
            n_len = float(np.linalg.norm(n_vec))
            if n_len > 1e-12:
                n_vec /= n_len
            normals.append((float(n_vec[0]), float(n_vec[1]), float(n_vec[2])))
            uvs.append((u_min + frac * (u_max - u_min), v_coord))

    for ir in range(n_rings - 1):
        r0 = float(profile_r[ir])
        r1 = float(profile_r[ir + 1])
        for it in range(n_theta):
            v00 = base_idx + ir * stride + it
            v01 = base_idx + ir * stride + (it + 1)
            v10 = base_idx + (ir + 1) * stride + it
            v11 = base_idx + (ir + 1) * stride + (it + 1)
            # Outward winding for (x = r cos t, z = r sin t) with y increasing
            if r1 > 1e-9:
                faces.append((v00, v10, v11))
            if r0 > 1e-9:
                faces.append((v00, v11, v01))

    return verts, normals, uvs, faces


def _build_capsule_mesh(
    radius: float,
    y_bot_center: float,
    y_top_center: float,
    *,
    n_theta: int = 48,
    n_hemi: int = 12,
    n_cyl: int = 28,
    u_min: float = 0.0,
    u_max: float = U_MAIN_MAX,
    base_idx: int = 1,
) -> tuple[list[Vec3], list[Vec3], list[Vec2], list[Tri]]:
    """Build a smooth vertical capsule (pill) along Y.

    Returns:
        Tuple ``(verts, normals, uvs, faces)`` using 1-based OBJ indices.
    """
    # Bottom hemisphere: alpha from -pi/2 (bottom pole) to 0 (bottom equator)
    a_bot = np.linspace(-0.5 * np.pi, 0.0, n_hemi, endpoint=False)
    r_bot = radius * np.cos(a_bot)
    y_bot = y_bot_center + radius * np.sin(a_bot)
    nr_bot = np.cos(a_bot)
    ny_bot = np.sin(a_bot)

    # Straight cylinder section
    y_cyl = np.linspace(y_bot_center, y_top_center, n_cyl, endpoint=True)
    r_cyl = np.full_like(y_cyl, radius)
    nr_cyl = np.ones_like(y_cyl)
    ny_cyl = np.zeros_like(y_cyl)

    # Top hemisphere: alpha from 0 (exclusive) to +pi/2 (top pole)
    a_top = np.linspace(0.0, 0.5 * np.pi, n_hemi + 1)[1:]
    r_top = radius * np.cos(a_top)
    y_top = y_top_center + radius * np.sin(a_top)
    nr_top = np.cos(a_top)
    ny_top = np.sin(a_top)

    r_all = np.concatenate([r_bot, r_cyl, r_top])
    y_all = np.concatenate([y_bot, y_cyl, y_top])
    nr_all = np.concatenate([nr_bot, nr_cyl, nr_top])
    ny_all = np.concatenate([ny_bot, ny_cyl, ny_top])

    # Normalize v coordinate smoothly from 0 (bottom) to 1 (top)
    v_all = (y_all - y_all[0]) / max(float(y_all[-1] - y_all[0]), 1e-9)
    return _build_revolution_mesh(
        r_all,
        y_all,
        nr_all,
        ny_all,
        v_all,
        n_theta=n_theta,
        u_min=u_min,
        u_max=u_max,
        base_idx=base_idx,
    )


def _build_sphere_mesh(
    radius: float,
    y_center: float,
    *,
    n_theta: int = 48,
    n_phi: int = 24,
    u_min: float = U_EXTRA_MIN,
    u_max: float = U_EXTRA_MAX,
    base_idx: int = 1,
) -> tuple[list[Vec3], list[Vec3], list[Vec2], list[Tri]]:
    """Build a smooth UV sphere centered at ``(0, y_center, 0)``.

    Returns:
        Tuple ``(verts, normals, uvs, faces)`` using 1-based OBJ indices.
    """
    alphas = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_phi + 1)
    r_all = radius * np.cos(alphas)
    y_all = y_center + radius * np.sin(alphas)
    nr_all = np.cos(alphas)
    ny_all = np.sin(alphas)
    v_all = np.linspace(0.0, 1.0, n_phi + 1)
    return _build_revolution_mesh(
        r_all,
        y_all,
        nr_all,
        ny_all,
        v_all,
        n_theta=n_theta,
        u_min=u_min,
        u_max=u_max,
        base_idx=base_idx,
    )


def _build_filleted_cylinder_mesh(
    radius: float,
    height: float,
    fillet_r: float,
    *,
    n_theta: int = 64,
    n_cap: int = 6,
    n_fillet: int = 6,
    n_side: int = 24,
    u_min: float = 0.0,
    u_max: float = U_MAIN_MAX,
    base_idx: int = 1,
) -> tuple[list[Vec3], list[Vec3], list[Vec2], list[Tri]]:
    """Build a closed Y-axis cylinder with smooth filleted top and bottom rims.

    Returns:
        Tuple ``(verts, normals, uvs, faces)`` using 1-based OBJ indices.
    """
    half_h = height / 2.0
    r_inner = radius - fillet_r
    y_inner = half_h - fillet_r

    # Bottom flat cap: r from 0 to r_inner at y = -half_h
    r_bcap = np.linspace(0.0, r_inner, n_cap, endpoint=False)
    y_bcap = np.full_like(r_bcap, -half_h)
    nr_bcap = np.zeros_like(r_bcap)
    ny_bcap = np.full_like(r_bcap, -1.0)

    # Bottom fillet: alpha from -pi/2 to 0
    a_bfil = np.linspace(-0.5 * np.pi, 0.0, n_fillet, endpoint=False)
    r_bfil = r_inner + fillet_r * np.cos(a_bfil)
    y_bfil = -y_inner + fillet_r * np.sin(a_bfil)
    nr_bfil = np.cos(a_bfil)
    ny_bfil = np.sin(a_bfil)

    # Cylindrical side wall: y from -y_inner to +y_inner
    y_side = np.linspace(-y_inner, y_inner, n_side, endpoint=True)
    r_side = np.full_like(y_side, radius)
    nr_side = np.ones_like(y_side)
    ny_side = np.zeros_like(y_side)

    # Top fillet: alpha from 0 (exclusive) to +pi/2 (inclusive)
    a_tfil = np.linspace(0.0, 0.5 * np.pi, n_fillet + 1)[1:]
    r_tfil = r_inner + fillet_r * np.cos(a_tfil)
    y_tfil = y_inner + fillet_r * np.sin(a_tfil)
    nr_tfil = np.cos(a_tfil)
    ny_tfil = np.sin(a_tfil)

    # Top flat cap: r from r_inner (exclusive) down to 0 at y = +half_h
    r_tcap = np.linspace(r_inner, 0.0, n_cap + 1)[1:]
    y_tcap = np.full_like(r_tcap, half_h)
    nr_tcap = np.zeros_like(r_tcap)
    ny_tcap = np.ones_like(r_tcap)

    r_all = np.concatenate([r_bcap, r_bfil, r_side, r_tfil, r_tcap])
    y_all = np.concatenate([y_bcap, y_bfil, y_side, y_tfil, y_tcap])
    nr_all = np.concatenate([nr_bcap, nr_bfil, nr_side, nr_tfil, nr_tcap])
    ny_all = np.concatenate([ny_bcap, ny_bfil, ny_side, ny_tfil, ny_tcap])

    # Map v smoothly along profile arc length (caps compress near v=0 and v=1)
    dr = np.diff(r_all, prepend=r_all[0])
    dy = np.diff(y_all, prepend=y_all[0])
    arc = np.cumsum(np.sqrt(dr**2 + dy**2))
    v_all = arc / max(float(arc[-1]), 1e-9)

    return _build_revolution_mesh(
        r_all,
        y_all,
        nr_all,
        ny_all,
        v_all,
        n_theta=n_theta,
        u_min=u_min,
        u_max=u_max,
        base_idx=base_idx,
    )


def _build_handle_mesh(
    attach_x: float,
    major_r: float,
    tube_r: float,
    *,
    n_arc: int = 32,
    n_tube: int = 20,
    u_min: float = U_EXTRA_MIN,
    u_max: float = U_EXTRA_MAX,
    base_idx: int = 1,
) -> tuple[list[Vec3], list[Vec3], list[Vec2], list[Tri]]:
    """Build a smooth C-shaped circular-tube handle protruding along +X.

    Returns:
        Tuple ``(verts, normals, uvs, faces)`` using 1-based OBJ indices.
    """
    verts: list[Vec3] = []
    normals: list[Vec3] = []
    uvs: list[Vec2] = []
    faces: list[Tri] = []

    phis = np.linspace(-0.55 * np.pi, 0.55 * np.pi, n_arc + 1)
    psis = np.linspace(0.0, 2.0 * np.pi, n_tube + 1)

    for ip, phi in enumerate(phis):
        cx = attach_x + major_r * float(np.cos(phi))
        cy = major_r * float(np.sin(phi))
        rx, ry = float(np.cos(phi)), float(np.sin(phi))
        v_coord = ip / n_arc
        for it, psi in enumerate(psis):
            cp, sp = float(np.cos(psi)), float(np.sin(psi))
            nx = cp * rx
            ny = cp * ry
            nz = sp
            verts.append((cx + tube_r * nx, cy + tube_r * ny, tube_r * nz))
            normals.append((nx, ny, nz))
            u_coord = u_min + (it / n_tube) * (u_max - u_min)
            uvs.append((u_coord, v_coord))

    stride = n_tube + 1
    for ip in range(n_arc):
        for it in range(n_tube):
            v00 = base_idx + ip * stride + it
            v01 = base_idx + ip * stride + (it + 1)
            v10 = base_idx + (ip + 1) * stride + it
            v11 = base_idx + (ip + 1) * stride + (it + 1)
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))

    return verts, normals, uvs, faces


def _write_obj_and_assets(
    obj_dir: Path,
    verts: list[Vec3],
    normals: list[Vec3],
    uvs: list[Vec2],
    faces: list[Tri],
) -> None:
    """Write ``textured.obj``, ``textured.mtl``, and ``metadata.json``."""
    obj_dir.mkdir(parents=True, exist_ok=True)

    obj_lines = [
        "# Procedurally generated 3D mesh for Monty subgraph_objects dataset",
        "mtllib textured.mtl",
        "usemtl Material",
    ]
    for x, y, z in verts:
        obj_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for u, v in uvs:
        obj_lines.append(f"vt {u:.6f} {v:.6f}")
    for nx, ny, nz in normals:
        obj_lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
    for a, b, c in faces:
        obj_lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
    (obj_dir / "textured.obj").write_text("\n".join(obj_lines) + "\n")

    mtl_text = (
        "newmtl Material\n"
        "Ka 0.400000 0.400000 0.400000\n"
        "Kd 0.800000 0.800000 0.800000\n"
        "Ks 0.100000 0.100000 0.100000\n"
        "Ns 10.000000\n"
        "map_Kd texture_map.png\n"
    )
    (obj_dir / "textured.mtl").write_text(mtl_text)

    metadata = {"refpos": [0.0, 0.0, 0.0], "refquat": [1.0, 0.0, 0.0, 0.0]}
    (obj_dir / "metadata.json").write_text(json.dumps(metadata) + "\n")


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------


def generate_subgraph_objects(output_dir: Path) -> Path:
    """Generate all four objects in ``output_dir``.

    Returns:
        Path to ``output_dir``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Pair 1: vertical_bar & letter_i (~3.1 cm tall) ---
    i_spots = [
        (0.50, 0.72, 0.55, 0.20, +2.0),
        (1.65, 0.30, 0.50, 0.18, -2.1),
        (2.80, 0.65, 0.55, 0.22, +1.7),
        (4.10, 0.28, 0.50, 0.20, -1.8),
        (5.30, 0.52, 0.48, 0.18, +1.5),
        (2.15, 0.82, 0.55, 0.16, -1.5),
    ]
    stem_v, stem_n, stem_uv, stem_f = _build_capsule_mesh(
        radius=STEM_RADIUS,
        y_bot_center=STEM_Y_BOT_CENTER,
        y_top_center=STEM_Y_TOP_CENTER,
    )
    dot_v, dot_n, dot_uv, dot_f = _build_sphere_mesh(
        radius=DOT_RADIUS,
        y_center=DOT_Y_CENTER,
        base_idx=len(stem_v) + 1,
    )
    i_dir = output_dir / "a_letter_i"
    _write_obj_and_assets(
        i_dir,
        stem_v + dot_v,
        stem_n + dot_n,
        stem_uv + dot_uv,
        stem_f + dot_f,
    )
    _generate_marble_texture(i_dir / "texture_map.png", seed=101, spots=i_spots)

    bar_dir = output_dir / "b_vertical_bar"
    _write_obj_and_assets(bar_dir, stem_v, stem_n, stem_uv, stem_f)
    _generate_marble_texture(bar_dir / "texture_map.png", seed=101, spots=i_spots)

    # --- Pair 2: c_mug & d_cup (10.0 cm tall) ---
    mug_spots = [
        (1.35, 0.58, 0.45, 0.17, +2.2),
        (1.90, 0.36, 0.45, 0.17, -2.2),
        (3.15, 0.64, 0.55, 0.20, +1.6),
        (4.55, 0.40, 0.55, 0.22, -1.7),
        (5.70, 0.66, 0.50, 0.18, +1.4),
        (0.45, 0.28, 0.48, 0.18, -1.5),
    ]
    body_v, body_n, body_uv, body_f = _build_filleted_cylinder_mesh(
        radius=BODY_RADIUS,
        height=BODY_HEIGHT,
        fillet_r=BODY_FILLET_R,
    )
    hdl_v, hdl_n, hdl_uv, hdl_f = _build_handle_mesh(
        attach_x=HANDLE_ATTACH_X,
        major_r=HANDLE_MAJOR_R,
        tube_r=HANDLE_TUBE_R,
        base_idx=len(body_v) + 1,
    )
    mug_dir = output_dir / "c_mug"
    _write_obj_and_assets(
        mug_dir,
        body_v + hdl_v,
        body_n + hdl_n,
        body_uv + hdl_uv,
        body_f + hdl_f,
    )
    _generate_marble_texture(mug_dir / "texture_map.png", seed=42, spots=mug_spots)

    cup_dir = output_dir / "d_cup"
    _write_obj_and_assets(cup_dir, body_v, body_n, body_uv, body_f)
    _generate_marble_texture(cup_dir / "texture_map.png", seed=42, spots=mug_spots)

    return output_dir


def render_preview(dataset_dir: Path, preview_path: Path) -> None:
    """Render all four objects in MuJoCo from two angles for visual verification."""
    specs = [
        ("a_letter_i", (0.0, 1.5, 0.095), 1.5, "a_letter_i (~4.8 cm full 'i')"),
        ("b_vertical_bar", (0.0, 1.5, 0.095), 1.5, "b_vertical_bar (~3.3 cm stem)"),
        ("c_mug", (0.015, 1.515, 0.22), 1.3, "c_mug (10.0 cm + thin handle)"),
        ("d_cup", (0.015, 1.515, 0.22), 1.3, "d_cup (10.0 cm body)"),
    ]
    yaws = [-25.0, 135.0]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), dpi=140)
    for col, (obj_name, cam_pos, zoom, title) in enumerate(specs):
        for row, yaw in enumerate(yaws):
            agent = partial(
                SurfaceAgent,
                agent_id=AgentID("agent_id_0"),
                sensor_configs={
                    SensorID("view_finder"): SensorConfig(
                        position=(0.0, 0.0, 0.0),
                        resolution=Resolution2D(width=256, height=256),
                        zoom=zoom,
                    )
                },
                position=cam_pos,
            )
            sim = MuJoCoSimulator(
                agents=[agent], data_path=dataset_dir, raise_actuate_missing=False
            )
            try:
                q_wxyz = tuple(
                    float(c)
                    for c in Rotation.from_euler("y", yaw, degrees=True).as_quat()
                )
                sim.add_object(
                    name=obj_name,
                    position=(0.0, 1.5, 0.0),
                    rotation=q_wxyz,
                    semantic_id=SemanticID(1),
                )
                rgb = sim.observations[AgentID("agent_id_0")][
                    SensorID("view_finder")
                ]["rgba"][:, :, :3].copy()
            finally:
                sim.close()
            ax = axes[row, col]
            ax.imshow(rgb)
            ax.axis("off")
            if row == 0:
                ax.set_title(
                    f"{title}\n(yaw = {yaw:+.0f}°)", fontsize=9.5, fontweight="bold"
                )
            else:
                ax.set_title(f"Back view (yaw = {yaw:+.0f}°)", fontsize=9)

    fig.suptitle(
        "MuJoCo Preview: subgraph_objects Dataset (Greyscale Marble Textures)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    default_data = Path(os.environ.get("MONTY_DATA", "~/tbp/data")).expanduser()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_data / "subgraph_objects",
        help="Target dataset directory (default: $MONTY_DATA/subgraph_objects).",
    )
    parser.add_argument(
        "--preview-path",
        type=Path,
        default=Path("tools/absent_attended_percept_demo/output/subgraph_objects_preview.png"),
        help="Optional path to save a MuJoCo rendered preview grid.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip rendering the MuJoCo preview PNG.",
    )
    args = parser.parse_args()

    out_dir = generate_subgraph_objects(args.output_dir.expanduser())
    print(f"Generated subgraph_objects dataset at: {out_dir}")
    for name in ("a_letter_i", "b_vertical_bar", "c_mug", "d_cup"):
        lines = (out_dir / name / "textured.obj").read_text().splitlines()
        n_v = sum(1 for line in lines if line.startswith("v "))
        n_f = sum(1 for line in lines if line.startswith("f "))
        print(f"  {name:14s}: {n_v:5d} verts, {n_f:5d} faces")

    if not args.no_preview:
        render_preview(out_dir, args.preview_path)
        print(f"Saved MuJoCo preview to: {args.preview_path}")


if __name__ == "__main__":
    main()
