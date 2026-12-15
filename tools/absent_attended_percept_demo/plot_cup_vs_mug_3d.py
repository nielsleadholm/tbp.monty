# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""3D MuJoCo 'cup' vs 'mug' visualization for top-down null observations.

Procedurally generates two 3D Wavefront OBJ objects with identical cylindrical
bodies and textures:
  - ``cup``: body only (no handle)
  - ``mug``: identical body + a 3D curved handle attached to the +X side

Trains an ``EvidenceGraphLM`` (with ``BurstSamplingHypothesesUpdater`` and
``EvidenceGoalGenerator``) in MuJoCo using a surface agent, then evaluates on
``cup`` under two conditions from the identical initial pose and seed:
  1. Baseline (``NoopAttentionSystem``)
  2. Null observations (``DefaultAttentionSystem`` + ``TopDownAbsentAttendedPerceptPolicy``)

Saves a multi-panel visualization showing the rendered 3D MuJoCo objects, the
empty-space jump view at the expected handle location, 3D hypothesis pruning on
the null step, and evidence / hypothesis-count trajectories comparing baseline
vs. null observations.

Usage:
    python tools/absent_attended_percept_demo/plot_cup_vs_mug_3d.py \
        --output-dir tools/absent_attended_percept_demo/output
"""

from __future__ import annotations

import argparse
import copy
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from tbp.monty.attention.attention_system import (
    AttentionSystem,
    DefaultAttentionSystem,
    NoopAttentionSystem,
)
from tbp.monty.attention.absent_attended_percept import (
    TopDownAbsentAttendedPerceptPolicy,
)
from tbp.monty.attention.telemetry import DefaultAttentionSystemTelemetry
from tbp.monty.context import RuntimeContext
from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.experiment.sensor_module import ExperimentSensorModule
from tbp.monty.frameworks.actions.action_samplers import ConstantSampler
from tbp.monty.frameworks.actions.actions import (
    MoveForward,
    MoveTangentially,
    OrientHorizontal,
    OrientVertical,
    SetAgentPose,
    SetSensorRotation,
)
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.environment_utils.transforms import (
    DepthTo3DLocations,
)
from tbp.monty.frameworks.environments.environment import SemanticID
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models.evidence_matching.burst_sampling import (
    BurstSamplingHypothesesUpdater,
)
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.frameworks.models.evidence_matching.model import (
    MontyForEvidenceGraphMatching,
)
from tbp.monty.frameworks.models.goal_generation import EvidenceGoalGenerator
from tbp.monty.frameworks.models.motor_policies import (
    SurfacePolicyCurvatureInformed,
)
from tbp.monty.frameworks.models.motor_policy_selectors import SinglePolicySelector
from tbp.monty.frameworks.models.motor_system import MotorSystem
from tbp.monty.frameworks.models.sensor_modules import CameraSM
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig, SensorID
from tbp.monty.geometry import Rotation
from tbp.monty.simulators.mujoco.agents import SurfaceAgent
from tbp.monty.simulators.mujoco.simulator import MuJoCoSimulator

# Official TBP Scientific Notation Colors
TBP_BLUE = "#00a0df"
TBP_PINK = "#f737bd"
TBP_PURPLE = "#5d11bf"
TBP_GREEN = "#008e42"
TBP_GOLD = "#ffbe31"
TBP_GREY = "#7f8c8d"

OBJECT_POS = (0.0, 1.5, 0.0)
BODY_RADIUS = 0.042
BODY_HEIGHT = 0.10
HANDLE_CENTER_X = BODY_RADIUS
HANDLE_MAJOR_R = 0.032
HANDLE_TUBE_R = 0.0085


# ---------------------------------------------------------------------------
# 1. Procedural 3D OBJ + Texture generation for identical-body cup & mug
# ---------------------------------------------------------------------------


def _build_cylinder_mesh(
    radius: float,
    height: float,
    n_theta: int = 48,
    n_y: int = 20,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, float]],
    list[tuple[int, int, int]],
]:
    """Build a closed Y-axis cylinder with outward-facing triangles and UVs.

    Returns:
        Tuple of ``(vertices, uvs, faces)`` using 1-based OBJ indices.
    """
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []

    y_vals = np.linspace(-height / 2.0, height / 2.0, n_y)
    # Side wall vertices (duplicate seam at theta = 2*pi for clean UVs)
    for iy, y in enumerate(y_vals):
        v_coord = iy / (n_y - 1)
        for it in range(n_theta + 1):
            u_coord = it / n_theta
            theta = 2.0 * np.pi * u_coord
            x = radius * np.cos(theta)
            z = radius * np.sin(theta)
            verts.append((float(x), float(y), float(z)))
            # Keep body UVs in u in [0, 0.85] so [0.85, 1.0] can color the handle
            uvs.append((float(u_coord * 0.8), float(v_coord)))

    stride = n_theta + 1
    for iy in range(n_y - 1):
        for it in range(n_theta):
            v00 = iy * stride + it + 1
            v01 = iy * stride + (it + 1) + 1
            v10 = (iy + 1) * stride + it + 1
            v11 = (iy + 1) * stride + (it + 1) + 1
            # Outward winding for (x=R cos t, z=R sin t)
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))

    # Top cap (y = +height/2, normal +Y)
    top_center_idx = len(verts) + 1
    verts.append((0.0, float(height / 2.0), 0.0))
    uvs.append((0.4, 0.98))
    top_ring_start = (n_y - 1) * stride + 1
    for it in range(n_theta):
        v0 = top_ring_start + it
        v1 = top_ring_start + it + 1
        faces.append((top_center_idx, v1, v0))

    # Bottom cap (y = -height/2, normal -Y)
    bot_center_idx = len(verts) + 1
    verts.append((0.0, float(-height / 2.0), 0.0))
    uvs.append((0.4, 0.02))
    bot_ring_start = 1
    for it in range(n_theta):
        v0 = bot_ring_start + it
        v1 = bot_ring_start + it + 1
        faces.append((bot_center_idx, v0, v1))

    return verts, uvs, faces


def _append_handle_mesh(
    verts: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    faces: list[tuple[int, int, int]],
    attach_x: float,
    major_r: float,
    tube_r: float,
    n_arc: int = 24,
    n_tube: int = 16,
) -> None:
    """Append a 3D C-shaped torus-arc handle protruding along +X."""
    base_idx = len(verts) + 1
    # Arc angle phi from -pi/2 (bottom attachment) through 0 (+X apex) to +pi/2 (top)
    phis = np.linspace(-0.55 * np.pi, 0.55 * np.pi, n_arc + 1)
    psis = np.linspace(0.0, 2.0 * np.pi, n_tube + 1)

    for ip, phi in enumerate(phis):
        # Center of tube cross-section in XY plane
        cx = attach_x + major_r * np.cos(phi)
        cy = major_r * np.sin(phi)
        # Radial outward direction in XY plane and Z axis
        rx, ry = np.cos(phi), np.sin(phi)
        for psi in psis:
            px = cx + tube_r * np.cos(psi) * rx
            py = cy + tube_r * np.cos(psi) * ry
            pz = tube_r * np.sin(psi)
            verts.append((float(px), float(py), float(pz)))
            # Map handle UVs into the solid handle strip u in [0.85, 0.98]
            uvs.append((0.92, float(ip / n_arc)))

    stride = n_tube + 1
    for ip in range(n_arc):
        for it in range(n_tube):
            v00 = base_idx + ip * stride + it
            v01 = base_idx + ip * stride + (it + 1)
            v10 = base_idx + (ip + 1) * stride + it
            v11 = base_idx + (ip + 1) * stride + (it + 1)
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))


def _write_obj(
    path: Path,
    verts: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    faces: list[tuple[int, int, int]],
) -> None:
    lines = ["# Procedurally generated 3D mesh for Monty null-observation demo"]
    for x, y, z in verts:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for u, v in uvs:
        lines.append(f"vt {u:.6f} {v:.6f}")
    for a, b, c in faces:
        lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    path.write_text("\n".join(lines) + "\n")


def _write_texture(path: Path, size: int = 256) -> None:
    """Create a desaturated CMB-like smooth greyscale texture shared by cup and mug.

    A band-limited periodic Gaussian random field on the cylindrical body plus
    smooth bright/dark regional "hot spots" breaks 360-degree yaw symmetry using
    luminance alone (zero saturation), while remaining 100% identical across the
    shared body of ``cup`` and ``mug``.
    """
    rng = np.random.default_rng(42)
    n_u = round(size * 0.8)
    white = rng.standard_normal((size, n_u))
    spec = np.fft.rfft2(white)
    ky = np.fft.fftfreq(size)[:, None] * size
    kx = np.fft.rfftfreq(n_u)[None, :] * n_u
    k = np.sqrt((kx * 1.0) ** 2 + (ky * 2.0) ** 2)
    power = np.exp(-0.5 * ((k - 3.8) / 1.8) ** 2) + 0.4 * np.exp(
        -0.5 * ((k - 1.8) / 1.0) ** 2
    )
    power[0, 0] = 0.0
    body_field = np.fft.irfft2(spec * power, s=(size, n_u))
    body_field = 0.45 * (body_field - body_field.mean()) / (body_field.std() + 1e-8)

    u_body = np.linspace(0.0, 1.0, n_u, endpoint=False)[None, :]
    v_body = np.linspace(1.0, 0.0, size)[:, None]
    theta = 2.0 * np.pi * u_body

    # Smooth regional hot (+) and cold (-) spots wrapped cleanly in azimuth
    spots = [
        (1.35, 0.58, 0.42, 0.16, +2.4),
        (1.85, 0.38, 0.42, 0.16, -2.4),
        (3.15, 0.62, 0.55, 0.20, +1.5),
        (4.55, 0.42, 0.55, 0.22, -1.6),
        (5.70, 0.65, 0.50, 0.18, +1.2),
        (0.45, 0.30, 0.45, 0.18, -1.3),
    ]
    for th0, v0, s_th, s_v, amp in spots:
        dth = np.arctan2(np.sin(theta - th0), np.cos(theta - th0))
        dv = v_body - v0
        body_field += amp * np.exp(-0.5 * ((dth / s_th) ** 2 + (dv / s_v) ** 2))

    f_min, f_max = float(body_field.min()), float(body_field.max())
    norm = (body_field - f_min) / max(f_max - f_min, 1e-6)
    lum = np.full((size, size), 155, dtype=np.uint8)
    lum[:, :n_u] = (18.0 + 228.0 * norm).astype(np.uint8)
    # Periodic seam padding past u=0.8 prevents bilinear wrap bleed
    lum[:, n_u : n_u + 4] = lum[:, 0:4]

    rgb = np.stack([lum, lum, lum], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(path)


def generate_cup_and_mug_assets(assets_dir: Path) -> Path:
    """Generate identical-body ``cup`` and ``mug`` OBJ + PNG assets.

    Returns:
        Path to the directory containing ``cup/`` and ``mug/`` subdirectories.
    """
    cup_dir = assets_dir / "cup"
    mug_dir = assets_dir / "mug"
    cup_dir.mkdir(parents=True, exist_ok=True)
    mug_dir.mkdir(parents=True, exist_ok=True)

    verts, uvs, faces = _build_cylinder_mesh(BODY_RADIUS, BODY_HEIGHT)
    _write_obj(cup_dir / "textured.obj", verts, uvs, faces)
    _write_texture(cup_dir / "texture_map.png")

    mug_verts = list(verts)
    mug_uvs = list(uvs)
    mug_faces = list(faces)
    _append_handle_mesh(
        mug_verts,
        mug_uvs,
        mug_faces,
        attach_x=HANDLE_CENTER_X - 0.004,
        major_r=HANDLE_MAJOR_R,
        tube_r=HANDLE_TUBE_R,
    )
    _write_obj(mug_dir / "textured.obj", mug_verts, mug_uvs, mug_faces)
    _write_texture(mug_dir / "texture_map.png")
    return assets_dir


# ---------------------------------------------------------------------------
# 2. MuJoCo Surface-Agent Setup, Training, and Comparative Evaluation
# ---------------------------------------------------------------------------


PERIPH_OFFSETS = (
    (-0.005, -0.005, 0.0),
    (0.000, -0.005, 0.0),
    (0.005, -0.005, 0.0),
    (-0.005, 0.000, 0.0),
    (0.005, 0.000, 0.0),
    (-0.005, 0.005, 0.0),
    (0.000, 0.005, 0.0),
    (0.005, 0.005, 0.0),
)


def _make_simulator(
    assets_dir: Path, *, with_peripheral_sms: bool = False
) -> MuJoCoSimulator:
    sensor_configs = {
        SensorID("patch"): SensorConfig(
            position=(0.0, 0.0, 0.0),
            resolution=Resolution2D(width=64, height=64),
            zoom=10.0,
        ),
        SensorID("view_finder"): SensorConfig(
            position=(0.0, 0.0, 0.03),
            resolution=Resolution2D(width=64, height=64),
            zoom=1.0,
        ),
    }
    if with_peripheral_sms:
        for i, pos in enumerate(PERIPH_OFFSETS):
            sensor_configs[SensorID(f"patch_periph_{i}")] = SensorConfig(
                position=pos,
                resolution=Resolution2D(width=16, height=16),
                zoom=10.0,
            )
    agent = partial(
        SurfaceAgent,
        agent_id=AgentID("agent_id_0"),
        sensor_configs=sensor_configs,
        position=(0.0, 1.5, 0.14),
    )
    return MuJoCoSimulator(
        agents=[agent],
        data_path=assets_dir,
        raise_actuate_missing=False,
    )


def _apply_transforms(
    observations, proprioceptive_state, transforms: list
):
    obs = copy.deepcopy(observations)
    for t in transforms:
        obs = t.call(obs, state=proprioceptive_state)
    return obs


def _make_transforms(*, with_peripheral_sms: bool = False) -> list:
    sensor_ids = [SensorID("patch"), SensorID("view_finder")]
    resolutions = [[64, 64], [64, 64]]
    zooms = [10.0, 1.0]
    depth_clip_sensors = [0]
    if with_peripheral_sms:
        for i in range(len(PERIPH_OFFSETS)):
            sensor_ids.append(SensorID(f"patch_periph_{i}"))
            resolutions.append([16, 16])
            zooms.append(10.0)
            depth_clip_sensors.append(len(sensor_ids) - 1)
    return [
        DepthTo3DLocations(
            agent_id=AgentID("agent_id_0"),
            sensor_ids=sensor_ids,
            resolutions=resolutions,
            world_coord=True,
            zooms=zooms,
            get_all_points=True,
            use_semantic_sensor=False,
            depth_clip_sensors=depth_clip_sensors,
            clip_value=0.05,
        ),
    ]


def _make_motor_system(use_goal_driven_actions: bool) -> MotorSystem:
    policy = SurfacePolicyCurvatureInformed(
        agent_id=AgentID("agent_id_0"),
        alpha=0.1,
        desired_object_distance=0.025,
        pc_alpha=0.5,
        max_pc_bias_steps=32,
        min_general_steps=8,
        min_heading_steps=12,
        action_sampler=ConstantSampler(
            actions=[
                MoveForward,
                MoveTangentially,
                OrientHorizontal,
                OrientVertical,
            ],
            rotation_degrees=5.0,
            translation_distance=0.004,
        ),
        use_goal_driven_actions=use_goal_driven_actions,
    )
    return MotorSystem(policy_selector=SinglePolicySelector(policy=policy))


def _make_monty(
    attention_system: AttentionSystem,
    *,
    use_goal_driven_actions: bool,
    min_post_goal_success_steps: int = 3,
    trained_lm: EvidenceGraphLM | None = None,
    with_peripheral_sms: bool = False,
) -> MontyForEvidenceGraphMatching:
    if trained_lm is not None:
        lm = copy.deepcopy(trained_lm)
        if lm.gsg is not None:
            lm.gsg.parent_lm = lm
            lm.gsg.min_post_goal_success_steps = min_post_goal_success_steps
    else:
        gsg = EvidenceGoalGenerator(
            parent_lm=None,
            goal_tolerances={"location": 0.015},
            elapsed_steps_factor=10,
            min_post_goal_success_steps=min_post_goal_success_steps,
            x_percent_scale_factor=0.75,
        )
        lm = EvidenceGraphLM(
            max_match_distance=0.01,
            tolerances={
                "patch": {
                    "hsv": np.array([0.1, 0.2, 0.10]),
                    "principal_curvatures_log": np.ones(2),
                }
            },
            feature_weights={
                "patch": {
                    "hsv": np.array([0.0, 0.0, 4.0]),
                    "pose_vectors": np.ones(3),
                    "principal_curvatures_log": np.ones(2),
                }
            },
            evidence_threshold_config="all",
            x_percent_threshold=20,
            object_evidence_threshold=1.0,
            max_graph_size=0.3,
            num_model_voxels_per_dim=100,
            use_multithreading=False,
            gsg=gsg,
            hypotheses_updater_class=BurstSamplingHypothesesUpdater,
            hypotheses_updater_args=dict(
                max_nneighbors=5,
                sampling_multiplier=0.8,
                deletion_trigger_slope=0.2,
                sampling_burst_duration=5,
                burst_trigger_slope=1.0,
            ),
        )

    patch_sm = CameraSM(
        sensor_module_id="patch",
        is_surface_sm=True,
        features=[
            "pose_vectors",
            "pose_fully_defined",
            "on_object",
            "object_coverage",
            "min_depth",
            "mean_depth",
            "hsv",
            "principal_curvatures",
            "principal_curvatures_log",
            "gaussian_curvature",
            "mean_curvature",
            "gaussian_curvature_sc",
            "mean_curvature_sc",
        ],
        save_raw_obs=False,
    )
    vf_sm = ExperimentSensorModule(
        sensor_module_id="view_finder",
        sensor_id=SensorID("view_finder"),
        transforms=[],
    )

    sensor_modules = [patch_sm, vf_sm]
    sm_to_agent_dict = {
        "patch": AgentID("agent_id_0"),
        "view_finder": AgentID("agent_id_0"),
    }
    if with_peripheral_sms:
        for i in range(len(PERIPH_OFFSETS)):
            sid = f"patch_periph_{i}"
            sensor_modules.append(
                CameraSM(
                    sensor_module_id=sid,
                    is_surface_sm=False,
                    features=["pose_vectors", "pose_fully_defined", "on_object"],
                    save_raw_obs=False,
                )
            )
            sm_to_agent_dict[sid] = AgentID("agent_id_0")

    return MontyForEvidenceGraphMatching(
        sensor_modules=sensor_modules,
        learning_modules=[lm],
        motor_system=_make_motor_system(use_goal_driven_actions),
        sm_to_agent_dict=sm_to_agent_dict,
        sm_to_lm_matrix=[[0]],
        lm_to_lm_matrix=None,
        lm_to_lm_vote_matrix=None,
        attention_system=attention_system,
    )


def _capture_overview_image(
    assets_dir: Path, obj_name: str, yaw_deg: float = -25.0
) -> np.ndarray:
    """Render a clean RGB view of the 3D object from slightly off-axis.

    Returns:
        RGB image array of shape (256, 256, 3).
    """
    agent = partial(
        SurfaceAgent,
        agent_id=AgentID("agent_id_0"),
        sensor_configs={
            SensorID("view_finder"): SensorConfig(
                position=(0.0, 0.0, 0.0),
                resolution=Resolution2D(width=256, height=256),
                zoom=1.2,
            ),
        },
        position=(0.02, 1.52, 0.22),
    )
    sim = MuJoCoSimulator(
        agents=[agent],
        data_path=assets_dir,
        raise_actuate_missing=False,
    )
    try:
        rot = Rotation.from_euler("y", yaw_deg, degrees=True)
        q_wxyz = tuple(float(c) for c in rot.as_quat())
        sim.add_object(
            name=obj_name,
            position=OBJECT_POS,
            rotation=q_wxyz,
            semantic_id=SemanticID(1),
        )
        obs = sim.observations
        return obs[AgentID("agent_id_0")][SensorID("view_finder")]["rgba"][
            :, :, :3
        ].copy()
    finally:
        sim.close()


def _train_cup_and_mug(assets_dir: Path) -> EvidenceGraphLM:
    """Build complete 3D models of ``cup`` and ``mug`` by orbiting around each object.

    Keeping both objects at identity rotation while orbiting the surface agent
    around all azimuths and heights guarantees dense, canonical 3D coverage of
    both the shared cylindrical body and the mug's +X handle.

    Returns:
        Trained EvidenceGraphLM holding graphs for ``cup`` and ``mug``.
    """
    # Remove unused quaternion import
    sim = _make_simulator(assets_dir)
    transforms = _make_transforms()
    monty = _make_monty(NoopAttentionSystem(), use_goal_driven_actions=False)
    monty.set_experiment_mode(ExperimentMode.TRAIN)
    lm = monty.learning_modules[0]
    ctx = RuntimeContext(rng=np.random.RandomState(42))

    # Orbit poses around the object looking radially inward toward the Y axis.
    # Surface patch depth is clipped at 0.05 m, so place camera ~2.5 cm from surface.
    azimuths = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    y_offsets = np.linspace(-0.042, 0.042, 7)
    orbit_radius = BODY_RADIUS + 0.025

    def _look_at_quat(
        cam_pos: np.ndarray, target_pos: np.ndarray
    ) -> tuple[float, float, float, float]:
        """Return camera orientation QuaternionWXYZ whose -Z axis points at target."""
        forward = target_pos - cam_pos
        forward /= np.linalg.norm(forward)
        z_axis = -forward
        up = np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rot_mat = np.column_stack([x_axis, y_axis, z_axis])
        q_wxyz = Rotation.from_matrix(rot_mat).as_quat()
        return (float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]))

    obj_center = np.array(OBJECT_POS, dtype=np.float64)

    try:
        for obj_idx, obj_name in enumerate(["cup", "mug"]):
            sim.remove_all_objects()
            sim.add_object(
                name=obj_name,
                position=OBJECT_POS,
                rotation=(1.0, 0.0, 0.0, 0.0),
                semantic_id=SemanticID(obj_idx + 1),
            )
            sim.reset()
            monty.reset()
            monty.switch_to_exploratory_step()
            target = PrimaryTarget(
                object_name=obj_name,
                semantic_id=obj_idx + 1,
                position=OBJECT_POS,
                rotation=(1.0, 0.0, 0.0, 0.0),
                euler_rotation=(0.0, 0.0, 0.0),
                quat_rotation=np.array([0.0, 0.0, 0.0, 1.0]),
                scale=(1.0, 1.0, 1.0),
            )
            monty.fixme_set_ground_truth(
                primary_target=target,
                semantic_id_to_label={SemanticID(obj_idx + 1): obj_name},
            )

            # Build scan poses: full 360-degree body scan
            scan_poses: list[tuple[np.ndarray, np.ndarray]] = []
            for y_off in y_offsets:
                tgt = obj_center + np.array([0.0, y_off, 0.0])
                for az in azimuths:
                    cam = tgt + np.array(
                        [orbit_radius * np.sin(az), 0.0, orbit_radius * np.cos(az)]
                    )
                    scan_poses.append((cam, tgt))

            # For mug, also scan the +X handle from outside (+X, +Z, -Z) and
            # scan the body behind the handle from angled +/-Z views so that
            # cup is a strict geometric subset of mug (identical body + handle).
            if obj_name == "mug":
                for phi in np.linspace(-0.45 * np.pi, 0.45 * np.pi, 13):
                    hx = (HANDLE_CENTER_X - 0.004) + HANDLE_MAJOR_R * np.cos(phi)
                    hy = HANDLE_MAJOR_R * np.sin(phi)
                    tgt = obj_center + np.array([hx, hy, 0.0])
                    for cam_offset in [
                        np.array([0.032, 0.0, 0.0]),
                        np.array([0.0, 0.0, 0.032]),
                        np.array([0.0, 0.0, -0.032]),
                    ]:
                        scan_poses.append((tgt + cam_offset, tgt))
                # Angled views of the +X body wall behind the handle
                for y_off in y_offsets:
                    tgt = obj_center + np.array([BODY_RADIUS, y_off, 0.0])
                    for z_sign in (-1.0, 1.0):
                        cam = tgt + np.array([0.015, 0.0, z_sign * 0.025])
                        scan_poses.append((cam, tgt))

            for cam_pos, tgt_pos in scan_poses:
                q = _look_at_quat(cam_pos, tgt_pos)
                actions = [
                    SetAgentPose(
                        agent_id=AgentID("agent_id_0"),
                        location=cam_pos,
                        rotation_quat=q,
                    ),
                    SetSensorRotation(
                        agent_id=AgentID("agent_id_0"),
                        rotation_quat=(1.0, 0.0, 0.0, 0.0),
                    ),
                ]
                obs, prop = sim.step(actions)
                obs = _apply_transforms(obs, prop, transforms)
                monty.motor_system._motor_only_step = False
                monty.aggregate_sensory_inputs(ctx, obs, prop)
                monty._step_learning_modules(ctx)

            lm.detected_object = obj_name
            lm.detected_rotation_r = None
            lm.buffer.stats["detected_location_rel_body"] = (
                lm.buffer.current_location()
            )
            monty.update_ltm()
    finally:
        sim.close()

    return lm


def _run_eval_episode(
    assets_dir: Path,
    trained_lm: EvidenceGraphLM,
    *,
    use_absent_attended_percepts: bool,
    max_steps: int = 160,
    max_matching_steps: int = 21,
    voxel_size: float = 0.005,
) -> dict:
    """Evaluate on ``cup`` (front-facing, identical to ``mug`` body) and log traces.

    Returns:
        Dictionary of trajectories, evidence curves, hypothesis counts, and snapshots.
    """
    sim = _make_simulator(assets_dir, with_peripheral_sms=use_absent_attended_percepts)
    transforms = _make_transforms(with_peripheral_sms=use_absent_attended_percepts)
    telemetry = DefaultAttentionSystemTelemetry()
    if use_absent_attended_percepts:
        attention: AttentionSystem = DefaultAttentionSystem(
            voxel_size=voxel_size,
            absent_attended_percept_policy=TopDownAbsentAttendedPerceptPolicy(),
            telemetry=telemetry,
        )
    else:
        attention = NoopAttentionSystem()

    monty = _make_monty(
        attention,
        use_goal_driven_actions=True,
        min_post_goal_success_steps=3,
        trained_lm=trained_lm,
        with_peripheral_sms=use_absent_attended_percepts,
    )
    monty.set_experiment_mode(ExperimentMode.EVAL)
    lm = monty.learning_modules[0]
    ctx = RuntimeContext(rng=np.random.RandomState(42))

    # Start slightly facing the front (-Z -> +Z face) of the cup (yaw=0):
    # handle on 'mug' is at +X (out of view initially, directly to the right!).
    sim.add_object(
        name="cup",
        position=OBJECT_POS,
        rotation=(1.0, 0.0, 0.0, 0.0),
        semantic_id=SemanticID(1),
    )
    obs, prop = sim.reset()
    obs = _apply_transforms(obs, prop, transforms)
    monty.reset()
    target = PrimaryTarget(
        object_name="cup",
        semantic_id=1,
        position=OBJECT_POS,
        rotation=(1.0, 0.0, 0.0, 0.0),
        euler_rotation=(0.0, 0.0, 0.0),
        quat_rotation=np.array([0.0, 0.0, 0.0, 1.0]),
        scale=(1.0, 1.0, 1.0),
    )
    monty.fixme_set_ground_truth(
        primary_target=target,
        semantic_id_to_label={SemanticID(1): "cup"},
    )

    ev_cup: list[float] = []
    ev_mug: list[float] = []
    cnt_cup: list[int] = []
    cnt_mug: list[int] = []
    null_culled_cup: list[int] = []
    null_culled_mug: list[int] = []
    null_tapered_cup: list[int] = []
    null_tapered_mug: list[int] = []
    null_step_indices: list[int] = []
    jump_step_indices: list[int] = []
    sensed_locs: list[np.ndarray] = []
    first_null_snapshot: dict | None = None
    first_off_obj_vf: np.ndarray | None = None
    matching_steps = 0
    recognized_at_step: int | None = None

    try:
        for _ in range(max_steps):
            # Snapshot hypotheses right before a step if a top-down voxel is live
            pre_hyps = None
            pre_last_loc = None
            had_td_voxel = False
            if (
                use_absent_attended_percepts
                and not monty.is_motor_only_step
                and isinstance(attention, DefaultAttentionSystem)
                and not attention._grid.top_down_voxels().empty
                and "cup" in lm._hypotheses
                and "mug" in lm._hypotheses
            ):
                had_td_voxel = True
                pre_hyps = {
                    "cup": copy.deepcopy(lm._hypotheses["cup"]),
                    "mug": copy.deepcopy(lm._hypotheses["mug"]),
                }
                pre_last_loc = (
                    lm.buffer.last_location.copy()
                    if lm.buffer.last_location is not None
                    else None
                )

            was_motor_only = monty.is_motor_only_step
            actions = monty.step(ctx, obs, prop)

            if not was_motor_only:
                raw_sm = monty.sensor_module_outputs[0]
                att_sm = (
                    monty._attended_percepts[0]
                    if monty._attended_percepts is not None
                    else raw_sm
                )
                if (
                    raw_sm is not None
                    and not raw_sm.get_on_object()
                    and first_off_obj_vf is None
                ):
                    first_off_obj_vf = obs[AgentID("agent_id_0")][
                        SensorID("view_finder")
                    ]["rgba"][:, :, :3].copy()

                if lm.buffer.get_last_obs_processed():
                    step_idx = matching_steps
                    matching_steps += 1
                    is_null = att_sm is not None and att_sm.is_absent_attended_percept()
                    if is_null:
                        null_step_indices.append(step_idx)
                    if monty._goals:
                        jump_step_indices.append(step_idx)

                    if att_sm is not None and att_sm.location is not None:
                        sensed_locs.append(att_sm.location.copy())

                    ev_c = (
                        float(np.max(lm._hypotheses["cup"].evidence))
                        if "cup" in lm._hypotheses and lm._hypotheses["cup"].count > 0
                        else np.nan
                    )
                    ev_m = (
                        float(np.max(lm._hypotheses["mug"].evidence))
                        if "mug" in lm._hypotheses and lm._hypotheses["mug"].count > 0
                        else np.nan
                    )
                    ev_cup.append(ev_c)
                    ev_mug.append(ev_m)
                    cnt_cup.append(
                        lm._hypotheses["cup"].count if "cup" in lm._hypotheses else 0
                    )
                    cnt_mug.append(
                        lm._hypotheses["mug"].count if "mug" in lm._hypotheses else 0
                    )

                    step_culled_c = 0
                    step_culled_m = 0
                    step_tapered_c = 0
                    step_tapered_m = 0
                    if (
                        had_td_voxel
                        and is_null
                        and pre_hyps is not None
                        and pre_last_loc is not None
                        and att_sm is not None
                    ):
                        disp = att_sm.location - pre_last_loc
                        displaced = {
                            k: lm.hypotheses_updater.displace_hypotheses(
                                pre_hyps[k], disp, k
                            )
                            for k in ("cup", "mug")
                        }
                        displacer = lm.hypotheses_updater._hypotheses_displacer
                        dists_by_obj = {
                            k: displacer.nearest_node_distances(
                                displaced[k], k, "patch"
                            )
                            for k in ("cup", "mug")
                        }
                        cull_mask = {
                            k: dists_by_obj[k] <= voxel_size for k in ("cup", "mug")
                        }
                        taper_mask = {
                            k: (dists_by_obj[k] > voxel_size)
                            & (dists_by_obj[k] < lm.max_match_distance)
                            for k in ("cup", "mug")
                        }
                        step_culled_c = int(np.sum(cull_mask["cup"]))
                        step_culled_m = int(np.sum(cull_mask["mug"]))
                        step_tapered_c = int(np.sum(taper_mask["cup"]))
                        step_tapered_m = int(np.sum(taper_mask["mug"]))
                        if first_null_snapshot is None:
                            agent_state = prop[AgentID("agent_id_0")]
                            cam_pos = np.asarray(agent_state.position, dtype=np.float64)
                            q = agent_state.rotation
                            cam_rot = Rotation.from_quat(np.array([q.w, q.x, q.y, q.z]))
                            cam_forward = cam_rot.apply(np.array([0.0, 0.0, -1.0]))
                            first_null_snapshot = {
                                "step_idx": step_idx,
                                "null_loc": att_sm.location.copy(),
                                "voxel_size": voxel_size,
                                "cam_pos": cam_pos,
                                "cam_forward": cam_forward,
                                "raw_on_object": bool(raw_sm.get_on_object())
                                if raw_sm is not None
                                else False,
                                "displaced": displaced,
                                "cull_mask": cull_mask,
                                "taper_mask": taper_mask,
                                "vf_rgb": obs[AgentID("agent_id_0")][
                                    SensorID("view_finder")
                                ]["rgba"][:, :, :3].copy(),
                            }
                    null_culled_cup.append(step_culled_c)
                    null_culled_mug.append(step_culled_m)
                    null_tapered_cup.append(step_tapered_c)
                    null_tapered_mug.append(step_tapered_m)

                    lm.update_terminal_condition()
                    if lm.terminal_state == "match" and recognized_at_step is None:
                        recognized_at_step = matching_steps
                        break
                    if matching_steps >= max_matching_steps:
                        break

            obs, prop = sim.step(actions)
            obs = _apply_transforms(obs, prop, transforms)
    finally:
        sim.close()

    return {
        "ev_cup": ev_cup,
        "ev_mug": ev_mug,
        "cnt_cup": cnt_cup,
        "cnt_mug": cnt_mug,
        "null_culled_cup": null_culled_cup,
        "null_culled_mug": null_culled_mug,
        "null_tapered_cup": null_tapered_cup,
        "null_tapered_mug": null_tapered_mug,
        "null_step_indices": null_step_indices,
        "jump_step_indices": jump_step_indices,
        "sensed_locs": np.array(sensed_locs) if sensed_locs else np.empty((0, 3)),
        "first_null_snapshot": first_null_snapshot,
        "first_off_obj_vf": first_off_obj_vf,
        "matching_steps": matching_steps,
        "terminal_state": lm.terminal_state,
        "mlh": lm.current_mlh["graph_id"],
        "possible_matches": list(lm.get_possible_matches()),
        "recognized_at_step": recognized_at_step,
        "attention_events": telemetry.state_dict()["absent_attended_percepts"]
        if use_absent_attended_percepts
        else [],
    }


def plot_cup_vs_mug(
    cup_rgb: np.ndarray,
    mug_rgb: np.ndarray,
    cup_nodes: np.ndarray,
    mug_nodes: np.ndarray,
    baseline: dict,
    null_obs: dict,
    output_path: Path,
) -> None:
    """Render 2x3 visualization comparing baseline vs. null obs in 3D MuJoCo."""
    fig = plt.figure(figsize=(18.5, 10.5), dpi=150)
    gs = fig.add_gridspec(
        2, 3, width_ratios=[1.0, 1.35, 1.15], hspace=0.34, wspace=0.24
    )

    # --- Top-Left: Rendered 3D Cup & Mug in MuJoCo ---
    ax_objs = fig.add_subplot(gs[0, 0])
    divider = np.full((256, 8, 3), 255, dtype=np.uint8)
    combined_rgb = np.concatenate([cup_rgb, divider, mug_rgb], axis=1)
    ax_objs.imshow(combined_rgb)
    ax_objs.set_title(
        "3D MuJoCo Objects: Cup (left) vs. Mug (right)\n"
        "(Shared CMB-like greyscale body; mug adds +X handle)",
        fontsize=10,
        fontweight="bold",
    )
    ax_objs.axis("off")

    # --- Top-Middle: Viewfinder RGB + Side-On Jump View (Agent + Attention Cube) ---
    gs_mid = gs[0, 1].subgridspec(1, 2, width_ratios=[0.9, 1.15], wspace=0.14)
    ax_jump = fig.add_subplot(gs_mid[0, 0])
    ax_side = fig.add_subplot(gs_mid[0, 1])

    snap = null_obs["first_null_snapshot"]
    if snap is not None:
        jump_img = snap["vf_rgb"]
    elif null_obs["first_off_obj_vf"] is not None:
        jump_img = null_obs["first_off_obj_vf"]
    else:
        jump_img = cup_rgb
    ax_jump.imshow(jump_img)
    h, w = jump_img.shape[:2]
    ax_jump.plot(
        w / 2, h / 2, marker="+", color=TBP_PINK, markersize=16, markeredgewidth=2.4
    )
    ax_jump.set_title("Viewfinder After Jump", fontsize=9.5)
    ax_jump.axis("off")

    # Side-on view projected onto the jump azimuth plane (radial horizontal,
    # world Y vertical, in mm relative to OBJECT_POS) so the jumped agent,
    # gaze ray, and attention cube are always cleanly visible regardless of
    # which yaw angle around the symmetric grey cup the agent jumped to.
    obj_origin = np.array(OBJECT_POS, dtype=np.float64)
    cup_mm = (cup_nodes - obj_origin) * 1000.0
    mug_mm = (mug_nodes - obj_origin) * 1000.0

    if snap is not None:
        cam_mm = (snap["cam_pos"] - obj_origin) * 1000.0
        fwd = snap["cam_forward"]
        null_mm = (snap["null_loc"] - obj_origin) * 1000.0
        rad_xz = np.array([cam_mm[0], cam_mm[2]], dtype=np.float64)
        rad_norm = float(np.linalg.norm(rad_xz))
        rad_dir = rad_xz / rad_norm if rad_norm > 1e-6 else np.array([1.0, 0.0])
    else:
        rad_dir = np.array([1.0, 0.0])

    # Project cup body points onto (radial, Y)
    cup_r = cup_mm[:, 0] * rad_dir[0] + cup_mm[:, 2] * rad_dir[1]
    ax_side.scatter(
        cup_r,
        cup_mm[:, 1],
        s=14,
        color=TBP_GREY,
        alpha=0.55,
        label="Cup body (observed)",
        zorder=2,
    )

    if snap is not None:
        cam_r = float(cam_mm[0] * rad_dir[0] + cam_mm[2] * rad_dir[1])
        cam_y = float(cam_mm[1])
        fwd_r = float(fwd[0] * rad_dir[0] + fwd[2] * rad_dir[1])
        fwd_y = float(fwd[1])
        null_r = float(null_mm[0] * rad_dir[0] + null_mm[2] * rad_dir[1])
        null_y = float(null_mm[1])
        vs_mm = snap["voxel_size"] * 1000.0
        cube_mm = 3.0 * vs_mm  # 15 mm Gaussian-like cube

        # 15x15 mm top-down attention cube (Purple) + 5x5 mm center voxel (Gold)
        ax_side.add_patch(
            Rectangle(
                (null_r - cube_mm / 2.0, null_y - cube_mm / 2.0),
                cube_mm,
                cube_mm,
                facecolor=TBP_PURPLE,
                alpha=0.22,
                edgecolor=TBP_PURPLE,
                linewidth=1.8,
                label="15x15 mm top-down cube",
                zorder=4,
            )
        )
        ax_side.add_patch(
            Rectangle(
                (null_r - vs_mm / 2.0, null_y - vs_mm / 2.0),
                vs_mm,
                vs_mm,
                facecolor=TBP_GOLD,
                alpha=0.85,
                edgecolor=TBP_PURPLE,
                linewidth=1.0,
                label="5x5 mm center voxel",
                zorder=5,
            )
        )
        # Jumped agent camera + 50 mm gaze ray (Pink)
        ray_end_r = cam_r + fwd_r * 50.0
        ray_end_y = cam_y + fwd_y * 50.0
        ax_side.plot(
            [cam_r, ray_end_r],
            [cam_y, ray_end_y],
            color=TBP_PINK,
            linewidth=2.4,
            linestyle="--",
            label="Gaze ray (50 mm reach)",
            zorder=6,
        )
        ax_side.scatter(
            [cam_r],
            [cam_y],
            s=120,
            marker="^",
            color=TBP_PINK,
            edgecolors="black",
            linewidths=0.8,
            label="Jumped agent",
            zorder=8,
        )

        n_cull_mug = int(np.sum(snap["cull_mask"]["mug"]))
        n_taper_mug = int(np.sum(snap["taper_mask"]["mug"]))
        n_cull_cup = int(np.sum(snap["cull_mask"]["cup"]))
        ax_side.set_title(
            f"Side-On View (Step {snap['step_idx']}): "
            f"Mug {n_cull_mug} culled / {n_taper_mug} tapered | Cup {n_cull_cup}",
            fontsize=8.6,
        )
        max_r = max(135.0, cam_r + 25.0)
    else:
        ax_side.set_title("Side-On View", fontsize=9.5)
        max_r = 135.0

    ax_side.set_aspect("equal", adjustable="box")
    ax_side.set_xlim(-65, max_r)
    ax_side.set_ylim(-85, 85)
    ax_side.set_xlabel("Radial pos. in jump plane (mm)", fontsize=8.5)
    ax_side.set_ylabel("World Y (mm)", fontsize=8.5)
    ax_side.grid(visible=True, alpha=0.25)
    ax_side.legend(loc="lower left", fontsize=6.5, framealpha=0.92, ncol=2)

    # --- Top-Right: Two Side-by-Side Orthographic Equal-Cube 3D Graphs ---
    gs_3d = gs[0, 2].subgridspec(1, 2, wspace=0.05)
    ax3d_cup = fig.add_subplot(gs_3d[0, 0], projection="3d")
    ax3d_mug = fig.add_subplot(gs_3d[0, 1], projection="3d")

    ax3d_cup.scatter(
        cup_mm[:, 0],
        cup_mm[:, 2],
        cup_mm[:, 1],
        s=10,
        alpha=0.38,
        color=TBP_BLUE,
        label="Cup graph",
    )
    ax3d_mug.scatter(
        mug_mm[:, 0],
        mug_mm[:, 2],
        mug_mm[:, 1],
        s=10,
        alpha=0.38,
        color=TBP_GOLD,
        label="Mug graph",
    )
    if snap is not None:
        cup_disp = (snap["displaced"]["cup"].locations - obj_origin) * 1000.0
        cup_cull = snap["cull_mask"]["cup"]
        mug_disp = (snap["displaced"]["mug"].locations - obj_origin) * 1000.0
        mug_cull = snap["cull_mask"]["mug"]
        mug_taper = snap["taper_mask"]["mug"]
        near_cup = np.linalg.norm(cup_disp, axis=1) < 100.0
        near_mug = np.linalg.norm(mug_disp, axis=1) < 100.0

        if np.any(near_cup & ~cup_cull):
            pts = cup_disp[near_cup & ~cup_cull]
            ax3d_cup.scatter(
                pts[:, 0],
                pts[:, 2],
                pts[:, 1],
                s=14,
                color=TBP_GREEN,
                alpha=0.45,
                label="Clamped",
            )
        if np.any(near_mug & mug_taper):
            pts = mug_disp[near_mug & mug_taper]
            ax3d_mug.scatter(
                pts[:, 0],
                pts[:, 2],
                pts[:, 1],
                s=34,
                marker="^",
                color=TBP_PURPLE,
                alpha=0.9,
                label="Tapered (5-10mm)",
                zorder=4,
            )
        if np.any(near_mug & mug_cull):
            pts = mug_disp[near_mug & mug_cull]
            ax3d_mug.scatter(
                pts[:, 0],
                pts[:, 2],
                pts[:, 1],
                s=48,
                marker="X",
                color=TBP_PINK,
                label="Culled (<=5mm)",
                zorder=5,
            )

    # Exact equal-span 170x170x170 mm cube + orthographic projection => true 1:1:1!
    for ax3, title in (
        (ax3d_cup, "Cup Model (Clamped)"),
        (ax3d_mug, "Mug Model (Handle Culled)"),
    ):
        ax3.set_proj_type("ortho")
        ax3.set_xlim(-75.0, 95.0)
        ax3.set_ylim(-85.0, 85.0)
        ax3.set_zlim(-85.0, 85.0)
        ax3.set_box_aspect((1.0, 1.0, 1.0))
        ax3.set_xticks([-50, 0, 50])
        ax3.set_yticks([-50, 0, 50])
        ax3.set_zticks([-50, 0, 50])
        ax3.tick_params(labelsize=7)
        ax3.set_xlabel("X", fontsize=8, labelpad=-2)
        ax3.set_ylabel("Z", fontsize=8, labelpad=-2)
        ax3.set_zlabel("Y", fontsize=8, labelpad=-2)
        ax3.set_title(title, fontsize=9, fontweight="bold")
        ax3.legend(loc="upper left", fontsize=6.8)
        ax3.view_init(elev=18, azim=-60)

    # --- Bottom-Left: Baseline Evidence Curve (steps 0..20) ---
    ax_base = fig.add_subplot(gs[1, 0])
    steps_b = np.arange(len(baseline["ev_cup"]))
    ax_base.plot(
        steps_b,
        baseline["ev_cup"],
        marker="o",
        markersize=4.5,
        linewidth=2.2,
        color=TBP_BLUE,
        label="cup (ground truth)",
    )
    ax_base.plot(
        steps_b,
        baseline["ev_mug"],
        marker="s",
        markersize=4.5,
        linewidth=2.2,
        linestyle="--",
        color=TBP_GOLD,
        label="mug (with handle)",
    )
    ax_base.set_xlim(0, 20)
    ax_base.set_xlabel("Matching Step")
    ax_base.set_ylabel("Max (MLH) Evidence")
    ax_base.set_title(
        f"Baseline (NoopAttentionSystem)\n"
        f"Cup & mug stay tied across steps 0-20 (MLH={baseline['mlh']})",
        fontsize=10,
        fontweight="bold",
    )
    ax_base.grid(visible=True, alpha=0.3)
    ax_base.legend(loc="upper left", fontsize=8.5)

    # --- Bottom-Middle: Null-Observation Evidence Curve (steps 0..20) ---
    ax_null = fig.add_subplot(gs[1, 1])
    steps_n = np.arange(len(null_obs["ev_cup"]))
    for i, ns in enumerate(null_obs["null_step_indices"]):
        ax_null.axvspan(
            ns - 0.35,
            ns + 0.35,
            color=TBP_PURPLE,
            alpha=0.16,
            label="Null observation step" if i == 0 else None,
        )
    ax_null.plot(
        steps_n,
        null_obs["ev_cup"],
        marker="o",
        markersize=4.5,
        linewidth=2.2,
        color=TBP_BLUE,
        label="cup (ground truth)",
    )
    ax_null.plot(
        steps_n,
        null_obs["ev_mug"],
        marker="s",
        markersize=4.5,
        linewidth=2.2,
        linestyle="--",
        color=TBP_GOLD,
        label="mug (with handle)",
    )
    # Shade evidence separation from first null step onward
    if null_obs["null_step_indices"]:
        ns0 = null_obs["null_step_indices"][0]
        ax_null.fill_between(
            steps_n[ns0:],
            null_obs["ev_mug"][ns0:],
            null_obs["ev_cup"][ns0:],
            color=TBP_BLUE,
            alpha=0.12,
        )
        final_gap = null_obs["ev_cup"][-1] - null_obs["ev_mug"][-1]
        ax_null.annotate(
            f"gap = +{final_gap:.2f}",
            xy=(steps_n[-1], 0.5 * (null_obs["ev_cup"][-1] + null_obs["ev_mug"][-1])),
            xytext=(steps_n[-1] - 4.4, null_obs["ev_mug"][-1] - 7.5),
            fontsize=8.5,
            fontweight="bold",
            color=TBP_BLUE,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5},
            arrowprops={"arrowstyle": "->", "color": TBP_BLUE, "lw": 1.2},
        )
    ax_null.set_xlim(0, 20)
    ax_null.set_xlabel("Matching Step")
    ax_null.set_ylabel("Max (MLH) Evidence")
    ax_null.set_title(
        f"With Top-Down Null Observations\n"
        f"Mug MLH culled at step {null_obs['null_step_indices']} "
        f"(MLH={null_obs['mlh']})",
        fontsize=10,
        fontweight="bold",
    )
    ax_null.grid(visible=True, alpha=0.3)
    ax_null.legend(loc="upper left", fontsize=8.5)

    # --- Bottom-Right: Null Culling Breakdown + Active Hypotheses (2 rows) ---
    gs_cnt = gs[1, 2].subgridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.42)
    ax_cull = fig.add_subplot(gs_cnt[0, 0])
    ax_cnt = fig.add_subplot(gs_cnt[1, 0])

    # Upper sub-panel: exact null-observation culling & tapering per step
    c_cull = np.asarray(null_obs["null_culled_cup"], dtype=int)
    m_cull = np.asarray(null_obs["null_culled_mug"], dtype=int)
    c_tap = np.asarray(null_obs["null_tapered_cup"], dtype=int)
    m_tap = np.asarray(null_obs["null_tapered_mug"], dtype=int)
    for ns in null_obs["null_step_indices"]:
        ax_cull.axvspan(ns - 0.45, ns + 0.45, color=TBP_PURPLE, alpha=0.14)
    ax_cull.bar(
        steps_n,
        m_cull,
        width=0.55,
        color=TBP_PINK,
        label=f"mug culled (<=5mm): {int(m_cull.sum())}",
    )
    ax_cull.bar(
        steps_n,
        m_tap,
        width=0.55,
        bottom=m_cull,
        color=TBP_PURPLE,
        alpha=0.85,
        label=f"mug tapered (5-10mm): {int(m_tap.sum())}",
    )
    ax_cull.plot(
        steps_n,
        c_cull + c_tap,
        color=TBP_BLUE,
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label=f"cup affected: {int(c_cull.sum() + c_tap.sum())}",
    )
    max_aff = max(int((m_cull + m_tap).max()), 10)
    ax_cull.set_xlim(0, 20)
    ax_cull.set_ylim(-2, max_aff * 1.28)
    ax_cull.set_ylabel("Null-Affected\nHypotheses", fontsize=8.5)
    ax_cull.set_title(
        "Null-Observation Effect vs. Active Hypotheses\n"
        "Only mug hypotheses are culled/tapered; cup = 0",
        fontsize=10,
        fontweight="bold",
    )
    ax_cull.grid(visible=True, alpha=0.3)
    ax_cull.legend(loc="upper left", fontsize=7.5)

    # Lower sub-panel: total active hypotheses (normal slope pruning + null cull)
    for i, ns in enumerate(null_obs["null_step_indices"]):
        ax_cnt.axvspan(
            ns - 0.35,
            ns + 0.35,
            color=TBP_PURPLE,
            alpha=0.16,
            label="Null step" if i == 0 else None,
        )
    ax_cnt.plot(
        steps_n,
        null_obs["cnt_cup"],
        marker="o",
        markersize=3.5,
        linewidth=2.0,
        color=TBP_BLUE,
        label="cup active (slope-pruned only)",
    )
    ax_cnt.plot(
        steps_n,
        null_obs["cnt_mug"],
        marker="s",
        markersize=3.5,
        linewidth=2.0,
        linestyle="--",
        color=TBP_GOLD,
        label="mug active (slope + null-culled)",
    )
    ax_cnt.set_xlim(0, 20)
    ax_cnt.set_xlabel("Matching Step")
    ax_cnt.set_ylabel("Active Count", fontsize=8.5)
    ax_cnt.grid(visible=True, alpha=0.3)
    ax_cnt.legend(loc="lower left", fontsize=7.2)

    fig.suptitle(
        "3D MuJoCo Surface Agent: Null Observation Disambiguates "
        "Greyscale CMB-Textured Cup vs. Mug at Missing Handle",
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
        help="Directory for generated meshes and figures.",
    )
    args = parser.parse_args()

    assets_dir = generate_cup_and_mug_assets(args.output_dir / "cup_vs_mug_assets")
    cup_rgb = _capture_overview_image(assets_dir, "cup")
    mug_rgb = _capture_overview_image(assets_dir, "mug")

    print("Training 3D models of 'cup' and 'mug' in MuJoCo...")
    trained_lm = _train_cup_and_mug(assets_dir)
    cup_nodes = trained_lm.graph_memory.get_locations_in_graph("cup", "patch")
    mug_nodes = trained_lm.graph_memory.get_locations_in_graph("mug", "patch")
    print(f"Learned graphs: cup={len(cup_nodes)} nodes, mug={len(mug_nodes)} nodes")

    print("Running evaluation on 'cup' WITHOUT null observations (baseline)...")
    baseline = _run_eval_episode(
        assets_dir, trained_lm, use_absent_attended_percepts=False
    )
    print(
        f"  Baseline: terminal={baseline['terminal_state']}, mlh={baseline['mlh']}, "
        f"steps={baseline['matching_steps']}, pm={baseline['possible_matches']}"
    )

    print("Running evaluation on 'cup' WITH top-down null observations...")
    null_obs = _run_eval_episode(
        assets_dir, trained_lm, use_absent_attended_percepts=True
    )
    print(
        f"  Null obs: terminal={null_obs['terminal_state']}, mlh={null_obs['mlh']}, "
        f"steps={null_obs['matching_steps']}, "
        f"null_steps={null_obs['null_step_indices']}, "
        f"pm={null_obs['possible_matches']}"
    )
    if null_obs["attention_events"]:
        hits = sum(1 for e in null_obs["attention_events"] if e["hit"])
        misses = sum(1 for e in null_obs["attention_events"] if not e["hit"])
        print(f"  Attention top-down events: {hits} hits, {misses} misses")

    out_file = args.output_dir / "cup_vs_mug_null_observation.png"
    plot_cup_vs_mug(
        cup_rgb, mug_rgb, cup_nodes, mug_nodes, baseline, null_obs, out_file
    )
    print(f"Saved figure to {out_file}")


if __name__ == "__main__":
    main()
