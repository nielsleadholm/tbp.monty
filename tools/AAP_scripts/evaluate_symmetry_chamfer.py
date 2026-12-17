# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Evaluate symmetry declarations using Chamfer distance on learned object models.

For every episode where an LM declares symmetry (``symmetric_rotations`` is not
``None``), this script:
  1. Loads the learned model point cloud for the ground-truth object from
     ``model.pt`` (``lm_dict[lm_index]["graph_memory"][obj][channel].pos``).
  2. Converts the stored hypothesis poses in ``symmetric_rotations`` to
     predicted object rotations (inverting them, matching ``logging_utils.py``)
     and computes each one's geodesic distance on SO(3) to the ground-truth
     rotation ``primary_target_rotation_quat``.
  3. Selects the symmetric rotation with the **maximum** geodesic distance to
     the ground-truth rotation (worst-case pose in the declared symmetry set).
  4. Rotates the learned model point cloud by that worst-case symmetric
     rotation vs. the ground-truth rotation (around the object's learned pivot
     ``primary_target_position``, default ``[0, 1.5, 0]``) and computes the
     Chamfer distance between the two rotated point clouds.

A small Chamfer distance (~1-3 mm, comparable to model node spacing) indicates a
genuine geometric symmetry (e.g. a cup, bowl, or box rotated 180°), whereas a
large Chamfer distance (e.g. >8-10 mm on a mug whose handle disagrees) exposes a
**false symmetry declaration** that Monty's min-over-symmetry geodesic error
hides.

Two input modes are supported:
  1. **Run an experiment directly** (with optional control comparison)::

       .venv/bin/python tools/absent_attended_percept_demo/evaluate_symmetry_chamfer.py \
           --experiment base_config_10distinctobj_surf_agent \
           --compare-control --num-workers 8 \
           --output-csv tools/absent_attended_percept_demo/output/symmetry_chamfer_b10s.csv

  2. **Evaluate saved detailed logs** (``detailed_run_stats.json`` or a
     ``detailed_run_stats/`` directory) paired with a ``model.pt``::

       .venv/bin/python tools/absent_attended_percept_demo/evaluate_symmetry_chamfer.py \
           --detailed-logs /path/to/detailed_run_stats.json \
           --model-path /path/to/pretrained/model.pt
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import logging
import multiprocessing as mp
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from scipy.spatial import KDTree

from tbp.monty.frameworks.run_env import setup_env

setup_env()

from tbp.monty.frameworks.run_parallel import (  # noqa: E402
    filter_episode_configs,
    generate_parallel_eval_configs,
)
from tbp.monty.frameworks.utils.logging_utils import (  # noqa: E402
    compute_pose_errors,
    rotations_to_quats,
)
from tbp.monty.geometry import Rotation  # noqa: E402
from tbp.monty.hydra import instantiate_experiment  # noqa: E402

CONF_DIR = str(Path(__file__).resolve().parents[2] / "src/tbp/monty/conf")
DEFAULT_PIVOT = np.array([0.0, 1.5, 0.0], dtype=np.float64)


def load_model_point_clouds(
    model_path: str | Path,
    lm_index: int = 0,
    input_channel: str = "patch",
) -> dict[str, npt.NDArray[np.float64]]:
    """Load learned object model 3D point clouds from a Monty ``model.pt`` file.

    Args:
        model_path: Path to ``model.pt`` or a directory containing ``model.pt``.
        lm_index: Learning module index inside ``lm_dict``. Defaults to ``0``.
        input_channel: Sensor channel key inside each graph (e.g. ``"patch"``).

    Returns:
        Dictionary mapping object graph ID to an ``(N, 3)`` float64 array of
        learned 3D node locations.

    Raises:
        FileNotFoundError: If ``model.pt`` cannot be found at ``model_path``.
    """
    path = Path(model_path).expanduser()
    if path.is_dir():
        path = path / "model.pt"
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    state_dict = torch.load(path, weights_only=False)
    graph_memory = state_dict["lm_dict"][lm_index]["graph_memory"]
    point_clouds: dict[str, npt.NDArray[np.float64]] = {}
    for graph_id, channels in graph_memory.items():
        if input_channel in channels:
            point_clouds[graph_id] = np.asarray(
                channels[input_channel].pos, dtype=np.float64
            )
    return point_clouds


def chamfer_distance(
    points_a: npt.NDArray[np.float64],
    points_b: npt.NDArray[np.float64],
) -> dict[str, float]:
    """Compute bidirectional Chamfer and surface discrepancy metrics.

    Args:
        points_a: First 3D point cloud, shape ``(N, 3)`` (meters).
        points_b: Second 3D point cloud, shape ``(M, 3)`` (meters).

    Returns:
        Dictionary with:
          - ``chamfer_l2_mm``: Symmetric mean L2 nearest-neighbor distance (mm),
            ``0.5 * (mean(d(A->B)) + mean(d(B->A))) * 1000``.
          - ``chamfer_l2_sq_mm2``: Symmetric mean squared-L2 Chamfer distance
            (mm^2), ``0.5 * (mean(d(A->B)^2) + mean(d(B->A)^2)) * 1e6``.
          - ``p95_l2_mm``: Symmetric 95th-percentile nearest-neighbor distance
            (mm), sensitive to localized asymmetric parts (e.g. a mug handle).
          - ``hausdorff_l2_mm``: Bidirectional max nearest-neighbor distance
            (mm).
    """
    d_ab, _ = KDTree(points_b).query(points_a, k=1)
    d_ba, _ = KDTree(points_a).query(points_b, k=1)
    d_ab = np.asarray(d_ab, dtype=np.float64)
    d_ba = np.asarray(d_ba, dtype=np.float64)
    return {
        "chamfer_l2_mm": float(0.5 * (np.mean(d_ab) + np.mean(d_ba)) * 1000.0),
        "chamfer_l2_sq_mm2": float(0.5 * (np.mean(d_ab**2) + np.mean(d_ba**2)) * 1e6),
        "p95_l2_mm": float(
            0.5 * (np.percentile(d_ab, 95) + np.percentile(d_ba, 95)) * 1000.0
        ),
        "hausdorff_l2_mm": float(max(np.max(d_ab), np.max(d_ba)) * 1000.0),
    }


def _to_predicted_object_rotations(
    symmetric_rotations: npt.ArrayLike,
    *,
    rotations_are_hypothesis_poses: bool = True,
) -> Rotation:
    """Convert stored ``symmetric_rotations`` to predicted object ``Rotation``s.

    Args:
        symmetric_rotations: Array of ``(K, 3, 3)`` rotation matrices or
            ``(K, 4)`` scalar-first (wxyz) quaternions.
        rotations_are_hypothesis_poses: Whether the inputs are Monty hypothesis
            poses (which map world displacements to model frame and must be
            inverted to obtain predicted object rotations). Defaults to ``True``.

    Returns:
        ``Rotation`` collection of predicted object orientations.

    Raises:
        ValueError: If ``symmetric_rotations`` has an unsupported array shape.
    """
    arr = np.asarray(symmetric_rotations, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (3, 3):
        arr = arr[np.newaxis, :, :]
    elif arr.ndim == 1 and arr.shape == (4,):
        arr = arr[np.newaxis, :]

    if arr.ndim == 3 and arr.shape[1:] == (3, 3):
        if rotations_are_hypothesis_poses:
            quats = rotations_to_quats(arr, invert=True)
            return Rotation.from_quat(quats)
        return Rotation.from_matrix(arr)

    if arr.ndim == 2 and arr.shape[1] == 4:
        rots = Rotation.from_quat(arr)
        return rots.inv() if rotations_are_hypothesis_poses else rots

    raise ValueError(f"Unsupported symmetric_rotations shape: {arr.shape}")


def evaluate_symmetry_declaration(
    model_points: npt.NDArray[np.float64],
    symmetric_rotations: npt.ArrayLike,
    target_rotation_quat: npt.ArrayLike,
    *,
    pivot: npt.ArrayLike = DEFAULT_PIVOT,
    center_mode: str = "origin",
    rotations_are_hypothesis_poses: bool = True,
) -> dict[str, float | int]:
    """Compute worst-case Chamfer distance for one declared symmetry set.

    Finds the rotation in ``symmetric_rotations`` with the **maximum** geodesic
    distance to ``target_rotation_quat``, rotates ``model_points`` by that
    rotation vs. the ground-truth rotation, and evaluates the Chamfer distance.

    Args:
        model_points: Learned model point cloud, shape ``(N, 3)`` (meters).
        symmetric_rotations: Stored ``symmetric_rotations`` from LM buffer
            stats (``(K, 3, 3)`` hypothesis pose matrices by default).
        target_rotation_quat: Ground-truth object rotation as scalar-first
            ``(w, x, y, z)`` quaternion.
        pivot: 3D world position around which the object was learned and rotated
            (default ``[0, 1.5, 0]``). Used when ``center_mode == "origin"``.
        center_mode: ``"origin"`` (subtract ``pivot``) or ``"centroid"``
            (subtract point-cloud mean).
        rotations_are_hypothesis_poses: Invert stored hypothesis poses before
            comparing to ground truth. Defaults to ``True``.

    Returns:
        Dictionary of geodesic error and Chamfer distance metrics.

    Raises:
        ValueError: If ``center_mode`` is not ``"origin"`` or ``"centroid"``.
    """
    pred_rots = _to_predicted_object_rotations(
        symmetric_rotations,
        rotations_are_hypothesis_poses=rotations_are_hypothesis_poses,
    )
    target_rot = Rotation.from_quat(np.asarray(target_rotation_quat, dtype=np.float64))
    errs_rad = np.asarray(
        compute_pose_errors(pred_rots, target_rot), dtype=np.float64
    ).reshape(-1)
    errs_deg = np.degrees(errs_rad)

    max_idx = int(np.argmax(errs_rad))
    max_sym_rot = pred_rots[max_idx]

    pts = np.asarray(model_points, dtype=np.float64)
    if center_mode == "origin":
        pts_local = pts - np.asarray(pivot, dtype=np.float64)
    elif center_mode == "centroid":
        pts_local = pts - pts.mean(axis=0)
    else:
        raise ValueError(f"Unknown center_mode: {center_mode!r}")

    pc_max = max_sym_rot.apply(pts_local)
    pc_gt = target_rot.apply(pts_local)
    cd = chamfer_distance(pc_max, pc_gt)

    return {
        "num_sym_rots": len(errs_deg),
        "min_sym_geodesic_deg": float(np.min(errs_deg)),
        "median_sym_geodesic_deg": float(np.median(errs_deg)),
        "max_sym_geodesic_deg": float(errs_deg[max_idx]),
        **cd,
    }


def evaluate_mlh_chamfer(
    model_points: npt.NDArray[np.float64],
    mlh_rotation_quat: npt.ArrayLike,
    target_rotation_quat: npt.ArrayLike,
    *,
    pivot: npt.ArrayLike = DEFAULT_PIVOT,
    center_mode: str = "origin",
) -> dict[str, float]:
    """Compute Chamfer distance between the model rotated by the MLH vs. ground truth.

    Unlike geodesic rotation error, Chamfer distance is naturally invariant to
    true geometric symmetries (e.g. a 180°-flipped box or cylinder scores ~1-3 mm)
    while penalizing asymmetric pose errors (e.g. a mug handle pointing the wrong
    way scores ~10 mm mean / ~21 mm p95).

    Args:
        model_points: Learned model point cloud, shape ``(N, 3)`` (meters).
        mlh_rotation_quat: Predicted object rotation from the MLH as a
            scalar-first ``(w, x, y, z)`` quaternion (e.g.
            ``detected_rotation_quat`` or ``mlh["rotation"].inv().as_quat()``).
        target_rotation_quat: Ground-truth object rotation as scalar-first
            ``(w, x, y, z)`` quaternion.
        pivot: 3D world position around which the object was learned and rotated
            (default ``[0, 1.5, 0]``). Used when ``center_mode == "origin"``.
        center_mode: ``"origin"`` or ``"centroid"``.

    Returns:
        Dictionary with ``mlh_chamfer_l2_mm``, ``mlh_chamfer_l2_sq_mm2``,
        ``mlh_p95_l2_mm``, and ``mlh_hausdorff_l2_mm``.

    Raises:
        ValueError: If ``center_mode`` is not ``"origin"`` or ``"centroid"``.
    """
    mlh_rot = Rotation.from_quat(np.asarray(mlh_rotation_quat, dtype=np.float64))
    target_rot = Rotation.from_quat(np.asarray(target_rotation_quat, dtype=np.float64))

    pts = np.asarray(model_points, dtype=np.float64)
    if center_mode == "origin":
        pts_local = pts - np.asarray(pivot, dtype=np.float64)
    elif center_mode == "centroid":
        pts_local = pts - pts.mean(axis=0)
    else:
        raise ValueError(f"Unknown center_mode: {center_mode!r}")

    cd = chamfer_distance(mlh_rot.apply(pts_local), target_rot.apply(pts_local))
    return {f"mlh_{k}": v for k, v in cd.items()}


# ---------------------------------------------------------------------------
# Mode 1: Evaluate saved detailed JSON logs
# ---------------------------------------------------------------------------


def _iter_detailed_episodes(detailed_path: Path):
    """Yield ``(episode_key, episode_dict)`` from detailed JSON log(s)."""
    if detailed_path.is_dir():
        for json_file in sorted(detailed_path.glob("*.json")):
            with json_file.open() as f:
                payload = json.load(f)
            if isinstance(payload, dict):
                yield from payload.items()
    else:
        with detailed_path.open() as f:
            text = f.read().strip()
        # Handle both single JSON dict and concatenated parallel JSON lines
        if text.startswith("{"):
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = None
            else:
                yield from payload.items()
                return
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                yield from payload.items()


def evaluate_from_detailed_logs(
    detailed_path: Path,
    model_path: Path,
    *,
    lm_id: str = "LM_0",
    input_channel: str = "patch",
    center_mode: str = "origin",
) -> pd.DataFrame:
    """Evaluate Chamfer distances for symmetry declarations in detailed logs.

    Args:
        detailed_path: Path to ``detailed_run_stats.json`` or directory of
            per-episode JSON files.
        model_path: Path to ``model.pt`` (or its parent directory).
        lm_id: Learning module key in the detailed logs. Defaults to ``"LM_0"``.
        input_channel: Sensor channel key in ``graph_memory``.
        center_mode: ``"origin"`` or ``"centroid"``.

    Returns:
        DataFrame with one row per episode containing symmetry Chamfer metrics.
    """
    lm_index = int(lm_id.rsplit("_", maxsplit=1)[-1])
    point_clouds = load_model_point_clouds(
        model_path, lm_index=lm_index, input_channel=input_channel
    )

    # Optionally load sibling eval_stats.csv for primary_performance / target metadata
    csv_path = detailed_path.parent / "eval_stats.csv"
    eval_df = pd.read_csv(csv_path) if csv_path.exists() else None

    rows: list[dict[str, Any]] = []
    for ep_idx, (ep_key, ep_data) in enumerate(_iter_detailed_episodes(detailed_path)):
        lm_data = ep_data.get(lm_id)
        if lm_data is None:
            continue
        sym_rots = lm_data.get("symmetric_rotations")
        target_info = lm_data.get("target") or ep_data.get("target")

        target_obj = None
        target_quat = None
        pivot = DEFAULT_PIVOT
        perf = None
        rep_err = None
        mlh_err = None

        if isinstance(target_info, dict):
            target_obj = target_info.get("object_name") or target_info.get(
                "primary_target_object"
            )
            target_quat = target_info.get("quat_rotation") or target_info.get(
                "rotation"
            )
            if target_info.get("position") is not None:
                pivot = np.asarray(target_info["position"], dtype=np.float64)

        if eval_df is not None and ep_idx < len(eval_df):
            erow = eval_df.iloc[ep_idx]
            target_obj = target_obj or erow.get("primary_target_object")
            perf = erow.get("primary_performance")
            rep_err = erow.get("rotation_error")
            mlh_err = erow.get("rotation_error_mlh")
            if target_quat is None and pd.notna(
                erow.get("primary_target_rotation_quat")
            ):
                raw_q = str(erow["primary_target_rotation_quat"]).strip("[]")
                target_quat = [float(x) for x in raw_q.split()]
            if pd.notna(erow.get("primary_target_position")):
                raw_p = str(erow["primary_target_position"]).strip("[]")
                pivot = np.asarray([float(x) for x in raw_p.split()], dtype=np.float64)

        rec: dict[str, Any] = {
            "episode": ep_key,
            "target_object": target_obj,
            "primary_performance": perf,
            "rotation_error": rep_err,
            "rotation_error_mlh": mlh_err,
            "symmetry_detected": sym_rots is not None,
        }
        if target_obj in point_clouds and target_quat is not None:
            mlh_quat = lm_data.get("detected_rotation_quat")
            if mlh_quat is not None:
                rec.update(
                    evaluate_mlh_chamfer(
                        model_points=point_clouds[target_obj],
                        mlh_rotation_quat=mlh_quat,
                        target_rotation_quat=target_quat,
                        pivot=pivot,
                        center_mode=center_mode,
                    )
                )
            if sym_rots is not None:
                rec.update(
                    evaluate_symmetry_declaration(
                        model_points=point_clouds[target_obj],
                        symmetric_rotations=sym_rots,
                        target_rotation_quat=target_quat,
                        pivot=pivot,
                        center_mode=center_mode,
                    )
                )
        rows.append(rec)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Mode 2: Run experiment episodes directly and compute Chamfer distances
# ---------------------------------------------------------------------------


START_TIMEOUT_S = 90
RUN_TIMEOUT_S = 1500
MAX_ATTEMPTS = 3


def _run_one_episode_to_file(
    args: tuple[str, int, dict, str, str, Path, Path],
) -> None:
    """Run a single episode in an isolated child process and write JSON result."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    logging.disable(logging.WARNING)

    condition, ep_idx, ep_cfg, input_channel, center_mode, started_flag, out_json = args
    ep_cfg = copy.deepcopy(ep_cfg)
    scratch = Path(tempfile.mkdtemp(prefix=f"sym_chamfer_{condition}_{ep_idx}_"))
    ep_cfg["config"]["logging"]["output_dir"] = scratch

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            with instantiate_experiment(ep_cfg) as exp:
                exp.save_state_dir = lambda output_dir=None: None  # noqa: ARG005
                started_flag.touch()
                exp.run()
                lm = exp.model.learning_modules[0]
                target_obj = exp.eval_env_interface.primary_target.object_name
                target_quat = np.asarray(
                    lm.primary_target_rotation_quat, dtype=np.float64
                )
                pivot = np.asarray(
                    exp.eval_env_interface.primary_target.position, dtype=np.float64
                )
                sym_rots = lm.buffer.stats.get("symmetric_rotations")
                det_quat = lm.buffer.stats.get("detected_rotation_quat")
                if det_quat is not None:
                    mlh_quat = np.asarray(det_quat, dtype=np.float64)
                else:
                    mlh_quat = np.asarray(
                        lm._get_current_mlh()["rotation"].inv().as_quat(),
                        dtype=np.float64,
                    )
                model_points = np.asarray(
                    lm.graph_memory.get_locations_in_graph(target_obj, input_channel),
                    dtype=np.float64,
                )
        with (scratch / "eval_stats.csv").open() as f:
            row = next(csv.DictReader(f))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    rec: dict[str, Any] = {
        "condition": condition,
        "episode": ep_idx,
        "target_object": target_obj,
        "primary_performance": row.get("primary_performance"),
        "monty_matching_steps": int(row["monty_matching_steps"]),
        "rotation_error": (
            float(row["rotation_error"]) if row.get("rotation_error") else np.nan
        ),
        "rotation_error_mlh": (
            float(row["rotation_error_mlh"])
            if row.get("rotation_error_mlh")
            else np.nan
        ),
        "symmetry_detected": sym_rots is not None,
    }
    rec.update(
        evaluate_mlh_chamfer(
            model_points=model_points,
            mlh_rotation_quat=mlh_quat,
            target_rotation_quat=target_quat,
            pivot=pivot,
            center_mode=center_mode,
        )
    )
    if sym_rots is not None:
        rec.update(
            evaluate_symmetry_declaration(
                model_points=model_points,
                symmetric_rotations=sym_rots,
                target_rotation_quat=target_quat,
                pivot=pivot,
                center_mode=center_mode,
            )
        )
    out_json.write_text(json.dumps(rec))


def evaluate_from_experiment(
    experiment_name: str,
    *,
    compare_control: bool = False,
    episodes_spec: str | None = None,
    num_workers: int = 8,
    input_channel: str = "patch",
    center_mode: str = "origin",
) -> pd.DataFrame:
    """Run an experiment (and optionally its control) and score symmetry declarations.

    Uses staggered ``spawn`` child processes with a startup watchdog to avoid
    occasional MuJoCo GL context creation hangs on macOS.

    Args:
        experiment_name: Hydra experiment config name (e.g.
            ``"base_config_10distinctobj_surf_agent"``).
        compare_control: Also run ``no_absent_attended_percept/<experiment_name>`` for comparison.
        episodes_spec: Optional episode slice/spec passed to
            ``filter_episode_configs`` (e.g. ``"0:20"``, ``"all"``).
        num_workers: Number of parallel spawn worker processes.
        input_channel: Sensor channel in the learned graph memory.
        center_mode: ``"origin"`` or ``"centroid"``.

    Returns:
        DataFrame with per-episode Chamfer and geodesic symmetry metrics.
    """
    conditions = [("absent_attended_percept", experiment_name)]
    if compare_control:
        conditions.insert(0, ("control", f"no_absent_attended_percept/{experiment_name}"))

    tasks: list[tuple[str, int, dict]] = []
    for cond_label, exp_name in conditions:
        with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
            cfg = hydra.compose(
                config_name="experiment",
                overrides=[
                    f"experiment={exp_name}",
                    "logging=basic_warning_monty_runs",
                ],
            )
        eval_cfgs = generate_parallel_eval_configs(
            cfg.experiment, cfg.experiment.config.logging.run_name
        )
        selected = filter_episode_configs(eval_cfgs, episodes_spec)
        for ep_cfg in selected:
            ep_idx = int(ep_cfg["config"]["episode"])
            tasks.append((cond_label, ep_idx, ep_cfg))

    ctx = mp.get_context("spawn")
    workers = min(num_workers, len(tasks)) if tasks else 1
    ipc_dir = Path(tempfile.mkdtemp(prefix="sym_chamfer_ipc_"))
    rows: list[dict[str, Any]] = []
    queue = [(t, 1) for t in tasks]
    running: dict[Any, tuple[tuple[str, int, dict], int, float, Path, Path]] = {}

    try:
        while queue or running:
            while queue and len(running) < workers:
                task, attempt = queue.pop(0)
                cond_label, ep_idx, ep_cfg = task
                tag = f"{cond_label}_{ep_idx}_a{attempt}"
                started_flag = ipc_dir / f"{tag}.started"
                out_json = ipc_dir / f"{tag}.json"
                proc = ctx.Process(
                    target=_run_one_episode_to_file,
                    args=(
                        (
                            cond_label,
                            ep_idx,
                            ep_cfg,
                            input_channel,
                            center_mode,
                            started_flag,
                            out_json,
                        ),
                    ),
                )
                proc.start()
                running[proc] = (task, attempt, time.time(), started_flag, out_json)
                time.sleep(0.2)

            time.sleep(0.3)
            for proc in list(running):
                task, attempt, began, started_flag, out_json = running[proc]
                age = time.time() - began
                done = out_json.exists()
                hung = (
                    not started_flag.exists() and not done and age > START_TIMEOUT_S
                ) or age > RUN_TIMEOUT_S
                if proc.is_alive() and not hung:
                    continue
                if proc.is_alive():
                    proc.terminate()
                proc.join()
                del running[proc]
                if out_json.exists():
                    rows.append(json.loads(out_json.read_text()))
                elif attempt < MAX_ATTEMPTS:
                    queue.append((task, attempt + 1))
    finally:
        shutil.rmtree(ipc_dir, ignore_errors=True)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["condition", "episode"]).reset_index(drop=True)
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print overall and per-object Chamfer summaries for symmetry declarations."""
    if df.empty:
        print("No episodes evaluated.")
        return

    group_col = "condition" if "condition" in df.columns else None
    groups = df.groupby(group_col) if group_col else [("all", df)]

    for cond, gdf in groups:
        sym = gdf[gdf["symmetry_detected"] & gdf["chamfer_l2_mm"].notna()]
        correct = gdf[gdf["primary_performance"].isin(["correct", "correct_mlh"])]
        print(f"\n=== Condition: {cond} (n={len(gdf)} episodes) ===")
        print(
            f"  Symmetry declared: {len(sym)}/{len(gdf)} "
            f"({100 * len(sym) / len(gdf):.1f}%)"
        )
        if not correct.empty:
            rep_mean = correct["rotation_error"].mean()
            mlh_mean = correct["rotation_error_mlh"].mean()
            print(
                f"  Rotation error (reported min): {rep_mean:.2f}°"
                f" | strict MLH: {mlh_mean:.2f}°"
            )
            if (
                "mlh_chamfer_l2_mm" in correct
                and correct["mlh_chamfer_l2_mm"].notna().any()
            ):
                mc = correct["mlh_chamfer_l2_mm"].dropna()
                mp95 = correct["mlh_p95_l2_mm"].dropna()
                print(
                    f"  MLH Chamfer L2 (mm, correct eps): mean={mc.mean():.2f}, "
                    f"median={mc.median():.2f}, p90={mc.quantile(0.9):.2f}, "
                    f"p95_surf_mean={mp95.mean():.2f}"
                )
        if sym.empty:
            print("  No symmetry declarations with Chamfer distance computed.")
            continue
        if "mlh_chamfer_l2_mm" in sym and sym["mlh_chamfer_l2_mm"].notna().any():
            smc = sym["mlh_chamfer_l2_mm"].dropna()
            print(
                f"  MLH Chamfer L2 (mm, sym eps only): mean={smc.mean():.2f}, "
                f"median={smc.median():.2f}"
            )
        print(
            f"  Max-geodesic symmetry rotation: "
            f"mean={sym['max_sym_geodesic_deg'].mean():.2f}°, "
            f"median={sym['max_sym_geodesic_deg'].median():.2f}°"
        )
        print(
            f"  Chamfer L2 (mm):    mean={sym['chamfer_l2_mm'].mean():.2f}, "
            f"median={sym['chamfer_l2_mm'].median():.2f}, "
            f"p90={sym['chamfer_l2_mm'].quantile(0.9):.2f}, "
            f"max={sym['chamfer_l2_mm'].max():.2f}"
        )
        print(
            f"  Chamfer L2^2 (mm²): mean={sym['chamfer_l2_sq_mm2'].mean():.2f} | "
            f"p95 L2 (mm): mean={sym['p95_l2_mm'].mean():.2f} | "
            f"Hausdorff (mm): mean={sym['hausdorff_l2_mm'].mean():.2f}"
        )

        by_obj = (
            sym.groupby("target_object")
            .agg(
                n=("episode", "size"),
                pool=("num_sym_rots", "mean"),
                max_geo_deg=("max_sym_geodesic_deg", "mean"),
                chamfer_mm=("chamfer_l2_mm", "mean"),
                p95_mm=("p95_l2_mm", "mean"),
                mlh_err=("rotation_error_mlh", "mean"),
                rep_err=("rotation_error", "mean"),
            )
            .sort_values("chamfer_mm", ascending=False)
        )
        print("\n  Per-object symmetry declarations (sorted by mean Chamfer L2 mm):")
        print(by_obj.to_string(float_format=lambda x: f"{x:6.2f}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--experiment",
        type=str,
        help="Hydra experiment name (e.g. base_config_10distinctobj_surf_agent).",
    )
    src.add_argument(
        "--detailed-logs",
        type=Path,
        help="Path to detailed_run_stats.json or detailed_run_stats/ directory.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help="Path to model.pt (or its directory); required with --detailed-logs.",
    )
    parser.add_argument(
        "--compare-control",
        action="store_true",
        help="With --experiment, also evaluate no_absent_attended_percept/<experiment>.",
    )
    parser.add_argument(
        "--episodes",
        type=str,
        default=None,
        help="Episode selection for --experiment (e.g. '0:20', '0,5,10', 'all').",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Parallel worker count for --experiment mode. Defaults to 8.",
    )
    parser.add_argument(
        "--lm-id",
        type=str,
        default="LM_0",
        help="Learning module ID for --detailed-logs mode. Defaults to LM_0.",
    )
    parser.add_argument(
        "--input-channel",
        type=str,
        default="patch",
        help="Input channel in graph_memory. Defaults to 'patch'.",
    )
    parser.add_argument(
        "--center-mode",
        choices=["origin", "centroid"],
        default="origin",
        help="Point-cloud pivot before rotating ('origin' = target position, "
        "'centroid' = point-cloud mean). Defaults to 'origin'.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to save per-episode Chamfer results as CSV.",
    )
    args = parser.parse_args()

    if args.detailed_logs is not None:
        if args.model_path is None:
            parser.error("--model-path is required when using --detailed-logs.")
        df = evaluate_from_detailed_logs(
            detailed_path=args.detailed_logs,
            model_path=args.model_path,
            lm_id=args.lm_id,
            input_channel=args.input_channel,
            center_mode=args.center_mode,
        )
    else:
        df = evaluate_from_experiment(
            experiment_name=args.experiment,
            compare_control=args.compare_control,
            episodes_spec=args.episodes,
            num_workers=args.num_workers,
            input_channel=args.input_channel,
            center_mode=args.center_mode,
        )

    print_summary(df)
    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output_csv, index=False)
        print(f"\nSaved per-episode results to {args.output_csv}")


if __name__ == "__main__":
    main()
