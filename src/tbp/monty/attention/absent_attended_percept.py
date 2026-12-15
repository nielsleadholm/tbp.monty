# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from tbp.monty.attention.telemetry import AttentionSystemTelemetry
from tbp.monty.attention.voxel_grid import Voxel, VoxelGrid
from tbp.monty.cmp import AbsentAttendedPercept, Message


@dataclass(frozen=True)
class DepthObservation:
    """3D surface points observed across a sensor's full receptive field.

    Passed from depth-observing sensor modules (such as ``DepthAttentionSM``)
    to the attention system so it can evaluate top-down expectations (whether
    anything is visible in the attended region and whether the region is
    occluded) without requiring CMP ``Message`` payloads.

    Attributes:
        sensor_module_id: Identifier of the originating sensor module.
        points_3d: ``(N, 3)`` float64 array of 3D world-frame coordinates for
            all valid on-object pixels in the sensor's receptive field.
        sensor_position: ``(3,)`` float64 array of the sensor's 3D world-frame
            position.
    """

    sensor_module_id: str
    points_3d: npt.NDArray[np.float64]
    sensor_position: npt.NDArray[np.float64]


class AbsentAttendedPerceptPolicy(Protocol):
    def __call__(
        self,
        voxel_grid: VoxelGrid,
        percepts: Sequence[Message | None],
        telemetry: AttentionSystemTelemetry | None = None,
        sensor_positions: Mapping[str, npt.NDArray[np.float64]] | None = None,
        depth_observations: Sequence[DepthObservation] | None = None,
    ) -> list[Message | None] | None: ...


class NoopAbsentAttendedPerceptPolicy(AbsentAttendedPerceptPolicy):
    """Never emit absent attended percepts."""

    def __call__(
        self,
        voxel_grid: VoxelGrid,  # noqa: ARG002
        percepts: Sequence[Message | None],  # noqa: ARG002
        telemetry: AttentionSystemTelemetry | None = None,  # noqa: ARG002
        sensor_positions: Mapping[str, npt.NDArray[np.float64]] | None = None,  # noqa: ARG002
        depth_observations: Sequence[DepthObservation] | None = None,  # noqa: ARG002
    ) -> list[Message | None] | None:
        return None


class TopDownAbsentAttendedPerceptPolicy(AbsentAttendedPerceptPolicy):
    """Emit AbsentAttendedPercepts when no surface is visible in a top-down voxel.

    Rules:
        - Only positively weighted voxels tagged ``top_down`` represent live
          expectations. If there are none, returns ``None`` (no absent attended
          percept emitted).
        - When ``depth_observations`` are provided (from a wide receptive-field
          depth sensor module such as ``DepthAttentionSM``), evaluates both
          visibility and occlusion directly over the full 3D point cloud of
          observed on-object pixels:
            1. **Visibility (hit)**: True if any observed 3D point lands inside
               an active top-down voxel.
            2. **Occlusion**: If not hit, True if any observed 3D point lies
               strictly between its sensor and the attended top-down voxel box
               along a camera ray entering that box. An occluded goal yields no
               evidence of empty space, so no ``AbsentAttendedPercept`` is
               emitted.
        - When ``depth_observations`` are not provided, falls back to checking
          on-object CMP SM percepts (``is_from_sm()``, ``get_on_object()``,
          ``location is not None``) for voxel membership and viewing-corridor
          occlusion using ``sensor_positions``.
        - Clears the ``top_down`` tag on all evaluated top-down voxels
          regardless of hit, occlusion, or miss so each expectation is
          evaluated once.
        - On a hit or occlusion, returns ``None`` so normal percept processing
          proceeds.
        - On a miss, returns a list aligned with ``percepts`` where every SM
          percept is replaced by an :class:`AbsentAttendedPercept` located at
          the center of the highest-weight top-down voxel (preserving each SM
          percept's ``sender_id``), while ``None`` slots (e.g. view-finder or
          non-CMP attention SMs) are preserved so ``sm_to_lm_matrix`` indexing
          stays intact.
    """

    @staticmethod
    def _local_attention_box(
        td_voxels: pd.DataFrame,
        target: Voxel,
        voxel_size: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the world-space AABB [box_min, box_max] around the target voxel.

        Includes all active top-down voxels within Chebyshev distance 1 of
        ``target`` (so a single top-down voxel gives its exact 1x1x1 box and a
        3x3x3 Gaussian-like cube gives its exact 3x3x3 box, without spanning
        unrelated disjoint top-down goals).

        Returns:
            Tuple ``(box_min, box_max)`` of shape ``(3,)`` float64 arrays.
        """
        coords = td_voxels.index.to_frame(index=False).to_numpy(dtype=np.int64)
        target_arr = np.asarray(target, dtype=np.int64)
        local_mask = np.max(np.abs(coords - target_arr), axis=1) <= 1
        local_coords = coords[local_mask]
        box_min = local_coords.min(axis=0).astype(np.float64) * voxel_size
        box_max = (local_coords.max(axis=0).astype(np.float64) + 1.0) * voxel_size
        return box_min, box_max

    @staticmethod
    def _ray_intersects_box_behind_points(
        origin: npt.NDArray[np.float64],
        points: npt.NDArray[np.float64],
        box_min: npt.NDArray[np.float64],
        box_max: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.bool_]:
        """Return mask of points whose ray from origin enters the box at t > 1.

        For each observed 3D point ``P``, the camera ray is
        ``R(t) = origin + t * (P - origin)`` (``t = 0`` at sensor, ``t = 1`` at
        ``P``). ``P`` strictly occludes ``[box_min, box_max]`` iff the ray
        intersects the box strictly behind ``P``, i.e. ``1.0 < t_enter <= t_exit``.

        Returns:
            Boolean mask of shape ``(N,)`` indicating which points occlude the box.
        """
        if len(points) == 0:
            return np.empty(0, dtype=bool)
        d = points - origin  # (N, 3)
        t_enter = np.full(len(points), -np.inf, dtype=np.float64)
        t_exit = np.full(len(points), np.inf, dtype=np.float64)
        valid = np.ones(len(points), dtype=bool)
        for axis in range(3):
            da = d[:, axis]
            parallel = np.abs(da) < 1e-12
            outside_slab = parallel & (
                (origin[axis] < box_min[axis]) | (origin[axis] > box_max[axis])
            )
            valid &= ~outside_slab
            safe_da = np.where(parallel, 1.0, da)
            t0 = (box_min[axis] - origin[axis]) / safe_da
            t1 = (box_max[axis] - origin[axis]) / safe_da
            t_min = np.where(parallel, -np.inf, np.minimum(t0, t1))
            t_max = np.where(parallel, np.inf, np.maximum(t0, t1))
            t_enter = np.maximum(t_enter, t_min)
            t_exit = np.minimum(t_exit, t_max)
        return valid & (t_enter <= t_exit) & (t_enter > 1.0)

    @classmethod
    def _is_occluded_by_depth(
        cls,
        td_voxels: pd.DataFrame,
        target: Voxel,
        voxel_size: float,
        depth_observations: Sequence[DepthObservation],
    ) -> bool:
        """Return True if any depth point occludes the attended voxel box.

        Returns:
            True if a foreground surface blocks line of sight into the attended
            top-down box from any depth observation's sensor position.
        """
        box_min, box_max = cls._local_attention_box(td_voxels, target, voxel_size)
        for obs in depth_observations:
            if len(obs.points_3d) == 0:
                continue
            origin = np.asarray(obs.sensor_position, dtype=np.float64)
            points = np.asarray(obs.points_3d, dtype=np.float64)
            if cls._ray_intersects_box_behind_points(
                origin=origin,
                points=points,
                box_min=box_min,
                box_max=box_max,
            ).any():
                return True
        return False

    @staticmethod
    def _is_occluded_by_percepts(
        target_center: npt.NDArray[np.float64],
        voxel_size: float,
        on_object_percepts: Sequence[Message],
        sensor_positions: Mapping[str, npt.NDArray[np.float64]] | None,
    ) -> bool:
        """Fallback occlusion check using CMP on-object percept locations.

        A foreground surface occludes the attended voxel when an on-object
        percept lies strictly between its sensor and ``target_center``
        (``0 < z_obs < d_goal - voxel_size``) and within ``1.5 * voxel_size``
        perpendicularly of the sensor-to-target ray.

        Returns:
            True if the target voxel is occluded by a foreground surface.
        """
        if not sensor_positions or not on_object_percepts:
            return False

        corridor_radius = 1.5 * voxel_size
        for percept in on_object_percepts:
            cam_pos = sensor_positions.get(percept.sender_id)
            if cam_pos is None or percept.location is None:
                continue
            cam = np.asarray(cam_pos, dtype=np.float64)
            obs = np.asarray(percept.location, dtype=np.float64)
            to_goal = target_center - cam
            d_goal = float(np.linalg.norm(to_goal))
            if d_goal <= voxel_size:
                continue
            ray_dir = to_goal / d_goal
            to_obs = obs - cam
            z_obs = float(np.dot(to_obs, ray_dir))
            if not (0.0 < z_obs < d_goal - voxel_size):
                continue
            perp_dist = float(np.linalg.norm(to_obs - z_obs * ray_dir))
            if perp_dist <= corridor_radius:
                return True
        return False

    def __call__(
        self,
        voxel_grid: VoxelGrid,
        percepts: Sequence[Message | None],
        telemetry: AttentionSystemTelemetry | None = None,
        sensor_positions: Mapping[str, npt.NDArray[np.float64]] | None = None,
        depth_observations: Sequence[DepthObservation] | None = None,
    ) -> list[Message | None] | None:
        td = voxel_grid.top_down_voxels()
        if td.empty:
            return None

        target = td["weight"].idxmax()
        weight = float(td.loc[target, "weight"])
        center = voxel_grid.voxel_centers([target])[0]

        if depth_observations:
            hit = any(
                len(obs.points_3d) > 0
                and bool(voxel_grid.top_down_at_points(obs.points_3d).any())
                for obs in depth_observations
            )
            occluded = (not hit) and self._is_occluded_by_depth(
                td_voxels=td,
                target=target,
                voxel_size=voxel_grid.voxel_size,
                depth_observations=depth_observations,
            )
        else:
            on_object_percepts = [
                p
                for p in percepts
                if p is not None
                and p.is_from_sm()
                and p.get_on_object()
                and p.location is not None
            ]
            if on_object_percepts:
                points = np.array(
                    [p.location for p in on_object_percepts], dtype=np.float64
                )
                hit = bool(voxel_grid.top_down_at_points(points).any())
            else:
                hit = False
            occluded = (not hit) and self._is_occluded_by_percepts(
                target_center=center,
                voxel_size=voxel_grid.voxel_size,
                on_object_percepts=on_object_percepts,
                sensor_positions=sensor_positions,
            )

        if telemetry is not None:
            telemetry.absent_attended_percept(
                {
                    "voxel": target,
                    "center": center,
                    "weight": weight,
                    "hit": hit,
                    "occluded": occluded,
                    "num_top_down_voxels": len(td),
                }
            )

        voxel_grid.clear_top_down(td.index)

        if hit or occluded:
            return None

        return [
            AbsentAttendedPercept(
                location=center,
                sender_id=p.sender_id,
                info={
                    "voxel": target,
                    "weight": weight,
                    "voxel_size": voxel_grid.voxel_size,
                    "source": "attention",
                },
            )
            if p is not None and p.is_from_sm()
            else p
            for p in percepts
        ]
