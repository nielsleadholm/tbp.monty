# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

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
        depth_observations: Sequence[DepthObservation] | None = None,
    ) -> list[Message | None] | None: ...


class NoopAbsentAttendedPerceptPolicy(AbsentAttendedPerceptPolicy):
    """Never emit absent attended percepts."""

    def __call__(
        self,
        voxel_grid: VoxelGrid,  # noqa: ARG002
        percepts: Sequence[Message | None],  # noqa: ARG002
        telemetry: AttentionSystemTelemetry | None = None,  # noqa: ARG002
        depth_observations: Sequence[DepthObservation] | None = None,  # noqa: ARG002
    ) -> list[Message | None] | None:
        return None


class TopDownAbsentAttendedPerceptPolicy(AbsentAttendedPerceptPolicy):
    """Emit AbsentAttendedPercepts when no surface is visible in a top-down voxel.

    Requires at least one :class:`DepthObservation` (e.g. from
    ``DepthAttentionSM``) whenever top-down attention voxels are active.

    Rules:
        - Only positively weighted voxels tagged ``top_down`` represent live
          expectations. If there are none, returns ``None`` (no absent attended
          percept emitted).
        - Evaluates both visibility and occlusion directly over the full 3D point
          clouds of ``depth_observations`` within the Chebyshev neighborhood
          (default radius 1, i.e. the 3x3x3 voxel cube) around active top-down
          voxels:
            1. **Visibility (hit)**: True if any observed 3D point lands within
               ``neighborhood_radius`` voxels (Chebyshev distance) of an active
               top-down voxel.
            2. **Occlusion**: If not hit, True if any observed 3D point lies
               strictly between its sensor and the attended top-down voxel box
               along a camera ray entering that box. An occluded goal yields no
               evidence of empty space, so no ``AbsentAttendedPercept`` is
               emitted.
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

    def __init__(self, neighborhood_radius: int = 1) -> None:
        """Initialize the policy.

        Args:
            neighborhood_radius: Chebyshev voxel radius around each top-down
                voxel used for hit detection and the occlusion AABB. Defaults
                to ``1`` (a 3x3x3 voxel cube, e.g. 15x15x15 mm at 5 mm voxels).

        Raises:
            ValueError: If ``neighborhood_radius`` is negative.
        """
        if neighborhood_radius < 0:
            raise ValueError(
                f"neighborhood_radius must be >= 0, got {neighborhood_radius}."
            )
        self._neighborhood_radius = neighborhood_radius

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
        target: Voxel,
        voxel_size: float,
        depth_observations: Sequence[DepthObservation],
        neighborhood_radius: int = 1,
    ) -> bool:
        """Return True if any depth point occludes the attended voxel box.

        Returns:
            True if a foreground surface blocks line of sight into the attended
            top-down box from any depth observation's sensor position.
        """
        target_arr = np.asarray(target, dtype=np.float64)
        box_min = (target_arr - neighborhood_radius) * voxel_size
        box_max = (target_arr + neighborhood_radius + 1.0) * voxel_size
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

    def __call__(
        self,
        voxel_grid: VoxelGrid,
        percepts: Sequence[Message | None],
        telemetry: AttentionSystemTelemetry | None = None,
        depth_observations: Sequence[DepthObservation] | None = None,
    ) -> list[Message | None] | None:
        td = voxel_grid.top_down_voxels()
        if td.empty:
            return None

        if not depth_observations:
            raise ValueError(
                "TopDownAbsentAttendedPerceptPolicy requires at least one "
                "DepthObservation (e.g. from DepthAttentionSM) whenever top-down "
                "attention voxels are active."
            )

        target = td["weight"].idxmax()
        weight = float(td.loc[target, "weight"])
        center = voxel_grid.voxel_centers([target])[0]

        hit = any(
            len(obs.points_3d) > 0
            and bool(
                voxel_grid.top_down_at_points(
                    obs.points_3d, neighborhood=self._neighborhood_radius
                ).any()
            )
            for obs in depth_observations
        )
        occluded = (not hit) and self._is_occluded_by_depth(
            target=target,
            voxel_size=voxel_grid.voxel_size,
            depth_observations=depth_observations,
            neighborhood_radius=self._neighborhood_radius,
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
                    "source": "attention",
                },
            )
            if p is not None and p.is_from_sm()
            else p
            for p in percepts
        ]
