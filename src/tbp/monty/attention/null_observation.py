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
from typing import Protocol

import numpy as np
import numpy.typing as npt

from tbp.monty.attention.telemetry import AttentionSystemTelemetry
from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import Message, NullMessage


class NullObservationPolicy(Protocol):
    def __call__(
        self,
        voxel_grid: VoxelGrid,
        percepts: Sequence[Message | None],
        telemetry: AttentionSystemTelemetry | None = None,
        sensor_positions: Mapping[str, npt.NDArray[np.float64]] | None = None,
    ) -> list[Message | None] | None: ...


class NoopNullObservationPolicy(NullObservationPolicy):
    """Never emit null observations."""

    def __call__(
        self,
        voxel_grid: VoxelGrid,  # noqa: ARG002
        percepts: Sequence[Message | None],  # noqa: ARG002
        telemetry: AttentionSystemTelemetry | None = None,  # noqa: ARG002
        sensor_positions: Mapping[str, npt.NDArray[np.float64]] | None = None,  # noqa: ARG002
    ) -> list[Message | None] | None:
        return None


class TopDownNullObservationPolicy(NullObservationPolicy):
    """Emit NullMessages when no on-object percept lands in a top-down voxel.

    Rules:
        - Only positively weighted voxels tagged ``top_down`` represent live
          expectations. If there are none, returns ``None`` (no null emitted).
        - Checks whether any on-object SM percept (``is_from_sm()`` and
          ``get_on_object()`` and ``location is not None``) lands in an active
          top-down voxel (exact voxel membership). Using ``get_on_object()``
          rather than ``process_features_in_lm`` ensures that an on-object
          observation withheld by a sensor module's ``FeatureChangeFilter``
          (``delta_thresholds``) is still recognized as a surface hit.
        - If no percept hits a top-down voxel, checks whether an on-object
          percept occludes the line of sight between its sensor and the
          highest-weight top-down voxel (strictly in front of the voxel within
          the 3x3x3 viewing corridor). An occluded goal yields no evidence of
          empty space, so no ``NullMessage`` is emitted and the foreground
          percept is processed normally.
        - Clears the ``top_down`` tag on all evaluated top-down voxels regardless
          of hit, occlusion, or miss so each expectation is evaluated once.
        - On a hit or occlusion, returns ``None`` so normal percept processing
          proceeds.
        - On a miss, returns a list aligned with ``percepts`` where every SM
          percept is replaced by a :class:`NullMessage` located at the center of
          the highest-weight top-down voxel (preserving each SM percept's
          ``sender_id``), while ``None`` slots (e.g. view-finder SMs) are
          preserved so ``sm_to_lm_matrix`` indexing stays intact.
    """

    @staticmethod
    def _is_occluded(
        target_center: npt.NDArray[np.float64],
        voxel_size: float,
        on_object_percepts: Sequence[Message],
        sensor_positions: Mapping[str, npt.NDArray[np.float64]] | None,
    ) -> bool:
        """Return True if an on-object percept blocks line of sight to target_center.

        A foreground surface occludes the attended voxel when an on-object
        percept lies strictly between its sensor and ``target_center``
        (``0 < z_obs < d_goal - voxel_size``) and within ``1.5 * voxel_size``
        perpendicularly of the sensor-to-target ray (the viewing corridor of
        the 3x3x3 top-down attention cube).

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
    ) -> list[Message | None] | None:
        td = voxel_grid.top_down_voxels()
        if td.empty:
            return None

        center_on_object_percepts = [
            p
            for p in percepts
            if p is not None
            and p.is_from_sm()
            and p.get_center_on_object()
            and p.location is not None
        ]

        if center_on_object_percepts:
            points = np.array(
                [p.location for p in center_on_object_percepts], dtype=np.float64
            )
            hit = bool(voxel_grid.top_down_at_points(points).any())
        else:
            hit = False

        # If a sensor's center pixel missed (so its 3D location is void/clipped)
        # but object elements are still visible somewhere in its patch FOV, do
        # not treat the observation as empty space (e.g. edge-grazing on thin
        # objects).
        patch_hit = (not hit) and any(
            p is not None
            and p.is_from_sm()
            and not p.get_center_on_object()
            and p.get_patch_on_object()
            for p in percepts
        )

        target = td["weight"].idxmax()
        weight = float(td.loc[target, "weight"])
        center = voxel_grid.voxel_centers([target])[0]
        occluded = (not hit) and (not patch_hit) and self._is_occluded(
            target_center=center,
            voxel_size=voxel_grid.voxel_size,
            on_object_percepts=center_on_object_percepts,
            sensor_positions=sensor_positions,
        )

        if telemetry is not None:
            telemetry.null_observation(
                {
                    "voxel": target,
                    "center": center,
                    "weight": weight,
                    "hit": hit,
                    "patch_hit": patch_hit,
                    "occluded": occluded,
                    "num_top_down_voxels": len(td),
                }
            )

        voxel_grid.clear_top_down(td.index)

        if hit or patch_hit or occluded:
            return None

        return [
            NullMessage(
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
