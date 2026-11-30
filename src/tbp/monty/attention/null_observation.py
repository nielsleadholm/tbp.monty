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
from typing import Protocol

import numpy as np

from tbp.monty.attention.telemetry import AttentionSystemTelemetry
from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import Message, NullMessage


class NullObservationPolicy(Protocol):
    def __call__(
        self,
        voxel_grid: VoxelGrid,
        percepts: Sequence[Message | None],
        telemetry: AttentionSystemTelemetry | None = None,
    ) -> list[Message | None] | None: ...


class NoopNullObservationPolicy(NullObservationPolicy):
    """Never emit null observations."""

    def __call__(
        self,
        voxel_grid: VoxelGrid,  # noqa: ARG002
        percepts: Sequence[Message | None],  # noqa: ARG002
        telemetry: AttentionSystemTelemetry | None = None,  # noqa: ARG002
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
        - Clears the ``top_down`` tag on all evaluated top-down voxels regardless
          of hit or miss so each expectation is evaluated once.
        - On a hit, returns ``None`` so normal percept processing proceeds.
        - On a miss, returns a list aligned with ``percepts`` where every SM
          percept is replaced by a :class:`NullMessage` located at the center of
          the highest-weight top-down voxel (preserving each SM percept's
          ``sender_id``), while ``None`` slots (e.g. view-finder SMs) are
          preserved so ``sm_to_lm_matrix`` indexing stays intact.
    """

    def __call__(
        self,
        voxel_grid: VoxelGrid,
        percepts: Sequence[Message | None],
        telemetry: AttentionSystemTelemetry | None = None,
    ) -> list[Message | None] | None:
        td = voxel_grid.top_down_voxels()
        if td.empty:
            return None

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

        target = td["weight"].idxmax()
        weight = float(td.loc[target, "weight"])
        center = voxel_grid.voxel_centers([target])[0]

        if telemetry is not None:
            telemetry.null_observation(
                {
                    "voxel": target,
                    "center": center,
                    "weight": weight,
                    "hit": hit,
                    "num_top_down_voxels": len(td),
                }
            )

        voxel_grid.clear_top_down(td.index)

        if hit:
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
