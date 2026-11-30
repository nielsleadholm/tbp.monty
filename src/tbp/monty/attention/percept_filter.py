# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import Message


class PerceptFilter(Protocol):
    def __call__(
        self, voxel_grid: VoxelGrid, percepts: Sequence[Message | None]
    ) -> list[Message | None]: ...


class NoopPerceptFilter(PerceptFilter):
    """Pass every percept through unchanged."""

    def __call__(
        self,
        voxel_grid: VoxelGrid,  # noqa: ARG002
        percepts: Sequence[Message | None],
    ) -> list[Message | None]:
        """Return the percepts unchanged.

        Args:
            voxel_grid: Unused.
            percepts: The percepts to (not) filter.

        Returns:
            The percepts, unfiltered.
        """
        return list(percepts)


class HardPerceptFilter(PerceptFilter):
    """Downgrade feature-carrying SM percepts outside positively weighted voxels.

    Rules (mirroring :class:`HardGoalFilter`):
        - If the attention grid is empty, let all percepts through unchanged.
        - Percepts that are ``None``, not from a sensor module, have no location,
          or are already location-only (``process_features_in_lm=False``) are left
          untouched.
        - If all voxels in the grid are inhibited (negative-weighted), allow
          percepts that do not land in negative voxels to keep their features.
        - Otherwise, any feature-carrying SM percept whose location is outside a
          positively weighted voxel is downgraded to a shallow copy with
          ``process_features_in_lm=False``.
    """

    def __call__(
        self, voxel_grid: VoxelGrid, percepts: Sequence[Message | None]
    ) -> list[Message | None]:
        """Filter percepts against the voxel grid.

        Args:
            voxel_grid: The current voxel grid.
            percepts: The percepts to filter.

        Returns:
            List of percepts in the same order, with filtered-out SM percepts
            downgraded to location-only copies.
        """
        if len(voxel_grid) == 0 or len(percepts) == 0:
            return list(percepts)

        candidate_indices = [
            i
            for i, p in enumerate(percepts)
            if p is not None
            and p.is_from_sm()
            and p.process_features_in_lm
            and p.location is not None
        ]
        if not candidate_indices:
            return list(percepts)

        points = np.array(
            [percepts[i].location for i in candidate_indices],  # type: ignore[union-attr]
            dtype=np.float64,
        )
        voxel_weights = voxel_grid.weights_at_points(points, fill_value=np.nan)
        all_inhibited = bool((voxel_grid.weights() < 0).all())

        result: list[Message | None] = list(percepts)
        for idx, voxel_weight in zip(candidate_indices, voxel_weights, strict=True):
            keep = bool(
                voxel_weight > 0 or (all_inhibited and np.isnan(voxel_weight))
            )
            if not keep:
                downgraded = copy.copy(result[idx])
                assert downgraded is not None
                downgraded.process_features_in_lm = False
                result[idx] = downgraded

        return result
