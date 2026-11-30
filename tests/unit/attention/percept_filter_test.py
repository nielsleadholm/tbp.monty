# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from tbp.monty.attention.percept_filter import HardPerceptFilter, NoopPerceptFilter
from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import Message
from tbp.monty.geometry import SurfacePoseVectors
from tests.unit.attention.strategies import (
    VoxelGridAndGoals,
    all_negative_default_attention_system_weights,
    default_voxel_grid,
    voxel_grid_and_goals,
    with_negative_default_attention_system_weights,
    with_positive_default_attention_system_weights,
)


def _sm_percept(
    location: np.ndarray | None,
    *,
    process_features_in_lm: bool = True,
    sender_id: str = "patch",
    sender_type: str = "SM",
) -> Message:
    return Message(
        location=location,
        morphological_features={
            "pose_vectors": SurfacePoseVectors(np.eye(3)),
            "pose_fully_defined": True,
        },
        non_morphological_features={},
        confidence=1.0,
        pass_message=True,
        sender_id=sender_id,
        sender_type=sender_type,  # type: ignore[arg-type]
        process_features_in_lm=process_features_in_lm,
    )


class NoopPerceptFilterTest(unittest.TestCase):
    def test_returns_percepts_unchanged(self) -> None:
        percepts = [_sm_percept(np.zeros(3)), _sm_percept(np.ones(3))]
        result = NoopPerceptFilter()(MagicMock(), percepts)
        self.assertEqual(result, percepts)


class HardPerceptFilterTest(unittest.TestCase):
    @given(voxel_grid=default_voxel_grid(voxels_strategy=st.just([])))
    def test_empty_grid_passes_all_percepts_unchanged(
        self, voxel_grid: VoxelGrid
    ) -> None:
        percepts = [_sm_percept(np.array([0.5, 0.5, 0.5]))]
        result = HardPerceptFilter()(voxel_grid, percepts)
        self.assertTrue(result[0].process_features_in_lm)

    @given(
        grid_and_goals=voxel_grid_and_goals(
            weights_strategy=all_negative_default_attention_system_weights
        )
    )
    def test_out_of_grid_percepts_keep_features_when_all_voxels_inhibited(
        self, grid_and_goals: VoxelGridAndGoals
    ) -> None:
        percepts = [_sm_percept(g.location) for g in grid_and_goals.goals_out_of_grid]
        result = HardPerceptFilter()(grid_and_goals.voxel_grid, percepts)
        self.assertTrue(all(p.process_features_in_lm for p in result))

    @given(
        grid_and_goals=voxel_grid_and_goals(
            weights_strategy=with_positive_default_attention_system_weights
        )
    )
    def test_out_of_grid_percepts_downgraded_when_positive_voxels_exist(
        self, grid_and_goals: VoxelGridAndGoals
    ) -> None:
        percepts = [_sm_percept(g.location) for g in grid_and_goals.goals_out_of_grid]
        result = HardPerceptFilter()(grid_and_goals.voxel_grid, percepts)
        self.assertTrue(all(not p.process_features_in_lm for p in result))
        # Original percepts must not be mutated in place.
        self.assertTrue(all(p.process_features_in_lm for p in percepts))

    @given(
        grid_and_goals=voxel_grid_and_goals(
            weights_strategy=with_negative_default_attention_system_weights
        )
    )
    def test_percepts_in_negative_voxels_downgraded(
        self, grid_and_goals: VoxelGridAndGoals
    ) -> None:
        percepts = [
            _sm_percept(g.location)
            for g in grid_and_goals.goals_in_negative_weight_grid
        ]
        result = HardPerceptFilter()(grid_and_goals.voxel_grid, percepts)
        self.assertTrue(all(not p.process_features_in_lm for p in result))

    @given(
        grid_and_goals=voxel_grid_and_goals(
            weights_strategy=with_positive_default_attention_system_weights
        )
    )
    def test_percepts_in_positive_voxels_keep_features(
        self, grid_and_goals: VoxelGridAndGoals
    ) -> None:
        percepts = [
            _sm_percept(g.location)
            for g in grid_and_goals.goals_in_positive_weight_grid
        ]
        result = HardPerceptFilter()(grid_and_goals.voxel_grid, percepts)
        self.assertTrue(all(p.process_features_in_lm for p in result))

    def test_non_sm_unlocated_and_location_only_percepts_untouched(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
        )
        lm_msg = _sm_percept(
            np.array([1.0, 1.0, 1.0]), sender_id="LM_0", sender_type="LM"
        )
        unlocated_msg = _sm_percept(None, sender_id="patch_0")
        loc_only_msg = _sm_percept(
            np.array([0.005, 0.005, 0.005]),
            process_features_in_lm=False,
            sender_id="patch_1",
        )
        result = HardPerceptFilter()(grid, [lm_msg, unlocated_msg, loc_only_msg])
        self.assertIs(result[0], lm_msg)
        self.assertIs(result[1], unlocated_msg)
        self.assertIs(result[2], loc_only_msg)
        self.assertTrue(result[0].process_features_in_lm)
        self.assertTrue(result[1].process_features_in_lm)
        self.assertFalse(result[2].process_features_in_lm)
