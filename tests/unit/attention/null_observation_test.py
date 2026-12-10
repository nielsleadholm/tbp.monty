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

import numpy as np
import numpy.testing as nptest
from hypothesis import given

from tbp.monty.attention.null_observation import (
    NoopNullObservationPolicy,
    TopDownNullObservationPolicy,
)
from tbp.monty.attention.telemetry import DefaultAttentionSystemTelemetry
from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import Message, NullMessage
from tbp.monty.geometry import SurfacePoseVectors
from tests.unit.attention import strategies


def _sm_percept(
    location: np.ndarray,
    *,
    process_features_in_lm: bool = True,
    on_object: bool = True,
    patch_on_object: bool | None = None,
    patch_min_depth: float | None = None,
    sender_id: str = "patch",
) -> Message:
    if patch_on_object is None:
        patch_on_object = on_object
    return Message(
        location=location,
        morphological_features={
            "pose_vectors": SurfacePoseVectors(np.eye(3)),
            "pose_fully_defined": True,
            "center_on_object": float(on_object),
            "patch_on_object": float(patch_on_object),
        },
        non_morphological_features={},
        confidence=1.0,
        pass_message=True,
        sender_id=sender_id,
        sender_type="SM",
        process_features_in_lm=process_features_in_lm,
        patch_min_depth=patch_min_depth,
    )


class NoopNullObservationPolicyTest(unittest.TestCase):
    def test_always_returns_none(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        percepts = [_sm_percept(np.array([1.0, 1.0, 1.0]))]
        self.assertIsNone(NoopNullObservationPolicy()(grid, percepts))
        # Does not consume top-down tag.
        self.assertFalse(grid.top_down_voxels().empty)


class TopDownNullObservationPolicyTest(unittest.TestCase):
    def test_no_top_down_voxels_returns_none(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([False]),
        )
        percepts = [_sm_percept(np.array([1.0, 1.0, 1.0]))]
        self.assertIsNone(TopDownNullObservationPolicy()(grid, percepts))

    def test_inhibited_top_down_voxel_returns_none(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0), (1, 0, 0)],
            weights=np.array([-1.0, 0.0]),
            top_down=np.array([True, True]),
        )
        percepts = [_sm_percept(np.array([1.0, 1.0, 1.0]))]
        self.assertIsNone(TopDownNullObservationPolicy()(grid, percepts))

    def test_hit_in_top_down_voxel_returns_none_and_consumes_tag(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [_sm_percept(np.array([0.005, 0.005, 0.005]))]

        result = TopDownNullObservationPolicy()(grid, percepts, telemetry=telemetry)

        self.assertIsNone(result)
        self.assertTrue(grid.top_down_voxels().empty)
        # Weight is preserved for goal filtering.
        nptest.assert_array_equal(grid.weights(), np.array([1.0]))
        events = telemetry.state_dict()["null_observations"]
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["hit"])

    def test_miss_emits_null_message_per_sm_at_max_weight_top_down_center(
        self,
    ) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0), (2, 3, 4), (5, 5, 5)],
            weights=np.array([0.4, 0.9, 1.0]),
            top_down=np.array([True, True, False]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        # Percept lands in the bottom-up voxel (5, 5, 5), NOT in any top-down voxel!
        percepts = [
            _sm_percept(np.array([0.055, 0.055, 0.055]), sender_id="patch_0"),
            _sm_percept(
                np.array([0.055, 0.055, 0.055]),
                process_features_in_lm=False,
                sender_id="patch_1",
            ),
        ]

        result = TopDownNullObservationPolicy()(grid, percepts, telemetry=telemetry)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(len(result), 2)
        expected_center = np.array([0.025, 0.035, 0.045])
        for msg, expected_sender in zip(result, ["patch_0", "patch_1"], strict=True):
            self.assertIsInstance(msg, NullMessage)
            self.assertTrue(msg.is_null())
            self.assertEqual(msg.sender_id, expected_sender)
            nptest.assert_allclose(msg.location, expected_center)
            self.assertEqual(msg.info["voxel"], (2, 3, 4))
            self.assertAlmostEqual(msg.info["weight"], 0.9)
            self.assertAlmostEqual(msg.info["voxel_size"], 0.01)
            self.assertEqual(msg.info["source"], "attention")

        # Top-down tags are consumed after evaluation.
        self.assertTrue(grid.top_down_voxels().empty)
        events = telemetry.state_dict()["null_observations"]
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]["hit"])

    def test_off_object_percept_inside_top_down_voxel_is_still_a_miss(
        self,
    ) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        percepts = [
            _sm_percept(
                np.array([0.005, 0.005, 0.005]),
                process_features_in_lm=False,
                on_object=False,
                sender_id="patch",
            )
        ]
        result = TopDownNullObservationPolicy()(grid, percepts)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0].is_null())

    def test_on_object_percept_with_delta_filtered_features_is_a_hit(
        self,
    ) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        # Simulates FeatureChangeFilter (delta_thresholds) setting
        # process_features_in_lm=False on a valid on-object landing.
        percepts = [
            _sm_percept(
                np.array([0.005, 0.005, 0.005]),
                process_features_in_lm=False,
                on_object=True,
                sender_id="patch",
            )
        ]
        result = TopDownNullObservationPolicy()(grid, percepts, telemetry=telemetry)
        self.assertIsNone(result)
        self.assertTrue(grid.top_down_voxels().empty)
        events = telemetry.state_dict()["null_observations"]
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["hit"])

    @given(
        voxel_size=strategies.voxel_sizes,
        voxels=strategies.unique_voxels(min_voxels=2),
    )
    def test_property_miss_always_uses_highest_weight_top_down_voxel_center(
        self,
        voxel_size: float,
        voxels: list[tuple[int, int, int]],
    ) -> None:
        # Mark first voxel top-down with higher weight, second with lower weight.
        weights = np.linspace(0.2, 1.0, len(voxels))
        top_down = np.zeros(len(voxels), dtype=bool)
        top_down[-1] = True
        top_down[0] = True
        grid = VoxelGrid(
            voxel_size=voxel_size,
            voxels=voxels,
            weights=weights,
            top_down=top_down,
        )
        # Put percept far away outside all voxels.
        far_coord = (strategies.MAX_VOXEL_COORDINATE + 50) * voxel_size
        percepts = [_sm_percept(np.array([far_coord, far_coord, far_coord]))]

        result = TopDownNullObservationPolicy()(grid, percepts)

        assert result is not None
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0].is_null())
        expected_center = (np.array(voxels[-1], dtype=np.float64) + 0.5) * voxel_size
        nptest.assert_allclose(result[0].location, expected_center)
        self.assertTrue(grid.top_down_voxels().empty)

    def test_occluded_foreground_percept_suppresses_null_and_clears_tag(self) -> None:
        # Target voxel (0, 0, 10) has center at (0.0025, 0.0025, 0.0525).
        # Camera at (0.0025, 0.0025, 0.0) looks along +z toward the target (d=52.5mm).
        # Foreground surface hits at z=0.030 (22.5mm in front of target, perp=0mm).
        grid = VoxelGrid(
            voxel_size=0.005,
            voxels=[(0, 0, 10)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [_sm_percept(np.array([0.0025, 0.0025, 0.030]), sender_id="patch")]
        sensor_positions = {"patch": np.array([0.0025, 0.0025, 0.0])}

        result = TopDownNullObservationPolicy()(
            grid, percepts, telemetry=telemetry, sensor_positions=sensor_positions
        )

        self.assertIsNone(result)
        self.assertTrue(grid.top_down_voxels().empty)
        events = telemetry.state_dict()["null_observations"]
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]["hit"])
        self.assertTrue(events[0]["occluded"])

    def test_background_percept_behind_goal_still_emits_null(self) -> None:
        # Target center at z=0.0525; camera at z=0.0; ray passes through empty
        # target voxel and hits a surface behind it at z=0.080 -> genuine null!
        grid = VoxelGrid(
            voxel_size=0.005,
            voxels=[(0, 0, 10)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [_sm_percept(np.array([0.0025, 0.0025, 0.080]), sender_id="patch")]
        sensor_positions = {"patch": np.array([0.0025, 0.0025, 0.0])}

        result = TopDownNullObservationPolicy()(
            grid, percepts, telemetry=telemetry, sensor_positions=sensor_positions
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result[0].is_null())
        events = telemetry.state_dict()["null_observations"]
        self.assertFalse(events[0]["hit"])
        self.assertFalse(events[0]["occluded"])

    def test_lateral_foreground_percept_outside_corridor_still_emits_null(
        self,
    ) -> None:
        # Peripheral SM hits closer in z (z=0.030), but 30 mm off-axis (> 1.5*5mm).
        # Does NOT occlude line of sight to the target -> still a genuine null!
        grid = VoxelGrid(
            voxel_size=0.005,
            voxels=[(0, 0, 10)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [
            _sm_percept(
                np.array([0.0025, 0.0025, 0.0525]),
                on_object=False,
                process_features_in_lm=False,
                sender_id="patch",
            ),
            _sm_percept(
                np.array([0.0325, 0.0025, 0.030]),
                on_object=True,
                sender_id="patch_periph_0",
            ),
        ]
        cam = np.array([0.0025, 0.0025, 0.0])
        sensor_positions = {"patch": cam, "patch_periph_0": cam}

        result = TopDownNullObservationPolicy()(
            grid, percepts, telemetry=telemetry, sensor_positions=sensor_positions
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(all(m.is_null() for m in result))
        events = telemetry.state_dict()["null_observations"]
        self.assertFalse(events[0]["hit"])
        self.assertFalse(events[0]["occluded"])

    def test_off_object_percept_in_front_of_goal_is_not_occlusion(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.005,
            voxels=[(0, 0, 10)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        percepts = [
            _sm_percept(
                np.array([0.0025, 0.0025, 0.030]),
                on_object=False,
                process_features_in_lm=False,
                sender_id="patch",
            )
        ]
        sensor_positions = {"patch": np.array([0.0025, 0.0025, 0.0])}

        result = TopDownNullObservationPolicy()(
            grid, percepts, sensor_positions=sensor_positions
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result[0].is_null())

    def test_patch_on_object_edge_graze_suppresses_null_and_clears_tag(self) -> None:
        # Center pixel missed the object (center_on_object=False, far void loc),
        # but object elements are still visible in the patch (patch_on_object=True).
        grid = VoxelGrid(
            voxel_size=0.005,
            voxels=[(0, 0, 10)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [
            _sm_percept(
                np.array([0.0, 0.0, 800.0]),
                process_features_in_lm=False,
                on_object=False,
                patch_on_object=True,
                sender_id="patch",
            )
        ]

        result = TopDownNullObservationPolicy()(grid, percepts, telemetry=telemetry)

        self.assertIsNone(result)
        self.assertTrue(grid.top_down_voxels().empty)
        events = telemetry.state_dict()["null_observations"]
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]["hit"])
        self.assertTrue(events[0]["patch_hit"])
        self.assertFalse(events[0]["occluded"])

    def test_patch_on_object_far_behind_goal_still_emits_null(self) -> None:
        # Target voxel (0, 0, 10) center at z=0.0525; camera at z=0 -> d_goal=52.5mm.
        # Patch sees surface far behind goal (patch_min_depth=135mm > 52.5 + 7.5mm) ->
        # NOT a patch hit -> emits NullMessage!
        grid = VoxelGrid(
            voxel_size=0.005,
            voxels=[(0, 0, 10)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [
            _sm_percept(
                np.array([0.0025, 0.0025, 800.0]),
                process_features_in_lm=False,
                on_object=False,
                patch_on_object=True,
                patch_min_depth=0.135,
                sender_id="patch",
            )
        ]
        sensor_positions = {"patch": np.array([0.0025, 0.0025, 0.0])}

        result = TopDownNullObservationPolicy()(
            grid, percepts, telemetry=telemetry, sensor_positions=sensor_positions
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result[0].is_null())
        events = telemetry.state_dict()["null_observations"]
        self.assertFalse(events[0]["hit"])
        self.assertFalse(events[0]["patch_hit"])
        self.assertFalse(events[0]["occluded"])

    def test_patch_on_object_at_goal_depth_suppresses_null(self) -> None:
        # Same setup (d_goal=52.5mm), but patch sees surface edge at 55mm
        # (<= 52.5 + 7.5mm) -> patch_hit=True -> suppresses NullMessage.
        grid = VoxelGrid(
            voxel_size=0.005,
            voxels=[(0, 0, 10)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [
            _sm_percept(
                np.array([0.0025, 0.0025, 800.0]),
                process_features_in_lm=False,
                on_object=False,
                patch_on_object=True,
                patch_min_depth=0.055,
                sender_id="patch",
            )
        ]
        sensor_positions = {"patch": np.array([0.0025, 0.0025, 0.0])}

        result = TopDownNullObservationPolicy()(
            grid, percepts, telemetry=telemetry, sensor_positions=sensor_positions
        )

        self.assertIsNone(result)
        events = telemetry.state_dict()["null_observations"]
        self.assertTrue(events[0]["patch_hit"])
