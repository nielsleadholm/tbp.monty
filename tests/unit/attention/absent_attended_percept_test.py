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

from tbp.monty.attention.absent_attended_percept import (
    DepthObservation,
    NoopAbsentAttendedPerceptPolicy,
    TopDownAbsentAttendedPerceptPolicy,
)
from tbp.monty.attention.telemetry import DefaultAttentionSystemTelemetry
from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import AbsentAttendedPercept, Message
from tbp.monty.geometry import SurfacePoseVectors
from tests.unit.attention import strategies


def _sm_percept(
    location: np.ndarray,
    *,
    process_features_in_lm: bool = True,
    on_object: bool = True,
    sender_id: str = "patch",
) -> Message:
    return Message(
        location=location,
        morphological_features={
            "pose_vectors": SurfacePoseVectors(np.eye(3)),
            "pose_fully_defined": True,
            "on_object": float(on_object),
        },
        non_morphological_features={},
        confidence=1.0,
        pass_message=True,
        sender_id=sender_id,
        sender_type="SM",
        process_features_in_lm=process_features_in_lm,
    )


def _depth_obs(
    points: np.ndarray | None = None,
    *,
    sensor_position: np.ndarray | None = None,
    sensor_module_id: str = "attention_patch",
) -> list[DepthObservation]:
    pts = (
        np.empty((0, 3), dtype=np.float64)
        if points is None
        else np.asarray(points, dtype=np.float64).reshape(-1, 3)
    )
    pos = (
        np.zeros(3, dtype=np.float64)
        if sensor_position is None
        else np.asarray(sensor_position, dtype=np.float64)
    )
    return [
        DepthObservation(
            sensor_module_id=sensor_module_id,
            points_3d=pts,
            sensor_position=pos,
        )
    ]


class NoopAbsentAttendedPerceptPolicyTest(unittest.TestCase):
    def test_always_returns_none(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        percepts = [_sm_percept(np.array([1.0, 1.0, 1.0]))]
        self.assertIsNone(NoopAbsentAttendedPerceptPolicy()(grid, percepts))
        # Does not consume top-down tag.
        self.assertFalse(grid.top_down_voxels().empty)


class TopDownAbsentAttendedPerceptPolicyTest(unittest.TestCase):
    def test_negative_neighborhood_radius_raises(self) -> None:
        with self.assertRaises(ValueError):
            TopDownAbsentAttendedPerceptPolicy(neighborhood_radius=-1)

    def test_no_top_down_voxels_returns_none(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([False]),
        )
        percepts = [_sm_percept(np.array([1.0, 1.0, 1.0]))]
        self.assertIsNone(TopDownAbsentAttendedPerceptPolicy()(grid, percepts))

    def test_inhibited_top_down_voxel_returns_none(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0), (1, 0, 0)],
            weights=np.array([-1.0, 0.0]),
            top_down=np.array([True, True]),
        )
        percepts = [_sm_percept(np.array([1.0, 1.0, 1.0]))]
        self.assertIsNone(TopDownAbsentAttendedPerceptPolicy()(grid, percepts))

    def test_missing_depth_observations_raises_when_top_down_active(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        percepts = [_sm_percept(np.array([0.005, 0.005, 0.005]))]
        with self.assertRaises(ValueError):
            TopDownAbsentAttendedPerceptPolicy()(grid, percepts)
        with self.assertRaises(ValueError):
            TopDownAbsentAttendedPerceptPolicy()(
                grid, percepts, depth_observations=[]
            )

    def test_hit_in_top_down_voxel_returns_none_and_consumes_tag(self) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0)],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [_sm_percept(np.array([0.005, 0.005, 0.005]))]

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid,
            percepts,
            telemetry=telemetry,
            depth_observations=_depth_obs(np.array([[0.005, 0.005, 0.005]])),
        )

        self.assertIsNone(result)
        self.assertTrue(grid.top_down_voxels().empty)
        # Weight is preserved for goal filtering.
        nptest.assert_array_equal(grid.weights(), np.array([1.0]))
        events = telemetry.state_dict()["absent_attended_percepts"]
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["hit"])

    def test_miss_emits_absent_attended_percept_per_sm_at_max_weight_top_down_center(
        self,
    ) -> None:
        grid = VoxelGrid(
            voxel_size=0.01,
            voxels=[(0, 0, 0), (2, 3, 4), (5, 5, 5)],
            weights=np.array([0.4, 0.9, 1.0]),
            top_down=np.array([True, True, False]),
        )
        telemetry = DefaultAttentionSystemTelemetry()
        # Depth point lands in the bottom-up voxel (5, 5, 5), outside top-down
        # neighborhoods.
        percepts = [
            _sm_percept(np.array([0.055, 0.055, 0.055]), sender_id="patch_0"),
            _sm_percept(
                np.array([0.055, 0.055, 0.055]),
                process_features_in_lm=False,
                sender_id="patch_1",
            ),
            None,
        ]

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid,
            percepts,
            telemetry=telemetry,
            depth_observations=_depth_obs(
                np.array([[0.055, 0.055, 0.055]]),
                sensor_position=np.array([0.055, 0.055, 0.0]),
            ),
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(len(result), 3)
        self.assertIsNone(result[2])
        expected_center = np.array([0.025, 0.035, 0.045])
        for msg, expected_sender in zip(
            result[:2], ["patch_0", "patch_1"], strict=True
        ):
            self.assertIsInstance(msg, AbsentAttendedPercept)
            assert msg is not None
            self.assertTrue(msg.is_absent_attended_percept())
            self.assertEqual(msg.sender_id, expected_sender)
            nptest.assert_allclose(msg.location, expected_center)
            self.assertEqual(msg.info["voxel"], (2, 3, 4))
            self.assertAlmostEqual(msg.info["weight"], 0.9)
            self.assertEqual(msg.info["source"], "attention")

        # Top-down tags are consumed after evaluation.
        self.assertTrue(grid.top_down_voxels().empty)
        events = telemetry.state_dict()["absent_attended_percepts"]
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]["hit"])

    @given(
        voxel_size=strategies.voxel_sizes,
        voxels=strategies.unique_voxels(min_voxels=2),
    )
    def test_property_miss_always_uses_highest_weight_top_down_voxel_center(
        self,
        voxel_size: float,
        voxels: list[tuple[int, int, int]],
    ) -> None:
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
        far_coord = (strategies.MAX_VOXEL_COORDINATE + 50) * voxel_size
        percepts = [_sm_percept(np.array([far_coord, far_coord, far_coord]))]

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid,
            percepts,
            depth_observations=_depth_obs(),
        )

        assert result is not None
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0].is_absent_attended_percept())
        expected_center = (np.array(voxels[-1], dtype=np.float64) + 0.5) * voxel_size
        nptest.assert_allclose(result[0].location, expected_center)
        self.assertTrue(grid.top_down_voxels().empty)

    # ------------------------------------------------------------------
    # Full receptive-field DepthObservation tests (3x3x3 neighborhood)
    # ------------------------------------------------------------------

    @staticmethod
    def _single_td_grid(
        voxel: tuple[int, int, int] = (0, 0, 10), voxel_size: float = 0.005
    ) -> VoxelGrid:
        return VoxelGrid(
            voxel_size=voxel_size,
            voxels=[voxel],
            weights=np.array([1.0]),
            top_down=np.array([True]),
        )

    def test_depth_observation_hit_in_neighbor_voxel_suppresses_absent_percept(
        self,
    ) -> None:
        # Top-down voxel (0, 0, 10): [0, 5mm] x [0, 5mm] x [50, 55mm].
        # Neighbor voxel (1, 0, 10) spans x in [0.005, 0.010] (Chebyshev dist 1).
        grid = self._single_td_grid((0, 0, 10))
        telemetry = DefaultAttentionSystemTelemetry()
        # Primary patch missed the object (off-object), but attention_patch sees a
        # surface pixel inside neighbor voxel (1, 0, 10).
        percepts = [
            _sm_percept(
                np.array([0.0025, 0.0025, 800.0]),
                process_features_in_lm=False,
                on_object=False,
                sender_id="patch",
            ),
            None,  # view_finder
            None,  # attention_patch
        ]
        depth_obs = _depth_obs(
            np.array([[0.007, 0.0025, 0.052]]),
            sensor_position=np.array([0.0025, 0.0025, 0.0]),
        )

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid, percepts, telemetry=telemetry, depth_observations=depth_obs
        )

        self.assertIsNone(result)
        self.assertTrue(grid.top_down_voxels().empty)
        events = telemetry.state_dict()["absent_attended_percepts"]
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["hit"])
        self.assertFalse(events[0]["occluded"])

    def test_depth_observation_empty_receptive_field_emits_absent_percept(
        self,
    ) -> None:
        grid = self._single_td_grid((0, 0, 10))
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [
            _sm_percept(
                np.array([0.0025, 0.0025, 800.0]),
                process_features_in_lm=False,
                on_object=False,
                sender_id="patch",
            ),
            None,
            None,
        ]
        depth_obs = _depth_obs(sensor_position=np.array([0.0025, 0.0025, 0.0]))

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid, percepts, telemetry=telemetry, depth_observations=depth_obs
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], AbsentAttendedPercept)
        assert result[0] is not None
        nptest.assert_allclose(result[0].location, np.array([0.0025, 0.0025, 0.0525]))
        self.assertIsNone(result[1])
        self.assertIsNone(result[2])
        events = telemetry.state_dict()["absent_attended_percepts"]
        self.assertFalse(events[0]["hit"])
        self.assertFalse(events[0]["occluded"])

    def test_depth_observation_background_behind_cube_emits_absent_percept(
        self,
    ) -> None:
        # 3x3x3 neighborhood spans z in [0.045, 0.060]. Surface behind it at
        # z=0.090 does not hit or occlude the box -> genuine absent attended percept.
        grid = self._single_td_grid((0, 0, 10))
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [
            _sm_percept(np.array([0.0025, 0.0025, 0.090]), sender_id="patch"),
            None,
            None,
        ]
        depth_obs = _depth_obs(
            np.array([[0.0025, 0.0025, 0.090], [0.005, 0.001, 0.120]]),
            sensor_position=np.array([0.0025, 0.0025, 0.0]),
        )

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid, percepts, telemetry=telemetry, depth_observations=depth_obs
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result[0].is_absent_attended_percept())
        events = telemetry.state_dict()["absent_attended_percepts"]
        self.assertFalse(events[0]["hit"])
        self.assertFalse(events[0]["occluded"])

    def test_depth_observation_foreground_occluder_suppresses_absent_percept(
        self,
    ) -> None:
        # 3x3x3 neighborhood spans x,y in [-0.005, 0.010], z in [0.045, 0.060].
        # Camera at (0.0025, 0.0025, 0.0). Foreground point at (0.004, 0.0025, 0.025)
        # has ray passing through (0.0052, 0.0025, 0.045) -> enters box at t > 1!
        grid = self._single_td_grid((0, 0, 10))
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [
            _sm_percept(
                np.array([0.0025, 0.0025, 800.0]),
                process_features_in_lm=False,
                on_object=False,
                sender_id="patch",
            ),
            None,
            None,
        ]
        depth_obs = _depth_obs(
            np.array([[0.004, 0.0025, 0.025]]),
            sensor_position=np.array([0.0025, 0.0025, 0.0]),
        )

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid, percepts, telemetry=telemetry, depth_observations=depth_obs
        )

        self.assertIsNone(result)
        self.assertTrue(grid.top_down_voxels().empty)
        events = telemetry.state_dict()["absent_attended_percepts"]
        self.assertFalse(events[0]["hit"])
        self.assertTrue(events[0]["occluded"])

    def test_depth_observation_lateral_foreground_outside_frustum_emits_absent_percept(
        self,
    ) -> None:
        # 3x3x3 neighborhood spans x,y in [-0.005, 0.010], z in [0.045, 0.060].
        # Camera at (0.0025, 0.0025, 0.0). Point at (0.012, 0.0025, 0.025) has ray
        # going to x = 0.0025 + (0.0095 / 0.025) * 0.045 = 0.0196 at z=0.045,
        # completely missing the box -> NOT occluded -> emits absent percept.
        grid = self._single_td_grid((0, 0, 10))
        telemetry = DefaultAttentionSystemTelemetry()
        percepts = [
            _sm_percept(
                np.array([0.0025, 0.0025, 800.0]),
                process_features_in_lm=False,
                on_object=False,
                sender_id="patch",
            ),
            None,
            None,
        ]
        depth_obs = _depth_obs(
            np.array([[0.012, 0.0025, 0.025]]),
            sensor_position=np.array([0.0025, 0.0025, 0.0]),
        )

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid, percepts, telemetry=telemetry, depth_observations=depth_obs
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result[0].is_absent_attended_percept())
        events = telemetry.state_dict()["absent_attended_percepts"]
        self.assertFalse(events[0]["hit"])
        self.assertFalse(events[0]["occluded"])

    def test_depth_observation_disjoint_second_goal_does_not_expand_occlusion_box(
        self,
    ) -> None:
        # Target voxel (0, 0, 10) (weight 1.0) and distant second top-down voxel
        # (20, 0, 10) (weight 0.5). A foreground point aimed between them at
        # x=0.05, z=0.025 must NOT occlude the target voxel's local box.
        grid = VoxelGrid(
            voxel_size=0.005,
            voxels=[(0, 0, 10), (20, 0, 10)],
            weights=np.array([1.0, 0.5]),
            top_down=np.array([True, True]),
        )
        percepts = [_sm_percept(np.array([0.0, 0.0, 800.0]), on_object=False)]
        depth_obs = _depth_obs(
            np.array([[0.05, 0.0025, 0.025]]),
            sensor_position=np.array([0.05, 0.0025, 0.0]),
        )

        result = TopDownAbsentAttendedPerceptPolicy()(
            grid, percepts, depth_observations=depth_obs
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result[0].is_absent_attended_percept())
