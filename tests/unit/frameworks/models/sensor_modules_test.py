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
import numpy.testing as npt
import quaternion as qt
from hypothesis import given
from hypothesis import strategies as st

from tbp.monty.attention.absent_attended_percept import DepthObservation
from tbp.monty.cmp import Message
from tbp.monty.frameworks.models.motor_system_state import AgentState, SensorState
from tbp.monty.frameworks.models.sensor_modules import (
    DepthAttentionSM,
    FeatureChangeFilter,
)
from tbp.monty.frameworks.sensors import SensorID
from tbp.monty.geometry import SurfacePoseVectors


def create_percept(
    location: npt.NDArray[np.float64],
    on_object: bool,
    process_features_in_lm: bool,
) -> Message:
    """Create a percept for testing percept filters.

    Args:
        location: 3D location array.
        on_object: Whether the percept is on the object.
        process_features_in_lm: Whether the observation processor marked the percept as
            carrying valid features (on object and valid).

    Returns:
        A percept Message object
    """
    return Message(
        location=location,
        morphological_features={
            "pose_vectors": SurfacePoseVectors(np.eye(3)),
            "pose_fully_defined": True,
            "on_object": on_object,
        },
        non_morphological_features={},
        confidence=1.0,
        pass_message=True,
        process_features_in_lm=process_features_in_lm,
        sender_id="SM_0",
        sender_type="SM",
    )


class FeatureChangeFilterTest(unittest.TestCase):
    @given(valid=st.booleans())
    def test_first_step_process_features_in_lm_iff_valid(self, valid: bool):
        feature_filter = FeatureChangeFilter(delta_thresholds={"distance": 0.5})
        result = feature_filter(
            create_percept(
                location=np.array([0.0, 0.0, 0.0]),
                on_object=valid,
                process_features_in_lm=valid,
            )
        )
        self.assertEqual(result.process_features_in_lm, valid)

    @given(valid=st.booleans(), feature_changed=st.booleans())
    def test_later_step_process_features_in_lm_iff_valid_and_changed(
        self, valid: bool, feature_changed: bool
    ):
        feature_filter = FeatureChangeFilter(delta_thresholds={"distance": 0.5})
        feature_filter(
            create_percept(
                location=np.array([0.0, 0.0, 0.0]),
                on_object=True,
                process_features_in_lm=True,
            )
        )
        location = (
            np.array([10.0, 0.0, 0.0]) if feature_changed else np.array([0.0, 0.0, 0.0])
        )
        result = feature_filter(
            create_percept(
                location=location, on_object=True, process_features_in_lm=valid
            )
        )
        self.assertEqual(result.process_features_in_lm, valid and feature_changed)


class DepthAttentionSMTest(unittest.TestCase):
    @staticmethod
    def _make_obs(
        depth: np.ndarray,
        *,
        cam_pos: np.ndarray | None = None,
        semantic_3d_flag: np.ndarray | None = None,
        semantic: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        h, w = depth.shape
        xs, ys = np.meshgrid(np.linspace(-0.01, 0.01, w), np.linspace(-0.01, 0.01, h))
        flags = (
            np.zeros_like(depth, dtype=float)
            if semantic_3d_flag is None
            else semantic_3d_flag.astype(float)
        )
        sem_3d = np.stack([xs, ys, depth, flags], axis=-1).reshape(-1, 4)
        cam_to_world = np.eye(4, dtype=np.float64)
        if cam_pos is not None:
            cam_to_world[:3, 3] = cam_pos
        obs: dict[str, np.ndarray] = {
            "semantic_3d": sem_3d,
            "depth": depth,
            "cam_to_world": cam_to_world,
        }
        if semantic is not None:
            obs["semantic"] = semantic
        return obs

    def test_step_returns_none_and_exposes_all_valid_depth_points(self) -> None:
        sm = DepthAttentionSM(sensor_module_id="attention_patch", max_valid_depth=1.0)
        # Mix of foreground (0.03), target-depth (0.05), and void (1000.0) pixels.
        # Even when semantic_3d[:, 3] has 0s (simulating bimodal surface masking),
        # DepthAttentionSM keeps all valid depth pixels (< max_valid_depth).
        depth = np.array(
            [
                [0.03, 0.05],
                [1000.0, 0.0],
            ],
            dtype=np.float64,
        )
        cam_pos = np.array([0.1, 0.2, 0.3])
        obs = self._make_obs(depth, cam_pos=cam_pos)

        result = sm.step(MagicMock(), obs, motor_only_step=False)

        self.assertIsNone(result)
        depth_obs = sm.depth_observation()
        self.assertIsInstance(depth_obs, DepthObservation)
        assert depth_obs is not None
        self.assertEqual(depth_obs.sensor_module_id, "attention_patch")
        self.assertEqual(depth_obs.points_3d.shape, (2, 3))
        npt.assert_allclose(depth_obs.points_3d[:, 2], np.array([0.03, 0.05]))
        npt.assert_allclose(depth_obs.sensor_position, cam_pos)

    def test_uses_semantic_mask_when_present(self) -> None:
        sm = DepthAttentionSM(sensor_module_id="attention_patch")
        depth = np.array([[0.03, 0.05], [0.04, 0.06]], dtype=np.float64)
        semantic = np.array([[1, 0], [0, 2]], dtype=int)
        obs = self._make_obs(depth, semantic=semantic)

        sm.step(MagicMock(), obs)
        depth_obs = sm.depth_observation()
        assert depth_obs is not None
        self.assertEqual(depth_obs.points_3d.shape, (2, 3))
        npt.assert_allclose(depth_obs.points_3d[:, 2], np.array([0.03, 0.06]))

    def test_motor_only_step_and_reset_clear_depth_observation(self) -> None:
        sm = DepthAttentionSM(sensor_module_id="attention_patch")
        depth = np.full((2, 2), 0.04, dtype=np.float64)
        sm.step(MagicMock(), self._make_obs(depth))
        self.assertIsNotNone(sm.depth_observation())

        sm.step(MagicMock(), self._make_obs(depth), motor_only_step=True)
        self.assertIsNone(sm.depth_observation())

        sm.step(MagicMock(), self._make_obs(depth))
        self.assertIsNotNone(sm.depth_observation())
        sm.reset()
        self.assertIsNone(sm.depth_observation())

    def test_falls_back_to_sensor_state_position_without_cam_to_world(self) -> None:
        sm = DepthAttentionSM(sensor_module_id="attention_patch")
        agent_state = AgentState(
            sensors={
                SensorID("attention_patch"): SensorState(
                    position=np.array([0.0, 0.0, 0.0]),
                    rotation=qt.one,
                )
            },
            position=np.array([0.0, 1.5, 0.2]),
            rotation=qt.one,
        )
        sm.update_state(agent_state)
        obs = self._make_obs(np.full((2, 2), 0.05, dtype=np.float64))
        del obs["cam_to_world"]

        sm.step(MagicMock(), obs)
        depth_obs = sm.depth_observation()
        assert depth_obs is not None
        npt.assert_allclose(depth_obs.sensor_position, np.array([0.0, 1.5, 0.2]))
