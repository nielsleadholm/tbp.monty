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
import numpy.typing as npt
from hypothesis import given
from hypothesis import strategies as st

from tbp.monty.cmp import Message
from tbp.monty.frameworks.models.sensor_modules import (
    FeatureChangeFilter,
    ObservationProcessor,
)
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


class ObservationProcessorOnObjectFlagsTest(unittest.TestCase):
    @staticmethod
    def _make_obs(semantic_patch: np.ndarray) -> dict[str, np.ndarray]:
        h, w = semantic_patch.shape
        xs, ys = np.meshgrid(np.linspace(-0.01, 0.01, w), np.linspace(-0.01, 0.01, h))
        zs = np.full((h, w), 0.05)
        sem_3d = np.stack([xs, ys, zs, semantic_patch.astype(float)], axis=-1).reshape(
            -1, 4
        )
        return {
            "semantic_3d": sem_3d,
            "sensor_frame_data": sem_3d.copy(),
            "cam_to_world": np.eye(4),
            "rgba": np.zeros((h, w, 4), dtype=np.uint8),
            "depth": zs,
        }

    def test_center_and_patch_on_object_flags(self) -> None:
        proc = ObservationProcessor(
            features=["center_on_object", "patch_on_object", "pose_vectors"],
            sensor_module_id="patch",
        )

        # Case 1: Empty patch -> both False
        sem_empty = np.zeros((8, 8), dtype=int)
        p_empty = proc.process(self._make_obs(sem_empty))
        self.assertEqual(p_empty.morphological_features["center_on_object"], 0.0)
        self.assertEqual(p_empty.morphological_features["patch_on_object"], 0.0)
        self.assertFalse(p_empty.get_center_on_object())
        self.assertFalse(p_empty.get_patch_on_object())

        # Case 2: Edge pixel only -> center False, patch True
        sem_edge = np.zeros((8, 8), dtype=int)
        sem_edge[0, 0] = 1
        p_edge = proc.process(self._make_obs(sem_edge))
        self.assertEqual(p_edge.morphological_features["center_on_object"], 0.0)
        self.assertEqual(p_edge.morphological_features["patch_on_object"], 1.0)
        self.assertFalse(p_edge.get_center_on_object())
        self.assertTrue(p_edge.get_patch_on_object())
        self.assertFalse(p_edge.process_features_in_lm)

        # Case 3: Full patch on object -> both True
        sem_full = np.ones((8, 8), dtype=int)
        p_full = proc.process(self._make_obs(sem_full))
        self.assertEqual(p_full.morphological_features["center_on_object"], 1.0)
        self.assertEqual(p_full.morphological_features["patch_on_object"], 1.0)
        self.assertTrue(p_full.get_center_on_object())
        self.assertTrue(p_full.get_patch_on_object())
