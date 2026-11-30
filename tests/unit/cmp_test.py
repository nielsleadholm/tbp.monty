# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import json
import unittest
from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from tbp.monty.attention.voxel_grid import voxelize_points
from tbp.monty.cmp import (
    AttentionRegion,
    Goal,
    Message,
    NullMessage,
    encode_goal,
    encode_null_message,
    location_mean,
)
from tbp.monty.frameworks.models.buffer import BufferEncoder
from tbp.monty.geometry import GazeDirection, Rotation
from tests.strategies.arrays import (
    float_array_n_by_3,
    float_array_not_1d,
    float_array_not_n_by_3,
)
from tests.strategies.cmp import attention_regions


def _message(
    sender_type: Literal["SM", "LM"],
    location: npt.NDArray[np.float64] | None,
) -> Message:
    return Message(
        location=location,
        morphological_features={},
        non_morphological_features={},
        confidence=1.0,
        pass_message=True,
        sender_id=f"{sender_type}_0",
        sender_type=sender_type,
        process_features_in_lm=False,
    )


class CMPMessageTest(unittest.TestCase):
    def test_is_from_sm(self):
        self.assertTrue(_message("SM", np.zeros(3)).is_from_sm())
        self.assertFalse(_message("LM", np.zeros(3)).is_from_sm())

    def test_location_mean_filters_out_none_locations(self):
        messages = [
            _message("SM", np.array([0.0, 0.0, 0.0])),
            _message("SM", None),
            _message("SM", np.array([2.0, 4.0, 6.0])),
        ]
        np.testing.assert_array_equal(
            location_mean(messages), np.mean([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]], axis=0)
        )

    def test_location_mean_none_when_no_location(self):
        self.assertIsNone(location_mean([]))
        self.assertIsNone(location_mean([_message("SM", None)]))


class _MessageArgs(TypedDict):
    location: npt.NDArray[np.float64] | None
    morphological_features: dict[str, object]
    non_morphological_features: dict[str, object]
    confidence: float
    pass_message: bool
    sender_id: str
    sender_type: Literal["SM", "LM"]
    process_features_in_lm: bool


class CMPAttributeValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.message_args: _MessageArgs = {
            "location": None,
            "morphological_features": {
                "pose_vectors": GazeDirection(
                    np.array(
                        [
                            [1.0, 0.0, 0.0],
                            [np.nan, np.nan, np.nan],
                            [np.nan, np.nan, np.nan],
                        ]
                    )
                ),
                "pose_fully_defined": True,
            },
            "non_morphological_features": {},
            "confidence": 1.0,
            "pass_message": True,
            "sender_id": "SM_0",
            "sender_type": "SM",
            "process_features_in_lm": True,
        }

    def test_message_missing_pose_vectors_raises_assertion_error(self) -> None:
        del self.message_args["morphological_features"]["pose_vectors"]

        with self.assertRaises(AssertionError) as raised:
            Message(**self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_vectors should be in morphological_features but keys are "
            "dict_keys(['pose_fully_defined'])",
        )

    def test_message_invalid_pose_vectors_raises_assertion_error(self) -> None:
        self.message_args["morphological_features"]["pose_vectors"] = np.eye(2)

        with self.assertRaises(AssertionError) as raised:
            Message(**self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_vectors must be an instance of SurfacePoseVectors, SurfaceNormal, "
            "OrientationMatrix, or GazeDirection but type is "
            f"{type(self.message_args['morphological_features']['pose_vectors'])}",
        )

    def test_message_invalid_pose_fully_defined_raises_assertion_error(self) -> None:
        self.message_args["morphological_features"]["pose_fully_defined"] = 1

        with self.assertRaises(AssertionError) as raised:
            Message(**self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_fully_defined must be a boolean but type is <class 'int'>",
        )

    def test_goal_missing_pose_vectors_raises_assertion_error(self) -> None:
        del self.message_args["morphological_features"]["pose_vectors"]

        with self.assertRaises(AssertionError) as raised:
            Goal(goal_tolerances=None, **self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_vectors should be in morphological_features but keys are "
            "dict_keys(['pose_fully_defined'])",
        )

    def test_goal_invalid_pose_fully_defined_raises_assertion_error(self) -> None:
        self.message_args["morphological_features"]["pose_fully_defined"] = 1

        with self.assertRaises(AssertionError) as raised:
            Goal(goal_tolerances=None, **self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_fully_defined must be a boolean or None but type is <class 'int'>",
        )


class EncodeGoalTest(unittest.TestCase):
    def setUp(self):
        self.goal_dict = {
            "location": np.array([0, 1.5, 0]),
            "morphological_features": {
                "pose_vectors": GazeDirection(
                    np.array(
                        [
                            -np.ones(3),
                            [np.nan, np.nan, np.nan],
                            [np.nan, np.nan, np.nan],
                        ]
                    )
                ),
                "pose_fully_defined": None,
                "on_object": 1,
            },
            "non_morphological_features": None,
            "confidence": 1.0,
            "pass_message": True,
            "process_features_in_lm": True,
            "sender_id": "LM_0",
            "sender_type": "GSG",
            "goal_tolerances": None,
            "info": {
                "hypothesis_to_test": {
                    "graph_id": "mug",
                    "location": np.array([0, 1.5, 0]),
                    "rotation": Rotation.from_matrix(np.eye(3)),
                    "scale": 1.0,
                    "evidence": 1.0,
                },
                "achieved": False,
                "matching_step_when_output_goal_set": None,
            },
        }
        self.goal = Goal(**self.goal_dict)

    def test_encode(self):
        dct = encode_goal(self.goal)
        self.assertDictEqual(dct, self.goal_dict)

    def test_json_serialization(self):
        self.assertDictEqual(
            json.loads(json.dumps(self.goal, cls=BufferEncoder)),
            json.loads(json.dumps(self.goal_dict, cls=BufferEncoder)),
        )


@st.composite
def mismatched_locations_and_weights(
    draw: st.DrawFn,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns a tuple of locations and weights with mismatched first dimensions."""
    locations = draw(float_array_n_by_3())
    loc_length = len(locations)
    if loc_length == 0:
        weight_length = st.integers(min_value=1, max_value=10)
    else:
        weight_length = st.one_of(
            st.integers(min_value=0, max_value=loc_length - 1),
            st.integers(min_value=loc_length + 1, max_value=loc_length + 10),
        )

    weights = draw(
        arrays(
            dtype=np.float64,
            shape=st.tuples(weight_length),
            elements=st.just(0.0),
            fill=st.just(0.0),
        )
    )
    return locations, weights


@st.composite
def locations_and_a_weight(
    draw: st.DrawFn,
) -> tuple[npt.NDArray[np.float64], float]:
    """Returns a tuple of locations and weights with matching first dimensions."""
    locations = draw(float_array_n_by_3())
    weight = draw(st.floats(allow_nan=False, allow_infinity=False))
    return locations, weight


class AttentionRegionTest(unittest.TestCase):
    @given(locations=float_array_not_n_by_3())
    def test_initialized_with_locations_not_n_by_3_raises_value_error(
        self,
        locations: npt.NDArray[np.float64],
    ):
        with self.assertRaises(ValueError):
            AttentionRegion(locations=locations, weights=np.ones(locations.shape[0]))

    @given(weights=float_array_not_1d())
    def test_initialized_with_weights_not_1d_raises_value_error(
        self,
        weights: npt.NDArray[np.float64],
    ):
        with self.assertRaises(ValueError):
            AttentionRegion(locations=np.ones((weights.shape[0], 3)), weights=weights)

    @given(mismatched=mismatched_locations_and_weights())
    def test_initialized_with_mismatched_number_of_locations_and_weights_raises_value_error(  # noqa: E501
        self,
        mismatched: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ):
        locations, weights = mismatched
        with self.assertRaises(ValueError):
            AttentionRegion(locations=locations, weights=weights)

    @given(locations_and_a_weight=locations_and_a_weight())
    def test_uniform_gives_every_location_the_weight(
        self,
        locations_and_a_weight: tuple[npt.NDArray[np.float64], float],
    ):
        locations, weight = locations_and_a_weight
        attention_region = AttentionRegion.uniform(locations=locations, weight=weight)
        np.testing.assert_array_equal(
            attention_region.weights, np.full(locations.shape[0], weight)
        )

    @settings(deadline=None)
    @given(attention_regions=attention_regions())
    def test_concat_keeps_every_location_and_weight_in_order(
        self, attention_regions: list[AttentionRegion]
    ):
        attention_region = AttentionRegion.concat(attention_regions)
        if len(attention_regions) == 0:
            self.assertEqual(len(attention_region.locations), 0)
            self.assertEqual(len(attention_region.weights), 0)
            self.assertEqual(len(attention_region), 0)
        else:
            np.testing.assert_array_equal(
                attention_region.locations,
                np.concatenate([ar.locations for ar in attention_regions]),
            )
            np.testing.assert_array_equal(
                attention_region.weights,
                np.concatenate([ar.weights for ar in attention_regions]),
            )
            self.assertEqual(
                len(attention_region), sum(len(ar) for ar in attention_regions)
            )

    def test_top_down_defaults_to_all_false(self) -> None:
        locations = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        region = AttentionRegion(locations=locations, weights=np.array([0.5, 1.0]))
        np.testing.assert_array_equal(region.top_down, np.array([False, False]))
        self.assertEqual(region.top_down.dtype, np.bool_)

    def test_uniform_propagates_top_down_flag(self) -> None:
        locations = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        region_td = AttentionRegion.uniform(locations, weight=1.0, top_down=True)
        region_bu = AttentionRegion.uniform(locations, weight=1.0, top_down=False)
        np.testing.assert_array_equal(region_td.top_down, np.array([True, True]))
        np.testing.assert_array_equal(region_bu.top_down, np.array([False, False]))

    def test_concat_propagates_top_down_flags(self) -> None:
        r1 = AttentionRegion.uniform([[0.0, 0.0, 0.0]], weight=1.0, top_down=True)
        r2 = AttentionRegion.uniform(
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], weight=0.5, top_down=False
        )
        combined = AttentionRegion.concat([r1, r2])
        np.testing.assert_array_equal(
            combined.top_down, np.array([True, False, False])
        )

    def test_empty_has_empty_bool_top_down(self) -> None:
        empty = AttentionRegion.empty()
        self.assertEqual(len(empty.top_down), 0)
        self.assertEqual(empty.top_down.dtype, np.bool_)

    def test_invalid_top_down_raises_value_error(self) -> None:
        locations = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        weights = np.array([1.0, 1.0])
        with self.assertRaises(ValueError):
            AttentionRegion(
                locations=locations,
                weights=weights,
                top_down=np.array([[True, False]]),
            )
        with self.assertRaises(ValueError):
            AttentionRegion(
                locations=locations,
                weights=weights,
                top_down=np.array([True]),
            )

    def test_gaussian_like_builds_27_point_cube_with_half_weight_neighbors(
        self,
    ) -> None:
        center = np.array([[0.012, -0.14, 0.005]])
        region = AttentionRegion.gaussian_like(
            locations=center, weight=1.0, spacing=0.005, top_down=True
        )
        self.assertEqual(len(region), 27)
        np.testing.assert_array_equal(region.locations[0], center[0])
        self.assertEqual(region.weights[0], 1.0)
        np.testing.assert_array_equal(region.weights[1:], np.full(26, 0.5))
        np.testing.assert_array_equal(region.top_down, np.ones(27, dtype=bool))

        # Voxelizing at voxel_size == spacing produces the exact 3x3x3 voxel cube
        # even when coordinates fall on exact multiples of spacing (-0.14, 0.005).
        voxels = voxelize_points(0.005, region.locations)
        self.assertEqual(len(set(voxels)), 27)
        cx, cy, cz = voxels[0]
        expected_cube = {
            (cx + dx, cy + dy, cz + dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        }
        self.assertEqual(set(voxels), expected_cube)

    def test_gaussian_like_empty_and_validation(self) -> None:
        empty = AttentionRegion.gaussian_like(
            locations=np.empty((0, 3)), weight=1.0, top_down=True
        )
        self.assertEqual(len(empty), 0)
        with self.assertRaises(ValueError):
            AttentionRegion.gaussian_like(locations=np.zeros((2, 2)), weight=1.0)
        with self.assertRaises(ValueError):
            AttentionRegion.gaussian_like(
                locations=np.zeros((1, 3)), weight=1.0, spacing=0.0
            )


class NullMessageTest(unittest.TestCase):
    def test_null_message_flags_and_methods(self) -> None:
        loc = np.array([0.1, 0.2, 0.3])
        msg = NullMessage(
            location=loc,
            sender_id="patch",
            info={"voxel": (1, 2, 3), "weight": 1.0, "source": "attention"},
        )
        np.testing.assert_array_equal(msg.location, loc)
        self.assertTrue(msg.is_null())
        self.assertTrue(msg.is_from_sm())
        self.assertTrue(msg.pass_message)
        self.assertTrue(msg.process_features_in_lm)
        self.assertFalse(msg.get_on_object())
        self.assertEqual(msg.sender_id, "patch")
        self.assertEqual(msg.sender_type, "SM")
        self.assertEqual(msg.morphological_features, {})
        self.assertEqual(msg.non_morphological_features, {})
        self.assertEqual(msg._semantic_id, 0)
        self.assertEqual(msg.info["source"], "attention")

        regular_msg = _message("SM", loc)
        self.assertFalse(regular_msg.is_null())

    def test_null_message_validation_errors(self) -> None:
        with self.assertRaises(AssertionError):
            NullMessage(location=None, sender_id="patch")  # type: ignore[arg-type]
        with self.assertRaises(AssertionError):
            NullMessage(location=np.array([0.0, 1.0]), sender_id="patch")
        with self.assertRaises(AssertionError):
            NullMessage(
                location=np.zeros(3), sender_id="patch", confidence=1.5
            )
        with self.assertRaises(AssertionError):
            NullMessage(
                location=np.zeros(3), sender_id=123  # type: ignore[arg-type]
            )

    def test_encode_null_message_and_buffer_encoder(self) -> None:
        msg = NullMessage(
            location=np.array([0.1, 0.2, 0.3]),
            sender_id="patch",
            confidence=0.9,
            info={"voxel": (1, 2, 3), "weight": 1.0},
        )
        encoded = encode_null_message(msg)
        self.assertEqual(encoded["type"], "NullMessage")
        self.assertEqual(encoded["sender_id"], "patch")
        np.testing.assert_array_equal(encoded["location"], np.array([0.1, 0.2, 0.3]))

        loaded = json.loads(json.dumps(msg, cls=BufferEncoder))
        self.assertEqual(loaded["type"], "NullMessage")
        self.assertEqual(loaded["sender_id"], "patch")
        self.assertEqual(loaded["location"], [0.1, 0.2, 0.3])
        self.assertEqual(loaded["info"]["voxel"], [1, 2, 3])
