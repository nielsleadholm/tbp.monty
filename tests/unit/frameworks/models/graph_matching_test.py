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
from unittest.mock import MagicMock, patch, sentinel

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from tbp.monty.cmp import AbsentAttendedPercept, AttentionRegion, Goal
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.models.graph_matching import (
    GraphLM,
    GraphMemory,
    MontyForGraphMatching,
)
from tests.strategies.cmp import goals


class GraphLMProposeGoalsTest(unittest.TestCase):
    def test_returns_gsg_goals_when_last_obs_processed(self):
        lm = GraphLM()
        buffer_mock = MagicMock()
        buffer_mock.get_last_obs_processed.return_value = True
        gsg_mock = MagicMock()
        gsg_mock.output_goals.return_value = sentinel.goals
        lm.buffer = buffer_mock
        lm.gsg = gsg_mock

        proposed_goals = lm.propose_goals()

        buffer_mock.get_last_obs_processed.assert_called_once()
        gsg_mock.output_goals.assert_called_once()
        self.assertEqual(proposed_goals, sentinel.goals)

    def test_returns_no_goals_when_last_obs_not_processed(self):
        lm = GraphLM()
        buffer_mock = MagicMock()
        buffer_mock.get_last_obs_processed.return_value = False
        gsg_mock = MagicMock()
        lm.buffer = buffer_mock
        lm.gsg = gsg_mock

        proposed_goals = lm.propose_goals()

        buffer_mock.get_last_obs_processed.assert_called_once()
        gsg_mock.output_goals.assert_not_called()
        self.assertEqual(proposed_goals, [])


class GraphLMProposeRegionTest(unittest.TestCase):
    @given(
        goals=goals(
            location_strategy=arrays(
                dtype=np.float64,
                shape=(3,),
                elements=st.floats(
                    min_value=-10.0,
                    max_value=10.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
            ),
            min_goals=1,
        )
    )
    def test_returns_attention_region_that_contains_goal_locations_if_has_goals(
        self,
        goals: list[Goal],
    ) -> None:
        lm = GraphLM()
        lm._goals = goals

        proposed_region = lm.propose_region()

        self.assertEqual(len(proposed_region), 27 * len(goals))
        self.assertTrue(np.all(proposed_region.top_down))
        for i, g in enumerate(goals):
            assert g.location is not None, "Goal location should not be None"
            start = i * 27
            np.testing.assert_array_equal(proposed_region.locations[start], g.location)
            self.assertEqual(proposed_region.weights[start], AttentionRegion.MAX_WEIGHT)
            np.testing.assert_array_equal(
                proposed_region.weights[start + 1 : start + 27],
                np.full(26, AttentionRegion.MAX_WEIGHT / 2.0),
            )

    def test_returns_empty_attention_region_if_has_no_goals(self) -> None:
        lm = GraphLM()
        lm._goals = []

        proposed_region = lm.propose_region()

        assert len(proposed_region) == 0


class GraphMemoryUpdateMemoryTest(unittest.TestCase):
    def test_if_unknown_object_builds_graph_from_features(self) -> None:
        features_mock = MagicMock()
        features_mock.items.return_value = [
            (sentinel.input_channel, sentinel.channel_features)
        ]
        gm = GraphMemory()
        gm._build_graph = MagicMock()  # type: ignore[method-assign]
        gm._extend_graph = MagicMock()  # type: ignore[method-assign]
        gm._extract_entries_with_content = MagicMock()  # type: ignore[method-assign]
        gm._extract_entries_with_content.return_value = (
            sentinel.input_channel_features,
            sentinel.input_channel_locations,
        )

        gm.update_memory(
            locations=MagicMock(),
            features=features_mock,
            graph_id=sentinel.graph_id,
            object_location_rel_body=MagicMock(),
            location_rel_model=MagicMock(),
            object_rotation=MagicMock(),
            pose_vector_types={},
        )

        gm._build_graph.assert_called_once_with(
            sentinel.input_channel_locations,
            sentinel.input_channel_features,
            sentinel.graph_id,
            sentinel.input_channel,
        )
        gm._extend_graph.assert_not_called()

    def test_if_known_object_and_known_channel_extends_graph(self) -> None:
        features_mock = MagicMock()
        features_mock.items.return_value = [
            (sentinel.input_channel, sentinel.channel_features)
        ]
        gm = GraphMemory()
        gm.get_memory_ids = MagicMock()  # type: ignore[method-assign]
        gm.get_memory_ids.return_value = [sentinel.graph_id]
        gm.get_input_channels_in_graph = MagicMock()  # type: ignore[method-assign]
        gm.get_input_channels_in_graph.return_value = [sentinel.input_channel]
        gm._build_graph = MagicMock()  # type: ignore[method-assign]
        gm._extend_graph = MagicMock()  # type: ignore[method-assign]
        gm._extract_entries_with_content = MagicMock()  # type: ignore[method-assign]
        gm._extract_entries_with_content.return_value = (
            sentinel.input_channel_features,
            sentinel.input_channel_locations,
        )

        gm.update_memory(
            locations=MagicMock(),
            features=features_mock,
            graph_id=sentinel.graph_id,
            object_location_rel_body=sentinel.object_location_rel_body,
            location_rel_model=sentinel.location_rel_model,
            object_rotation=sentinel.object_rotation,
            pose_vector_types={},
        )

        gm._extend_graph.assert_called_once_with(
            sentinel.input_channel_locations,
            sentinel.input_channel_features,
            sentinel.graph_id,
            sentinel.input_channel,
            sentinel.object_location_rel_body,
            sentinel.location_rel_model,
            sentinel.object_rotation,
        )
        gm._build_graph.assert_not_called()

    @patch("tbp.monty.frameworks.models.graph_matching.apply_rf_transform_to_points")
    def test_if_known_object_and_unknown_channel_builds_graph_from_rotated_features(
        self,
        apply_rf_transform_to_points_mock: MagicMock,
    ) -> None:
        features_mock = MagicMock()
        features_mock.items.return_value = [
            (sentinel.input_channel, sentinel.channel_features)
        ]
        gm = GraphMemory()
        gm.get_memory_ids = MagicMock()  # type: ignore[method-assign]
        gm.get_memory_ids.return_value = [sentinel.graph_id]
        gm.get_input_channels_in_graph = MagicMock()  # type: ignore[method-assign]
        gm.get_input_channels_in_graph.return_value = []
        gm._build_graph = MagicMock()  # type: ignore[method-assign]
        gm._extend_graph = MagicMock()  # type: ignore[method-assign]
        gm._extract_entries_with_content = MagicMock()  # type: ignore[method-assign]
        gm._extract_entries_with_content.return_value = (
            sentinel.input_channel_features,
            sentinel.input_channel_locations,
        )
        apply_rf_transform_to_points_mock.return_value = (
            sentinel.transformed_input_channel_locations,
            sentinel.transformed_input_channel_features,
        )

        gm.update_memory(
            locations=MagicMock(),
            features=features_mock,
            graph_id=sentinel.graph_id,
            object_location_rel_body=MagicMock(),
            location_rel_model=MagicMock(),
            object_rotation=MagicMock(),
            pose_vector_types={},
        )

        gm._build_graph.assert_called_once_with(
            sentinel.transformed_input_channel_locations,
            sentinel.transformed_input_channel_features,
            sentinel.graph_id,
            sentinel.input_channel,
        )
        gm._extend_graph.assert_not_called()


class MontyForGraphMatchingAbsentAttendedPerceptStepTest(unittest.TestCase):
    def test_step_learning_modules_records_lm_processed_and_absent_target(
        self,
    ) -> None:
        sm = MagicMock()
        sm.sensor_module_id = "patch"
        lm = MagicMock()
        lm.learning_module_id = "LM_0"
        lm.stepwise_targets_list = []

        monty = MontyForGraphMatching(
            sensor_modules=[sm],
            learning_modules=[lm],
            motor_system=MagicMock(),
            sm_to_agent_dict={"patch": AgentID("agent_id_0")},
            sm_to_lm_matrix=[[0]],
            lm_to_lm_matrix=None,
            lm_to_lm_vote_matrix=None,
        )
        absent_percept = AbsentAttendedPercept(
            location=np.array([0.1, 0.2, 0.3]), sender_id="patch"
        )
        monty._attended_percepts = [absent_percept]
        monty.learning_module_outputs = []

        monty._step_learning_modules(MagicMock())

        lm.matching_step.assert_called_once()
        lm.add_lm_processing_to_buffer_stats.assert_called_once_with(lm_processed=True)
        self.assertEqual(lm.stepwise_target_object, "absent_attended_percept")
        self.assertEqual(lm.stepwise_targets_list, ["absent_attended_percept"])
