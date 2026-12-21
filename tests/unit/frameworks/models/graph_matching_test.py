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

from tbp.monty.cmp import AttentionRegion, Goal
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.models.graph_matching import (
    GraphLM,
    GraphMemory,
    MontyForGraphMatching,
)
from tests.strategies.arrays import float64_array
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
    @given(goals=goals(location_strategy=float64_array(shape=(3,)), min_goals=1))
    def test_returns_attention_region_that_contains_goal_locations_if_has_goals(
        self,
        goals: list[Goal],
    ) -> None:
        lm = GraphLM()
        lm._goals = goals

        proposed_region = lm.propose_region()

        for i, g in enumerate(goals):
            assert g.location is not None, "Goal location should not be None"
            np.testing.assert_array_equal(proposed_region.locations[i], g.location)
            self.assertEqual(proposed_region.weights[i], AttentionRegion.MAX_WEIGHT)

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


class MontyForGraphMatchingInnerLoopDeferGSGTest(unittest.TestCase):
    def _make_monty(
        self, *, lm_passes_message: bool, defer_gsg: bool = True
    ) -> tuple[MontyForGraphMatching, MagicMock, MagicMock]:
        sm0 = MagicMock(sensor_module_id="sm0")
        sm1 = MagicMock(sensor_module_id="sm1")
        lm0 = MagicMock(learning_module_id="lm0")
        lm1 = MagicMock(learning_module_id="lm1")
        lm1.buffer.input_percepts = ["prev_step_percepts"]

        def lm1_matching_step(_ctx, percepts, *, step_gsg: bool = True) -> None:
            lm1.buffer.input_percepts.append(percepts)
            if step_gsg:
                lm1.gsg.step(_ctx, [p for p in percepts if p.process_features_in_lm])

        lm1.matching_step.side_effect = lm1_matching_step

        lm0.get_output.return_value = MagicMock(
            sender_type="LM",
            pass_message=lm_passes_message,
            process_features_in_lm=True,
        )
        lm1.get_output.return_value = MagicMock(
            sender_type="LM", pass_message=False, process_features_in_lm=True
        )

        monty = MontyForGraphMatching(
            sensor_modules=[sm0, sm1],
            learning_modules=[lm0, lm1],
            motor_system=MagicMock(),
            sm_to_agent_dict={
                "sm0": AgentID("agent_id_0"),
                "sm1": AgentID("agent_id_0"),
            },
            sm_to_lm_matrix=[[0], [1]],
            lm_to_lm_matrix=[[], [0]],
            lm_to_lm_vote_matrix=None,
            lm_inner_loop=True,
            lm_inner_loop_defer_gsg=defer_gsg,
        )
        monty.sensor_module_outputs = [
            MagicMock(
                sender_id="sm0",
                sender_type="SM",
                pass_message=True,
                process_features_in_lm=True,
            ),
            MagicMock(
                sender_id="sm1",
                sender_type="SM",
                pass_message=True,
                process_features_in_lm=True,
            ),
        ]
        return monty, lm0, lm1

    def test_steps_receiver_gsg_once_on_sharing_step_and_preserves_prev_percepts(
        self,
    ) -> None:
        monty, _, lm1 = self._make_monty(lm_passes_message=True, defer_gsg=True)
        ctx = MagicMock()

        monty._step_learning_modules(ctx)

        lm1.gsg.step.assert_called_once()
        gsg_inputs = lm1.gsg.step.call_args.args[1]
        self.assertEqual(len(gsg_inputs), 2)
        self.assertEqual(len(lm1.buffer.input_percepts), 2)
        self.assertEqual(lm1.buffer.input_percepts[0], "prev_step_percepts")

    def test_steps_receiver_gsg_once_when_no_lm_input_passes(self) -> None:
        monty, _, lm1 = self._make_monty(lm_passes_message=False, defer_gsg=True)
        ctx = MagicMock()

        monty._step_learning_modules(ctx)

        lm1.gsg.step.assert_called_once()
        gsg_inputs = lm1.gsg.step.call_args.args[1]
        self.assertEqual(len(gsg_inputs), 1)
        self.assertEqual(len(lm1.buffer.input_percepts), 2)
