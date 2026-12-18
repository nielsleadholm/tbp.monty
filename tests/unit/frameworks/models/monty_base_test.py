# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, sentinel

from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.models.monty_base import MontyBase


def gsg_goal(lm_id: str, confidence: float = 1.0) -> MagicMock:
    return MagicMock(sender_type="GSG", sender_id=lm_id, confidence=confidence)


def sm_goal(sm_id: str) -> MagicMock:
    return MagicMock(sender_type="SM", sender_id=sm_id, confidence=1.0)


class MontyBasePrivateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sm1 = MagicMock()
        self.sm1.sensor_module_id = "sm1"
        self.sm2 = MagicMock()
        self.sm2.sensor_module_id = "sm2"
        self.lm1 = MagicMock()
        self.lm1.learning_module_id = "lm1"
        self.lm2 = MagicMock()
        self.lm2.learning_module_id = "lm2"
        self.lm3 = MagicMock()
        self.lm3.learning_module_id = "lm3"
        self.attention_system = MagicMock()
        self.monty_base = MontyBase(
            sensor_modules=[self.sm1, self.sm2],
            learning_modules=[self.lm1, self.lm2, self.lm3],
            motor_system=MagicMock(),
            sm_to_agent_dict={
                "sm1": AgentID("agent_id_0"),
                "sm2": AgentID("agent_id_0"),
            },
            sm_to_lm_matrix=[[], [], []],
            lm_to_lm_matrix=[[], [], []],
            lm_to_lm_vote_matrix=[[], [], []],
            attention_system=self.attention_system,
        )

    def test_pass_goals_collects_all_goals_from_learning_and_sensor_modules_and_filters_them_through_the_attention_system(  # noqa: E501
        self,
    ) -> None:
        lm2_goal = gsg_goal("lm2")
        sm2_goal_1 = sm_goal("sm2")
        sm2_goal_2 = sm_goal("sm2")
        self.lm1.propose_goals.return_value = []
        self.lm2.propose_goals.return_value = [lm2_goal]
        self.lm3.propose_goals.return_value = []
        self.lm1.propose_region.return_value = sentinel.lm1_region
        self.lm2.propose_region.return_value = sentinel.lm2_region
        self.lm3.propose_region.return_value = sentinel.lm3_region
        self.sm1.propose_goals.return_value = []
        self.sm2.propose_goals.return_value = [sm2_goal_1, sm2_goal_2]
        self.sm1.propose_region.return_value = sentinel.sm1_region
        self.sm2.propose_region.return_value = sentinel.sm2_region
        filtered_goals = [lm2_goal, sm2_goal_1, sm2_goal_2]
        self.attention_system.step.return_value = filtered_goals

        self.monty_base._pass_goals()

        regions = [
            sentinel.sm1_region,
            sentinel.sm2_region,
            sentinel.lm1_region,
            sentinel.lm2_region,
            sentinel.lm3_region,
        ]
        self.attention_system.step.assert_called_once_with(filtered_goals, regions)
        self.assertEqual(self.monty_base._goals, filtered_goals)

    def test_pass_goals_keeps_only_the_goals_of_the_first_proposing_lm(
        self,
    ) -> None:
        lm2_goal = gsg_goal("lm2", confidence=0.1)
        lm3_goal = gsg_goal("lm3", confidence=1.0)
        sm1_goal = sm_goal("sm1")
        self.lm1.propose_goals.return_value = []
        self.lm2.propose_goals.return_value = [lm2_goal]
        self.lm3.propose_goals.return_value = [lm3_goal]
        self.sm1.propose_goals.return_value = [sm1_goal]
        self.sm2.propose_goals.return_value = []
        self.attention_system.step.side_effect = lambda goals, _regions: goals

        self.monty_base._pass_goals()

        self.assertEqual(self.monty_base._goals, [lm2_goal, sm1_goal])

    def test_pass_goals_prioritizes_lms_among_the_goals_passing_attention(
        self,
    ) -> None:
        lm2_goal = gsg_goal("lm2")
        lm3_goal = gsg_goal("lm3")
        self.lm1.propose_goals.return_value = []
        self.lm2.propose_goals.return_value = [lm2_goal]
        self.lm3.propose_goals.return_value = [lm3_goal]
        self.sm1.propose_goals.return_value = []
        self.sm2.propose_goals.return_value = []
        self.attention_system.step.return_value = [lm3_goal]

        self.monty_base._pass_goals()

        self.assertEqual(self.monty_base._goals, [lm3_goal])
