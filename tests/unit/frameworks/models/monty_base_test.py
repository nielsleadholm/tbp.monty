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

import numpy as np

from tbp.monty.attention.absent_attended_percept import (
    DepthObservation,
    TopDownAbsentAttendedPerceptPolicy,
)
from tbp.monty.attention.attention_system import DefaultAttentionSystem
from tbp.monty.cmp import AbsentAttendedPercept, AttentionRegion, Message
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.models.monty_base import MontyBase
from tbp.monty.geometry import SurfacePoseVectors
from tbp.monty.runtime import (
    is_absent_attended_percept_step,
    is_location_only_step,
)


class MontyBasePrivateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sm1 = MagicMock()
        self.sm1.sensor_module_id = "sm1"
        self.sm2 = MagicMock()
        self.sm2.sensor_module_id = "sm2"
        self.lm1 = MagicMock()
        self.lm2 = MagicMock()
        self.lm3 = MagicMock()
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
        self.lm1.propose_goals.return_value = []
        self.lm2.propose_goals.return_value = [sentinel.lm2_goal]
        self.lm3.propose_goals.return_value = [
            sentinel.lm3_goal_1,
            sentinel.lm3_goal_2,
        ]
        self.lm1.propose_region.return_value = sentinel.lm1_region
        self.lm2.propose_region.return_value = sentinel.lm2_region
        self.lm3.propose_region.return_value = sentinel.lm3_region
        self.sm1.propose_goals.return_value = []
        self.sm2.propose_goals.return_value = [
            sentinel.sm2_goal_1,
            sentinel.sm2_goal_2,
        ]
        self.sm1.propose_region.return_value = sentinel.sm1_region
        self.sm2.propose_region.return_value = sentinel.sm2_region
        self.attention_system.step.return_value = sentinel.attention_system_goals

        self.monty_base._pass_goals()

        goals = [
            sentinel.lm2_goal,
            sentinel.lm3_goal_1,
            sentinel.lm3_goal_2,
            sentinel.sm2_goal_1,
            sentinel.sm2_goal_2,
        ]
        regions = [
            sentinel.sm1_region,
            sentinel.sm2_region,
            sentinel.lm1_region,
            sentinel.lm2_region,
            sentinel.lm3_region,
        ]
        self.attention_system.step.assert_called_once_with(goals, regions)
        self.assertIs(self.monty_base._goals, sentinel.attention_system_goals)

    def test_aggregate_sensory_inputs_separates_raw_and_attended_percepts(
        self,
    ) -> None:
        raw_sm1 = Message(
            location=np.zeros(3),
            morphological_features={"on_object": 0.0},
            non_morphological_features={},
            confidence=1.0,
            pass_message=True,
            sender_id="sm1",
            sender_type="SM",
            process_features_in_lm=False,
        )
        raw_sm2 = Message(
            location=np.zeros(3),
            morphological_features={"on_object": 0.0},
            non_morphological_features={},
            confidence=1.0,
            pass_message=True,
            sender_id="sm2",
            sender_type="SM",
            process_features_in_lm=False,
        )
        absent_sm1 = AbsentAttendedPercept(
            location=np.array([0.1, 0.2, 0.3]), sender_id="sm1"
        )
        absent_sm2 = AbsentAttendedPercept(
            location=np.array([0.1, 0.2, 0.3]), sender_id="sm2"
        )

        self.sm1.step.return_value = raw_sm1
        self.sm2.step.return_value = raw_sm2
        self.attention_system.attend.return_value = [absent_sm1, absent_sm2]
        self.monty_base.motor_system.motor_only_step = False
        self.monty_base.sm_to_lm_matrix = [[0], [1], []]

        obs = {"agent_id_0": {"sm1": {}, "sm2": {}}}
        prop = {"agent_id_0": MagicMock()}
        self.monty_base.aggregate_sensory_inputs(MagicMock(), obs, prop)

        self.attention_system.attend.assert_called_once_with(
            [raw_sm1, raw_sm2], depth_observations=None
        )
        # Raw SM outputs are preserved for the motor system.
        self.assertEqual(self.monty_base.sensor_module_outputs, [raw_sm1, raw_sm2])
        # LM inputs come from _attended_percepts (the AbsentAttendedPercepts).
        self.assertEqual(self.monty_base._collect_inputs_to_lm(0), [absent_sm1])
        self.assertEqual(self.monty_base._collect_inputs_to_lm(1), [absent_sm2])

        # Motor system still receives the raw first SM output.
        self.monty_base._step_motor_system(MagicMock(), obs, prop)
        self.assertIs(
            self.monty_base.motor_system.call_args.args[3],
            raw_sm1,
        )

    def test_aggregate_sensory_inputs_skips_attend_on_motor_only_step(self) -> None:
        self.sm1.step.return_value = sentinel.raw_sm1
        self.sm2.step.return_value = sentinel.raw_sm2
        self.monty_base.motor_system.motor_only_step = True

        obs = {"agent_id_0": {"sm1": {}, "sm2": {}}}
        prop = {"agent_id_0": MagicMock()}
        self.monty_base.aggregate_sensory_inputs(MagicMock(), obs, prop)

        self.attention_system.attend.assert_not_called()
        self.assertEqual(
            self.monty_base._attended_percepts, [sentinel.raw_sm1, sentinel.raw_sm2]
        )

    def test_combine_inputs_drops_lm_to_lm_inputs_on_absent_attended_percept_step(
        self,
    ) -> None:
        absent_sm = AbsentAttendedPercept(location=np.zeros(3), sender_id="sm1")
        lm_msg = Message(
            location=None,
            morphological_features={
                "pose_vectors": SurfacePoseVectors(np.eye(3)),
                "pose_fully_defined": True,
            },
            non_morphological_features={},
            confidence=1.0,
            pass_message=True,
            sender_id="LM_0",
            sender_type="LM",
            process_features_in_lm=True,
        )
        combined = self.monty_base._combine_inputs([absent_sm], [lm_msg])
        self.assertEqual(combined, [absent_sm])

    def test_peripheral_sm_hit_suppresses_absent_without_sending_features_to_lm0(
        self,
    ) -> None:
        attention = DefaultAttentionSystem(
            voxel_size=0.005,
            absent_attended_percept_policy=TopDownAbsentAttendedPerceptPolicy(),
        )
        goal_loc = np.array([[0.012, 0.022, 0.032]])
        attention.step(
            [],
            [
                AttentionRegion.gaussian_like(
                    goal_loc, weight=AttentionRegion.MAX_WEIGHT, top_down=True
                )
            ],
        )

        # SM0 (wired to LM0) is off-object; SM2 (peripheral, NOT wired to LM0)
        # observes the object inside one of the 26 neighboring top-down voxels.
        sm0_off_obj = Message(
            location=np.array([0.012, 0.022, 0.050]),
            morphological_features={"on_object": 0.0},
            non_morphological_features={},
            confidence=1.0,
            pass_message=True,
            sender_id="sm1",
            sender_type="SM",
            process_features_in_lm=False,
        )
        periph_on_obj = Message(
            location=np.array([0.016, 0.026, 0.032]),
            morphological_features={
                "pose_vectors": SurfacePoseVectors(np.eye(3)),
                "pose_fully_defined": True,
                "on_object": 1.0,
            },
            non_morphological_features={},
            confidence=1.0,
            pass_message=True,
            sender_id="sm2",
            sender_type="SM",
            process_features_in_lm=True,
        )
        self.sm1.step.return_value = sm0_off_obj
        self.sm2.step.return_value = periph_on_obj
        self.monty_base._attention_system = attention
        self.monty_base.motor_system.motor_only_step = False
        # Only SM0 (index 0) is wired to LM0; peripheral SM (index 1) is unwired.
        self.monty_base.sm_to_lm_matrix = [[0], [], []]
        self.monty_base.lm_to_lm_matrix = None

        obs = {"agent_id_0": {"sm1": {}, "sm2": {}}}
        prop = {"agent_id_0": MagicMock()}
        self.monty_base.aggregate_sensory_inputs(MagicMock(), obs, prop)

        lm0_inputs = self.monty_base._collect_inputs_to_lm(0)
        self.assertEqual(len(lm0_inputs), 1)
        self.assertFalse(is_absent_attended_percept_step(lm0_inputs))
        self.assertTrue(is_location_only_step(lm0_inputs))
        self.assertTrue(attention._grid.top_down_voxels().empty)

    def test_occluded_top_down_goal_passes_foreground_percept_to_lm(self) -> None:
        attention = DefaultAttentionSystem(
            voxel_size=0.005,
            absent_attended_percept_policy=TopDownAbsentAttendedPerceptPolicy(),
        )
        goal_loc = np.array([[0.0125, 0.0225, 0.0525]])
        attention.step(
            [],
            [
                AttentionRegion.gaussian_like(
                    goal_loc, weight=AttentionRegion.MAX_WEIGHT, top_down=True
                )
            ],
        )

        # Camera at z=0.0 looks toward goal at z=0.0525, but hits an occluding
        # surface in front of the goal at z=0.030 along the same ray.
        fg_percept = Message(
            location=np.array([0.0125, 0.0225, 0.030]),
            morphological_features={
                "pose_vectors": SurfacePoseVectors(np.eye(3)),
                "pose_fully_defined": True,
                "on_object": 1.0,
            },
            non_morphological_features={},
            confidence=1.0,
            pass_message=True,
            sender_id="sm1",
            sender_type="SM",
            process_features_in_lm=True,
        )
        self.sm1.step.return_value = fg_percept
        self.sm2.step.return_value = None
        self.sm2.depth_observation.return_value = DepthObservation(
            sensor_module_id="sm2",
            points_3d=np.array([[0.0125, 0.0225, 0.030]]),
            sensor_position=np.array([0.0125, 0.0225, 0.0]),
        )
        self.monty_base._attention_system = attention
        self.monty_base.motor_system.motor_only_step = False
        self.monty_base.sm_to_lm_matrix = [[0], [], []]
        self.monty_base.lm_to_lm_matrix = None

        obs = {"agent_id_0": {"sm1": {}, "sm2": {}}}
        prop = {"agent_id_0": MagicMock()}
        self.monty_base.aggregate_sensory_inputs(MagicMock(), obs, prop)

        lm0_inputs = self.monty_base._collect_inputs_to_lm(0)
        self.assertEqual(len(lm0_inputs), 1)
        self.assertFalse(is_absent_attended_percept_step(lm0_inputs))
        self.assertEqual(lm0_inputs[0], fg_percept)
        self.assertTrue(attention._grid.top_down_voxels().empty)

    def test_depth_attention_sm_hit_and_occlusion_and_miss(self) -> None:
        attention = DefaultAttentionSystem(
            voxel_size=0.005,
            absent_attended_percept_policy=TopDownAbsentAttendedPerceptPolicy(),
        )
        goal_loc = np.array([[0.0125, 0.0225, 0.0525]])
        sm0_off_obj = Message(
            location=np.array([0.0125, 0.0225, 800.0]),
            morphological_features={"on_object": 0.0},
            non_morphological_features={},
            confidence=1.0,
            pass_message=True,
            sender_id="sm1",
            sender_type="SM",
            process_features_in_lm=False,
        )
        self.sm1.step.return_value = sm0_off_obj
        self.sm2.step.return_value = None
        self.monty_base._attention_system = attention
        self.monty_base.motor_system.motor_only_step = False
        self.monty_base.sm_to_lm_matrix = [[0], [], []]
        self.monty_base.lm_to_lm_matrix = None
        obs = {"agent_id_0": {"sm1": {}, "sm2": {}}}
        prop = {"agent_id_0": MagicMock()}

        # 1) Hit inside 3x3x3 top-down cube via DepthObservation -> suppresses absent
        attention.step(
            [],
            [
                AttentionRegion.gaussian_like(
                    goal_loc, weight=AttentionRegion.MAX_WEIGHT, top_down=True
                )
            ],
        )
        self.sm2.depth_observation.return_value = DepthObservation(
            sensor_module_id="sm2",
            points_3d=np.array([[0.016, 0.0225, 0.0525]]),
            sensor_position=np.array([0.0125, 0.0225, 0.0]),
        )
        self.monty_base.aggregate_sensory_inputs(MagicMock(), obs, prop)
        lm0_inputs = self.monty_base._collect_inputs_to_lm(0)
        self.assertFalse(is_absent_attended_percept_step(lm0_inputs))
        self.assertTrue(is_location_only_step(lm0_inputs))

        # 2) Occluder in front of 3x3x3 cube via DepthObservation -> suppresses absent
        attention.step(
            [],
            [
                AttentionRegion.gaussian_like(
                    goal_loc, weight=AttentionRegion.MAX_WEIGHT, top_down=True
                )
            ],
        )
        self.sm2.depth_observation.return_value = DepthObservation(
            sensor_module_id="sm2",
            points_3d=np.array([[0.0125, 0.0225, 0.025]]),
            sensor_position=np.array([0.0125, 0.0225, 0.0]),
        )
        self.monty_base.aggregate_sensory_inputs(MagicMock(), obs, prop)
        lm0_inputs = self.monty_base._collect_inputs_to_lm(0)
        self.assertFalse(is_absent_attended_percept_step(lm0_inputs))

        # 3) Empty receptive field via DepthObservation -> emits
        # AbsentAttendedPercept to LM0
        attention.step(
            [],
            [
                AttentionRegion.gaussian_like(
                    goal_loc, weight=AttentionRegion.MAX_WEIGHT, top_down=True
                )
            ],
        )
        self.sm2.depth_observation.return_value = DepthObservation(
            sensor_module_id="sm2",
            points_3d=np.empty((0, 3), dtype=np.float64),
            sensor_position=np.array([0.0125, 0.0225, 0.0]),
        )
        self.monty_base.aggregate_sensory_inputs(MagicMock(), obs, prop)
        lm0_inputs = self.monty_base._collect_inputs_to_lm(0)
        self.assertTrue(is_absent_attended_percept_step(lm0_inputs))
        self.assertIsNone(self.monty_base._attended_percepts[1])
