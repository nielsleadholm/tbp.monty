# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

import unittest
from types import SimpleNamespace

import numpy as np

from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.loggers.graph_matching_loggers import (
    BasicGraphMatchingLogger,
)
from tbp.monty.frameworks.utils.logging_utils import (
    add_evidence_lm_episode_stats,
    compute_pose_error,
    get_graph_lm_episode_stats,
)
from tbp.monty.geometry import Rotation


class TestComputePoseError(unittest.TestCase):
    """Unit tests for the compute_pose_error function."""

    def test_zero_error_single_rotation(self):
        """Test pose error is zero when rotations are identical."""
        rot = Rotation.from_euler("xyz", [45, 30, 60], degrees=True)
        error = compute_pose_error(rot, rot)
        self.assertAlmostEqual(error, 0.0, places=6)

    def test_known_small_angle_difference(self):
        """Test pose error matches the known angle between simple rotations."""
        rot1 = Rotation.from_euler("z", 0, degrees=True)
        rot2 = Rotation.from_euler("z", 10, degrees=True)
        error = compute_pose_error(rot1, rot2, return_degrees=True)
        self.assertAlmostEqual(error, 10, places=6)

    def test_min_error_from_list(self):
        """Test function returns the minimum error from a list of predicted rotations.

        The target rotation is 12°, so the closest in the list [0°, 10°, 20°] is 10°,
        with a 2° error.
        """
        rotations_list = Rotation.from_euler("z", [[0], [10], [20]], degrees=True)
        target = Rotation.from_euler("z", 12, degrees=True)
        error = compute_pose_error(rotations_list, target, return_degrees=True)
        self.assertAlmostEqual(error, 2, places=6)

    def test_180_degree_rotation(self):
        """Test that the pose error for a 180-degree rotation is pi radians."""
        rot1 = Rotation.from_quat([0, 0, 1, 0])  # 180° rotation around z-axis
        rot2 = Rotation.identity()
        error = compute_pose_error(rot1, rot2)
        self.assertAlmostEqual(error, np.pi, places=6)

    def test_pose_error_never_exceeds_pi(self):
        """Test that the pose error is the shortest angular distance (≤ π radians).

        This test verifies that the computed pose error is the minimal angle between
        two rotations on SO(3). For example, a 10° and 210° rotation around the same
        axis are 160° apart in the shortest direction, not 200°.
        """
        rot1 = Rotation.from_euler("z", 10, degrees=True)
        rot2 = Rotation.from_euler("z", 210, degrees=True)
        error = compute_pose_error(rot1, rot2, return_degrees=True)
        self.assertAlmostEqual(error, 160, places=6)

    def test_rotation_object_from_quaternion_list(self):
        """Test that a Rotation object can be created from a list of quaternions.

        This verifies that:
        - A list of multiple quaternions can be passed to `Rotation.from_quat()`
        - The resulting `Rotation` object supports `len()` to count the number of
            rotations
        - The object supports indexing to access individual rotations, and the output
          matches the expected result
        """
        quats = [
            [1, 0, 0, 0],  # Identity
            [0, 0, 0, 1],  # 180° around Z
            [0.707, 0.707, 0, 0],  # 90° around X (approx)
        ]

        rotations_list = Rotation.from_quat(quats)

        # Verify that the length matches the number of input quaternions
        self.assertEqual(len(rotations_list), len(quats))

        # Verify that indexing works and yields the expected rotation (180° around Z)
        expected = [0, 0, 180]
        actual = rotations_list[1].as_euler("xyz", degrees=True).tolist()
        self.assertListEqual(actual, expected)

    def test_invalid_input_type(self):
        """Test that the function raises an error when given an invalid input type."""
        with self.assertRaises(TypeError):
            compute_pose_error("not a rotation", Rotation.identity())

        with self.assertRaises(AttributeError):
            compute_pose_error(Rotation.identity(), "not a rotation")


class TestMlhRotationErrorAndSymmetryStats(unittest.TestCase):
    """Unit tests for rotation_error_mlh and symmetry_detected in episode stats."""

    @staticmethod
    def _make_mock_lm(
        *,
        terminal_state: str,
        target_rot: Rotation,
        mlh_rot_inv: Rotation,
        symmetric_rotations: np.ndarray | None,
        symmetry_evidence: int = 0,
    ) -> SimpleNamespace:
        buf_stats = {
            "time": [0.0, 1.0],
            "detected_path": np.zeros((1, 3)),
            "detected_rotation_quat": mlh_rot_inv.as_quat(),
            "symmetric_rotations": symmetric_rotations,
            "symmetric_rotations_ts": None,
            "individual_ts_reached_at_step": None,
            "individual_ts_object": None,
            "individual_ts_rot": None,
            "mlh_prediction_error": [0.1],
        }
        buf = SimpleNamespace(
            on_object=[1],
            stats=buf_stats,
            get_num_processed_steps=lambda: 10,
            current_location=lambda: np.zeros(3),
        )
        return SimpleNamespace(
            buffer=buf,
            terminal_state=terminal_state,
            detected_object="mug" if terminal_state == "match" else None,
            primary_target="mug",
            stepwise_target_object="mug",
            primary_target_rotation_quat=target_rot.as_quat(),
            graph_id_to_target={"mug": {"mug"}},
            target_to_graph_id={"mug": {"mug"}},
            detected_pose=None,
            symmetry_evidence=symmetry_evidence,
            get_possible_matches=lambda: ["mug"],
            _get_current_mlh=lambda: {
                "graph_id": "mug",
                "location": np.zeros(3),
                "rotation": mlh_rot_inv.inv(),
                "evidence": 10.0,
            },
        )

    def test_symmetry_detected_separates_min_error_from_mlh_error(self):
        target_rot = Rotation.identity()
        mlh_pred = Rotation.from_euler("z", 90, degrees=True)
        # Symmetric pool contains both the true rotation (0 deg) and the MLH (90 deg).
        # Stored matrices are hypothesis poses (inverses of predicted object rotations).
        sym_mats = np.stack(
            [target_rot.inv().as_matrix(), mlh_pred.inv().as_matrix()], axis=0
        )
        lm = self._make_mock_lm(
            terminal_state="match",
            target_rot=target_rot,
            mlh_rot_inv=mlh_pred,
            symmetric_rotations=sym_mats,
            symmetry_evidence=5,
        )

        stats = get_graph_lm_episode_stats(lm)

        self.assertTrue(stats["symmetry_detected"])
        self.assertAlmostEqual(stats["rotation_error"], 0.0, places=4)
        self.assertAlmostEqual(stats["rotation_error_mlh"], 90.0, places=4)

    def test_unique_pose_has_symmetry_detected_false_and_matching_errors(self):
        target_rot = Rotation.identity()
        mlh_pred = Rotation.from_euler("z", 12, degrees=True)
        lm = self._make_mock_lm(
            terminal_state="match",
            target_rot=target_rot,
            mlh_rot_inv=mlh_pred,
            symmetric_rotations=None,
            symmetry_evidence=0,
        )

        stats = get_graph_lm_episode_stats(lm)

        self.assertFalse(stats["symmetry_detected"])
        self.assertAlmostEqual(stats["rotation_error"], 12.0, places=4)
        self.assertAlmostEqual(stats["rotation_error_mlh"], 12.0, places=4)

    def test_correct_mlh_timeout_populates_rotation_error_mlh(self):
        target_rot = Rotation.identity()
        mlh_pred = Rotation.from_euler("z", 35, degrees=True)
        lm = self._make_mock_lm(
            terminal_state="time_out",
            target_rot=target_rot,
            mlh_rot_inv=mlh_pred,
            symmetric_rotations=None,
            symmetry_evidence=0,
        )

        stats = get_graph_lm_episode_stats(lm)
        stats = add_evidence_lm_episode_stats(lm, stats)

        self.assertEqual(stats["primary_performance"], "correct_mlh")
        self.assertFalse(stats["symmetry_detected"])
        self.assertAlmostEqual(stats["rotation_error"], 35.0, places=4)
        self.assertAlmostEqual(stats["rotation_error_mlh"], 35.0, places=4)

    def test_basic_logger_formats_overall_mlh_error_and_symmetry_detected(self):
        logger = BasicGraphMatchingLogger(handlers=[])
        logger.lms = ["LM_0"]

        ep0 = {
            "primary_performance": "correct",
            "rotation_error": 1.0,
            "rotation_error_mlh": 90.0,
            "time": 1.0,
            "num_steps": 10,
            "individual_ts_reached_at_step": 10,
            "individual_ts_rotation_error": 1.0,
            "symmetry_evidence": 5,
            "symmetry_detected": True,
            "goal_states_attempted": 1,
            "goal_state_achieved": 1,
            "episode_avg_prediction_error": 0.1,
        }
        ep1 = {
            **ep0,
            "rotation_error": 5.0,
            "rotation_error_mlh": 5.0,
            "symmetry_evidence": 0,
            "symmetry_detected": False,
        }

        logger.data["BASIC"]["eval_stats"][0] = {"LM_0": ep0}
        logger.update_overall_stats(ExperimentMode.EVAL, 0, 15, 10)
        out0 = logger.get_formatted_overall_stats(ExperimentMode.EVAL, 0)
        self.assertIsInstance(out0["episode/symmetry_detected"], bool)
        self.assertTrue(out0["episode/symmetry_detected"])
        self.assertAlmostEqual(out0["overall/avg_rotation_error"], 1.0)
        self.assertAlmostEqual(out0["overall/avg_rotation_error_mlh"], 90.0)
        self.assertAlmostEqual(out0["overall/percent_symmetry_detected"], 100.0)

        logger.data["BASIC"]["eval_stats"][1] = {"LM_0": ep1}
        logger.update_overall_stats(ExperimentMode.EVAL, 1, 15, 10)
        out1 = logger.get_formatted_overall_stats(ExperimentMode.EVAL, 1)
        self.assertIsInstance(out1["episode/symmetry_detected"], bool)
        self.assertFalse(out1["episode/symmetry_detected"])
        self.assertAlmostEqual(out1["overall/avg_rotation_error"], 3.0)
        self.assertAlmostEqual(out1["overall/avg_rotation_error_mlh"], 47.5)
        self.assertAlmostEqual(out1["overall/percent_symmetry_detected"], 50.0)
