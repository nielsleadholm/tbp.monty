# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.


import unittest

import pandas as pd

from tbp.monty.frameworks.run_parallel import (
    get_overall_stats,
    parse_episode_spec,
    per_lm_stats,
)


class PerLMStatsTest(unittest.TestCase):
    def test_reconstructs_named_metrics(self):
        eval_stats = pd.DataFrame(
            [
                (0, "LM_0", "correct", 10.0, 0.0),
                (0, "LM_1", "confused_mlh", None, 0.25),
                (1, "LM_0", "correct_mlh", 20.0, 0.25),
                (1, "LM_1", "confused", None, 0.5),
                (2, "LM_0", "no_match", None, 0.5),
                (2, "LM_1", "no_match", None, 0.75),
                (3, "LM_0", "confused", None, 0.75),
                (3, "LM_1", "correct", 30.0, 1.0),
            ],
            columns=[
                "episode",
                "lm_id",
                "primary_performance",
                "rotation_error",
                "episode_avg_prediction_error",
            ],
        )

        stats = per_lm_stats(eval_stats)

        self.assertEqual(
            {key: value for key, value in stats.items() if key.startswith("LM_0/")},
            {
                "LM_0/overall/percent_correct": 50.0,
                "LM_0/overall/percent_used_mlh_after_timeout": 25.0,
                "LM_0/overall/avg_rotation_error": 15.0,
                "LM_0/overall/avg_prediction_error": 0.375,
            },
        )
        self.assertEqual(
            {key: value for key, value in stats.items() if key.startswith("LM_1/")},
            {
                "LM_1/overall/percent_correct": 25.0,
                "LM_1/overall/percent_used_mlh_after_timeout": 25.0,
                "LM_1/overall/avg_rotation_error": 30.0,
                "LM_1/overall/avg_prediction_error": 0.625,
            },
        )

    def test_reconstructs_mlh_rotation_error_and_symmetry_detected(self):
        eval_stats = pd.DataFrame(
            [
                (0, "LM_0", "correct", 2.0, 90.0, True),
                (1, "LM_0", "correct", 6.0, 6.0, False),
                (2, "LM_0", "correct_mlh", 20.0, 20.0, False),
                (3, "LM_0", "confused", None, None, True),
            ],
            columns=[
                "episode",
                "lm_id",
                "primary_performance",
                "rotation_error",
                "rotation_error_mlh",
                "symmetry_detected",
            ],
        )

        stats = per_lm_stats(eval_stats)

        self.assertAlmostEqual(
            stats["LM_0/overall/avg_rotation_error"], (2.0 + 6.0 + 20.0) / 3
        )
        self.assertAlmostEqual(
            stats["LM_0/overall/avg_rotation_error_mlh"], (90.0 + 6.0 + 20.0) / 3
        )
        self.assertAlmostEqual(stats["LM_0/overall/percent_symmetry_detected"], 50.0)


class GetOverallStatsTest(unittest.TestCase):
    def test_includes_mlh_rotation_error_and_symmetry_detected(self):
        episode_stats = {
            "episode/correct": [1, 1, 0],
            "episode/confused": [0, 0, 1],
            "episode/correct_mlh": [0, 1, 0],
            "episode/confused_mlh": [0, 0, 0],
            "episode/no_match": [0, 0, 0],
            "episode/pose_time_out": [0, 0, 0],
            "episode/time_out": [0, 0, 0],
            "episode/used_mlh_after_time_out": [0, 1, 0],
            "episode/avg_prediction_error": [0.1, 0.2, 0.3],
            "episode/rotation_error": [2.0, 20.0, -1],
            "episode/rotation_error_mlh": [100.0, 20.0, -1],
            "episode/symmetry_detected": [True, False, True],
            "episode/lm_steps": [20, 50, 30],
            "episode/monty_steps": [25, 60, 35],
            "episode/monty_matching_steps": [20, 50, 30],
            "episode/run_time": [1.0, 2.0, 1.5],
            "episode/goal_states_attempted": [2, 3, 1],
            "episode/goal_state_success_rate": [1.0, 0.5, 0.0],
        }

        overall = get_overall_stats(episode_stats)

        self.assertAlmostEqual(overall["overall/avg_rotation_error"], 11.0)
        self.assertAlmostEqual(overall["overall/avg_rotation_error_mlh"], 60.0)
        self.assertAlmostEqual(
            overall["overall/percent_symmetry_detected"], (2 / 3) * 100
        )


class ParseEpisodeSpecTest(unittest.TestCase):
    def test_selects_all(self):
        self.assertEqual(parse_episode_spec(None, total=5), [0, 1, 2, 3, 4])
        self.assertEqual(parse_episode_spec("", total=3), [0, 1, 2])
        self.assertEqual(parse_episode_spec(":", total=3), [0, 1, 2])
        self.assertEqual(parse_episode_spec("all", total=4), [0, 1, 2, 3])

    def test_single_index_valid(self):
        self.assertEqual(parse_episode_spec("3", total=6), [3])

    def test_single_index_out_of_bounds_raises(self):
        with self.assertRaisesRegex(ValueError, "not a valid index"):
            parse_episode_spec("5", total=5)

    def test_closed_range(self):
        self.assertEqual(parse_episode_spec("2:5", total=10), [2, 3, 4])

    def test_closed_range_equal_start_end_invalid(self):
        with self.assertRaisesRegex(ValueError, "not a valid range"):
            parse_episode_spec("3:3", total=10)

    def test_closed_range_start_greater_than_end_invalid(self):
        with self.assertRaisesRegex(ValueError, "not a valid range"):
            parse_episode_spec("5:3", total=10)

    def test_closed_range_end_equals_total_ok(self):
        self.assertEqual(parse_episode_spec("0:4", total=4), [0, 1, 2, 3])

    def test_closed_range_end_greater_than_total_raises(self):
        with self.assertRaisesRegex(ValueError, "not a valid range"):
            parse_episode_spec("0:6", total=5)

    def test_open_left(self):
        self.assertEqual(parse_episode_spec(":3", total=10), [0, 1, 2])

    def test_open_left_requires_positive_end(self):
        with self.assertRaisesRegex(ValueError, "not a valid range"):
            parse_episode_spec(":0", total=10)

    def test_open_right(self):
        self.assertEqual(parse_episode_spec("7:", total=10), [7, 8, 9])

    def test_open_right_start_zero_ok(self):
        self.assertEqual(parse_episode_spec("0:", total=3), [0, 1, 2])

    def test_open_right_start_equals_total_invalid(self):
        with self.assertRaisesRegex(ValueError, "not a valid range"):
            parse_episode_spec("5:", total=5)

    def test_mixed_selection(self):
        self.assertEqual(
            parse_episode_spec("0,3,5:8", total=10),
            [0, 3, 5, 6, 7],
        )

    def test_duplicates_eliminated_and_sorted(self):
        self.assertEqual(
            parse_episode_spec("2,2,1:3,0,0", total=5),
            [0, 1, 2],
        )

    def test_whitespace_is_ignored(self):
        self.assertEqual(
            parse_episode_spec("  0 ,  2 : 4 , 3  ", total=10),
            [0, 2, 3],
        )

    def test_letters_in_closed_range_invalid(self):
        with self.assertRaisesRegex(ValueError, "not a valid selection"):
            parse_episode_spec("a:b", total=10)

    def test_double_colon_invalid(self):
        with self.assertRaisesRegex(ValueError, "not a valid selection"):
            parse_episode_spec("3::5", total=10)

    def test_word_in_list_invalid(self):
        with self.assertRaisesRegex(ValueError, "not a valid selection"):
            parse_episode_spec("0,foo,2", total=10)

    def test_total_zero_all_is_empty(self):
        self.assertEqual(parse_episode_spec("all", total=0), [])

    def test_total_zero_none_is_empty(self):
        self.assertEqual(parse_episode_spec(None, total=0), [])

    def test_total_zero_any_specific_raises(self):
        with self.assertRaises(ValueError):
            parse_episode_spec("0", total=0)
        with self.assertRaises(ValueError):
            parse_episode_spec(":1", total=0)
        with self.assertRaises(ValueError):
            parse_episode_spec("0:", total=0)
