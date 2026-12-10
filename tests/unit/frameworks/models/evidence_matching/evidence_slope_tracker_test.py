# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

import unittest

import numpy as np

from tbp.monty.frameworks.models.evidence_matching.evidence_slope_tracker import (
    EvidenceSlopeTracker,
)


class EvidenceSlopeTrackerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = EvidenceSlopeTracker(window_size=3, min_age=2)

    def test_empty_tracker_returns_valid_results(self) -> None:
        self.assertEqual(self.tracker.total_size(), 0)
        np.testing.assert_array_equal(
            self.tracker.removable_indices_mask(), np.array([], dtype=bool)
        )
        np.testing.assert_array_equal(self.tracker.hyp_ages(), np.array([], dtype=int))
        np.testing.assert_array_equal(
            self.tracker.calculate_slopes(), np.array([], dtype=np.float64)
        )

    def test_add_hypotheses_initializes(self) -> None:
        self.tracker.add_hyp(2)
        self.assertEqual(self.tracker.total_size(), 2)
        self.assertEqual(self.tracker._evidence_buffer.shape, (2, 3))
        self.assertTrue(np.all(np.isnan(self.tracker._evidence_buffer)))
        self.assertTrue(np.all(self.tracker._hyp_age == 0))

    def test_update_correctly_shifts_and_sets_values(self) -> None:
        self.tracker.add_hyp(2)
        self.tracker.update(np.array([1.0, 2.0]))
        self.tracker.update(np.array([2.0, 3.0]))
        self.tracker.update(np.array([3.0, 4.0]))

        expected = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        np.testing.assert_array_equal(self.tracker._evidence_buffer, expected)
        np.testing.assert_array_equal(self.tracker._hyp_age, [3, 3])

    def test_update_more_than_window_size_slides_correctly(self) -> None:
        """Test that only the most recent values within window_size affect slope."""
        self.tracker.add_hyp(1)

        # Perform 5 updates; window_size is 3 so only the last 3 should be considered
        self.tracker.update(np.array([0.0]))
        self.tracker.update(np.array([3.0]))
        self.tracker.update(np.array([5.0]))
        self.tracker.update(np.array([4.0]))
        self.tracker.update(np.array([3.0]))

        # Final buffer should be [5.0, 4.0, 3.0]
        expected_buffer = np.array([[5.0, 4.0, 3.0]])
        np.testing.assert_array_equal(self.tracker._evidence_buffer, expected_buffer)

        # Slopes: (3.0 - 4.0) + (4.0 - 5.0) = (-1) + (-1) = -2 / 2 = -1.0
        slopes = self.tracker.calculate_slopes()
        self.assertAlmostEqual(slopes[0], -1.0)

    def test_update_raises_on_wrong_length(self) -> None:
        self.tracker.add_hyp(2)
        with self.assertRaises(ValueError):
            self.tracker.update(np.array([1.0]))

    def test_remove_hypotheses_removes_correct_indices(self) -> None:
        self.tracker.add_hyp(3)
        self.tracker.update(np.array([1.0, 2.0, 3.0]))
        self.tracker.remove_hyp(np.array([1]))
        self.assertEqual(self.tracker.total_size(), 2)
        np.testing.assert_array_equal(self.tracker._evidence_buffer[:, -1], [1.0, 3.0])

    def test_clear_hyp_removes_all_hypotheses(self) -> None:
        self.tracker.add_hyp(4)
        self.tracker.update(np.array([1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(self.tracker.total_size(), 4)

        self.tracker.clear_hyp()
        self.assertEqual(self.tracker.total_size(), 0)
        self.assertEqual(self.tracker._evidence_buffer.shape[0], 0)
        self.assertEqual(self.tracker._hyp_age.shape[0], 0)

    def test_calculate_slopes_correctly(self) -> None:
        self.tracker.add_hyp(1)
        self.tracker.update(np.array([1.0]))
        self.tracker.update(np.array([2.0]))
        self.tracker.update(np.array([3.0]))

        slopes = self.tracker.calculate_slopes()
        expected_slope = ((2.0 - 1.0) + (3.0 - 2.0)) / 2  # = 1.0
        self.assertAlmostEqual(slopes[0], expected_slope)

    def test_slope_is_invariant_to_channel_count_change(self) -> None:
        """Per-channel slope stays constant when the input channel count changes.

        Accumulated evidence rises 2.0 -> 3.0 with 2 channels, then 3.0 -> 4.5 with 3
        channels. The per-channel rate is 0.5/step throughout. Without normalization
        the reported slope would be 1.25; with per-channel normalization it is 0.5.
        """
        self.tracker.add_hyp(1)
        self.tracker.update(np.array([2.0]), num_channels=2)
        self.tracker.update(np.array([3.0]), num_channels=2)
        self.tracker.update(np.array([4.5]), num_channels=3)

        slopes = self.tracker.calculate_slopes()
        self.assertAlmostEqual(slopes[0], 0.5)

    def test_removable_indices_mask_matches_min_age(self) -> None:
        self.tracker.add_hyp(3)
        self.tracker._hyp_age[:] = [1, 2, 3]
        mask = self.tracker.removable_indices_mask()
        np.testing.assert_array_equal(mask, [False, True, True])

    def test_select_hypotheses_threshold_and_age(self) -> None:
        self.tracker.add_hyp(4)

        # slopes are [1, 0, -1, -1]
        self.tracker.update(np.array([1.0, 2.0, 3.0, 3.0]))
        self.tracker.update(np.array([2.0, 2.0, 2.0, 2.0]))
        self.tracker.update(np.array([3.0, 2.0, 1.0, 1.0]))

        # Force ages so only last hyp is too young to remove.
        self.tracker._hyp_age = np.array([3, 3, 3, 1], dtype=int)

        selection = self.tracker.select_hypotheses(slope_threshold=-0.5)

        # 0,1 have higher slopes, 3 is too young
        expected_keep = np.array([0, 1, 3], dtype=int)

        # lower slope than threshold (-1 < -0.5)
        expected_remove = np.array([2], dtype=int)

        np.testing.assert_array_equal(selection.ids_to_retain, expected_keep)
        np.testing.assert_array_equal(selection.ids_to_remove, expected_remove)

    def test_update_with_clamped_mask_preserves_slope_and_next_diff(self) -> None:
        tracker = EvidenceSlopeTracker(window_size=10, min_age=5)
        tracker.add_hyp(3)
        # Hyp 0 & 1 build +0.6/step slope; Hyp 2 is brand-new (1 sample -> NaN)
        tracker.update(np.array([1.0, 1.0, np.nan]))
        tracker.update(np.array([1.6, 1.6, np.nan]))
        tracker.update(np.array([2.2, 2.2, 5.0]))
        # Reset hyp 2's age to 1 to match newly added hyp
        tracker._hyp_age[2] = 1

        # Null step: hyp 0 & 2 clamped (unchanged evidence), hyp 1 penalized (-2.0)
        clamped_mask = np.array([True, False, True])
        tracker.update(
            np.array([2.2, 0.2, 5.0]), num_channels=1, clamped_mask=clamped_mask
        )

        slopes = tracker.calculate_slopes()
        # Hyp 0 keeps exact +0.6 slope; hyp 1 drops sharply; hyp 2 stays NaN
        self.assertAlmostEqual(slopes[0], 0.6, places=6)
        self.assertLess(slopes[1], 0.0)
        self.assertTrue(np.isnan(slopes[2]))
        np.testing.assert_array_equal(tracker.hyp_ages(), [3, 4, 1])

        # Next regular observation (+0.6 for hyp 0, +1.0 for hyp 2)
        tracker.update(np.array([2.8, 0.8, 6.0]), num_channels=1)
        slopes_after = tracker.calculate_slopes()
        self.assertAlmostEqual(slopes_after[0], 0.6, places=6)
        self.assertAlmostEqual(slopes_after[2], 1.0, places=6)
