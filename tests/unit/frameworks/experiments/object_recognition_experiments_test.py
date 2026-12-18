# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections import Counter
from unittest import TestCase

import numpy as np

from tbp.monty.frameworks.experiments.object_recognition_experiments import (
    wrong_compositional_object,
)

OBJECTS = [
    "001_cube",
    "002_cube_tbp",
    "004_cube_numenta",
    "011_cylinder",
    "012_cylinder_tbp_horz",
    "014_cylinder_numenta_horz",
    "013_cylinder_tbp_vert",
    "015_cylinder_numenta_vert",
    "023_mug",
    "024_mug_tbp_horz",
    "026_mug_numenta_horz",
    "025_mug_tbp_vert",
    "027_mug_numenta_vert",
]


class WrongCompositionalObjectTest(TestCase):
    def pick(self, target, seed=0):
        return wrong_compositional_object(target, OBJECTS, np.random.RandomState(seed))

    def test_swaps_the_logo_keeping_the_shape_and_orientation(self) -> None:
        self.assertEqual(self.pick("024_mug_tbp_horz"), "026_mug_numenta_horz")
        self.assertEqual(self.pick("026_mug_numenta_horz"), "024_mug_tbp_horz")
        self.assertEqual(
            self.pick("013_cylinder_tbp_vert"), "015_cylinder_numenta_vert"
        )
        self.assertEqual(self.pick("002_cube_tbp"), "004_cube_numenta")

    def test_picks_any_logo_variant_of_an_object_without_a_logo(self) -> None:
        picks = Counter(self.pick("023_mug", seed) for seed in range(200))

        self.assertEqual(
            set(picks),
            {
                "024_mug_tbp_horz",
                "026_mug_numenta_horz",
                "025_mug_tbp_vert",
                "027_mug_numenta_vert",
            },
        )
        self.assertEqual(
            {self.pick("001_cube", seed) for seed in range(50)},
            {"002_cube_tbp", "004_cube_numenta"},
        )

    def test_returns_none_without_a_variant_with_another_logo(self) -> None:
        self.assertIsNone(self.pick("016_sphere"))
        self.assertIsNone(
            wrong_compositional_object(
                "024_mug_tbp_horz",
                ["023_mug", "024_mug_tbp_horz"],
                np.random.RandomState(0),
            )
        )
