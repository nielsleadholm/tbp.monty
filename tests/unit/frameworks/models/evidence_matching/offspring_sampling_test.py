# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import math
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from tbp.monty.cmp import AbsentAttendedPercept, Goal, Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models.evidence_matching.burst_sampling import (
    BurstSamplingHypothesesUpdater,
)
from tbp.monty.frameworks.models.evidence_matching.evidence_slope_tracker import (
    EvidenceSlopeTracker,
)
from tbp.monty.frameworks.models.evidence_matching.hypotheses import Hypotheses
from tbp.monty.frameworks.models.evidence_matching.hypotheses_updater import (
    DefaultHypothesesUpdater,
)
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.frameworks.models.evidence_matching.offspring_sampling import (
    OffspringHypothesisSampler,
    dog_radial_mean,
    dog_radial_mode,
    dog_radial_pdf,
    sample_dog_3d_offsets,
    sample_dog_radii,
    sample_dog_so3_rotations,
    sample_unit_sphere,
)
from tbp.monty.frameworks.models.goal_generation import EvidenceGoalGenerator
from tbp.monty.geometry import Rotation, SurfaceNormal, SurfacePoseVectors


def _geodesic_angles_deg(rotations: np.ndarray, base_matrix: np.ndarray) -> np.ndarray:
    """Compute geodesic angles (degrees) between each rotation and base_matrix.

    Returns:
        1D array of geodesic angles in degrees.
    """
    rel = rotations @ base_matrix.T
    traces = np.einsum("nii->n", rel)
    cos_theta = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
    return np.rad2deg(np.arccos(cos_theta))


def _make_sm_message(
    location: np.ndarray,
    hsv: np.ndarray | None = None,
    normal: np.ndarray | None = None,
    sender_id: str = "patch",
) -> Message:
    if normal is None:
        pose = np.eye(3)
    else:
        n = np.asarray(normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        ref = (
            np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        )
        u = np.cross(n, ref)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        pose = np.vstack([n, u, v])
    return Message(
        location=np.asarray(location, dtype=np.float64),
        morphological_features={
            "pose_vectors": SurfacePoseVectors(pose),
            "pose_fully_defined": True,
            "on_object": 1.0,
        },
        non_morphological_features={
            "hsv": (
                np.array([0.2, 0.8, 0.8])
                if hsv is None
                else np.asarray(hsv, dtype=np.float64)
            ),
            "principal_curvatures_log": np.array([0.0, 0.0]),
        },
        confidence=1.0,
        pass_message=True,
        sender_id=sender_id,
        sender_type="SM",
        process_features_in_lm=True,
    )


def _make_fake_goal(location: np.ndarray, sender_id: str) -> Goal:
    return Goal(
        location=np.asarray(location, dtype=np.float64),
        morphological_features={
            "pose_vectors": SurfaceNormal(np.array([1.0, 0.0, 0.0])),
            "pose_fully_defined": None,
            "on_object": 1,
        },
        non_morphological_features=None,
        confidence=1.0,
        pass_message=True,
        sender_id=sender_id,
        sender_type="GSG",
        process_features_in_lm=True,
        goal_tolerances=None,
    )


class DifferenceOfGaussiansDistributionTest(TestCase):
    def test_pdf_integrates_to_one_and_dips_to_zero_at_origin(self) -> None:
        sigma_outer, sigma_inner = 5.0, 1.0
        r = np.linspace(0.0, 40.0, 40_001)
        pdf = dog_radial_pdf(r, sigma_outer=sigma_outer, sigma_inner=sigma_inner)

        self.assertAlmostEqual(float(pdf[0]), 0.0, places=12)
        self.assertTrue(np.all(pdf >= 0.0))
        integral = float(np.trapezoid(pdf, r))
        self.assertAlmostEqual(integral, 1.0, places=4)

        # Peak matches analytical mode
        empirical_mode = float(r[int(np.argmax(pdf))])
        analytical_mode = dog_radial_mode(sigma_outer, sigma_inner)
        self.assertAlmostEqual(empirical_mode, analytical_mode, places=2)

    def test_truncated_pdf_integrates_to_one(self) -> None:
        r = np.linspace(0.0, math.pi, 10_001)
        pdf = dog_radial_pdf(
            r,
            sigma_outer=1.2,
            sigma_inner=0.3,
            max_radius=math.pi,
        )
        self.assertAlmostEqual(float(np.trapezoid(pdf, r)), 1.0, places=4)
        self.assertEqual(
            float(
                dog_radial_pdf(
                    np.array([math.pi + 0.1]),
                    sigma_outer=1.2,
                    sigma_inner=0.3,
                    max_radius=math.pi,
                )[0]
            ),
            0.0,
        )

    def test_sample_dog_radii_matches_mean_and_carves_out_center(self) -> None:
        rng = np.random.RandomState(42)
        sigma_outer, sigma_inner = 5.0, 1.0
        samples = sample_dog_radii(
            num_samples=40_000,
            sigma_outer=sigma_outer,
            sigma_inner=sigma_inner,
            rng=rng,
        )
        self.assertEqual(samples.shape, (40_000,))
        self.assertTrue(np.all(samples >= 0.0))

        expected_mean = dog_radial_mean(sigma_outer, sigma_inner)
        self.assertAlmostEqual(float(np.mean(samples)), expected_mean, delta=0.1)

        # Plain half-normal N+(0, 5) has ~15.9% of mass in [0, 1];
        # DoG with dip_weight=1.0 should have far fewer (< 4%) near zero.
        frac_near_zero = float(np.mean(samples < sigma_inner))
        self.assertLess(frac_near_zero, 0.04)

    def test_sample_dog_radii_validation_and_zero_samples(self) -> None:
        rng = np.random.RandomState(0)
        empty = sample_dog_radii(0, sigma_outer=5.0, sigma_inner=1.0, rng=rng)
        self.assertEqual(empty.shape, (0,))

        with self.assertRaises(ValueError):
            sample_dog_radii(-1, sigma_outer=5.0, sigma_inner=1.0, rng=rng)
        with self.assertRaises(ValueError):
            sample_dog_radii(10, sigma_outer=1.0, sigma_inner=1.0, rng=rng)
        with self.assertRaises(ValueError):
            sample_dog_radii(10, sigma_outer=1.0, sigma_inner=2.0, rng=rng)
        with self.assertRaises(ValueError):
            sample_dog_radii(
                10, sigma_outer=5.0, sigma_inner=1.0, rng=rng, dip_weight=1.5
            )

    def test_sample_unit_sphere_are_unit_vectors(self) -> None:
        rng = np.random.RandomState(7)
        dirs = sample_unit_sphere(1000, rng)
        self.assertEqual(dirs.shape, (1000, 3))
        norms = np.linalg.norm(dirs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)
        # Roughly isotropic (mean close to 0)
        np.testing.assert_allclose(np.mean(dirs, axis=0), 0.0, atol=0.1)

    def test_sample_dog_3d_offsets(self) -> None:
        rng = np.random.RandomState(123)
        offsets = sample_dog_3d_offsets(
            num_samples=20_000,
            sigma_outer=0.005,
            sigma_inner=0.001,
            rng=rng,
        )
        self.assertEqual(offsets.shape, (20_000, 3))
        dists = np.linalg.norm(offsets, axis=1)
        expected_mean = dog_radial_mean(0.005, 0.001)
        self.assertAlmostEqual(float(np.mean(dists)), expected_mean, delta=0.0002)
        np.testing.assert_allclose(np.mean(offsets, axis=0), 0.0, atol=0.0003)

    def test_sample_dog_so3_rotations_are_valid_and_follow_dog(self) -> None:
        rng = np.random.RandomState(99)
        base_rot = Rotation.from_euler("xyz", [25.0, -40.0, 110.0], degrees=True)
        base_mat = base_rot.as_matrix()

        rotations = sample_dog_so3_rotations(
            base_rotation=base_rot,
            num_samples=5_000,
            sigma_outer_deg=5.0,
            sigma_inner_deg=1.0,
            rng=rng,
        )
        self.assertEqual(rotations.shape, (5_000, 3, 3))

        # Every sampled matrix must be a proper SO(3) rotation (R^T R = I, det = +1)
        gram = np.einsum("nij,nkj->nik", rotations, rotations)
        np.testing.assert_allclose(
            gram, np.broadcast_to(np.eye(3), (5_000, 3, 3)), atol=1e-10
        )
        dets = np.linalg.det(rotations)
        np.testing.assert_allclose(dets, 1.0, atol=1e-10)

        angles_deg = _geodesic_angles_deg(rotations, base_mat)
        expected_mean_deg = dog_radial_mean(5.0, 1.0)
        self.assertAlmostEqual(float(np.mean(angles_deg)), expected_mean_deg, delta=0.2)
        self.assertLess(float(np.mean(angles_deg < 1.0)), 0.04)

    def test_offspring_sampler_defaults_and_output(self) -> None:
        sampler = OffspringHypothesisSampler()
        self.assertEqual(sampler.num_offspring, 50)
        self.assertEqual(sampler.rotation_sigma_outer_deg, 5.0)
        self.assertEqual(sampler.rotation_sigma_inner_deg, 1.0)
        self.assertEqual(sampler.location_sigma_outer, 0.0025)
        self.assertEqual(sampler.location_sigma_inner, 0.0005)

        rng = np.random.RandomState(42)
        mlh_loc = np.array([0.02, -0.01, 0.03])
        mlh_rot = Rotation.from_euler("xyz", [10.0, 20.0, 30.0], degrees=True)
        hyps = sampler.sample(
            mlh_location=mlh_loc,
            mlh_rotation=mlh_rot,
            initial_evidence=8.0,
            rng=rng,
        )
        self.assertEqual(hyps.count, 50)
        self.assertEqual(hyps.locations.shape, (50, 3))
        self.assertEqual(hyps.poses.shape, (50, 3, 3))
        np.testing.assert_allclose(hyps.evidence, 8.0)
        self.assertFalse(np.any(hyps.possible))

        # Determinism with same seed
        hyps_repeat = sampler.sample(
            mlh_location=mlh_loc,
            mlh_rotation=mlh_rot,
            initial_evidence=8.0,
            rng=np.random.RandomState(42),
        )
        np.testing.assert_array_equal(hyps.locations, hyps_repeat.locations)
        np.testing.assert_array_equal(hyps.poses, hyps_repeat.poses)

        # Zero offspring returns empty Hypotheses
        empty_sampler = OffspringHypothesisSampler(num_offspring=0)
        empty_hyps = empty_sampler.sample(mlh_loc, mlh_rot, 8.0, rng)
        self.assertEqual(empty_hyps.count, 0)


class OffspringSlopeTrackerAndUpdaterTest(TestCase):
    def test_tracker_add_hyp_with_initial_evidence_computes_slope(self) -> None:
        tracker = EvidenceSlopeTracker(window_size=5, min_age=3)
        tracker.add_hyp(2)
        tracker.update(np.array([10.0, 4.0]), num_channels=1)

        # Append 3 offspring seeded at evidence 8.0 (MLH 10.0 - 2.0)
        tracker.add_hyp_with_initial_evidence(np.array([8.0, 8.0, 8.0]))
        self.assertEqual(tracker.total_size(), 5)
        np.testing.assert_array_equal(tracker.hyp_ages(), np.array([1, 1, 1, 1, 1]))
        # Offspring have only 1 value so far -> NaN slope (no finite diff yet)
        self.assertTrue(np.all(np.isnan(tracker.calculate_slopes()[2:])))

        # Next step: offspring get +2.0, 0.0, -1.0
        tracker.update(np.array([12.0, 4.0, 10.0, 8.0, 7.0]), num_channels=1)
        slopes = tracker.calculate_slopes()
        np.testing.assert_allclose(slopes, np.array([2.0, 0.0, 2.0, 0.0, -1.0]))
        np.testing.assert_array_equal(tracker.hyp_ages(), np.array([2, 2, 2, 2, 2]))

    def test_burst_updater_add_hypotheses_keeps_tracker_in_sync(self) -> None:
        updater = BurstSamplingHypothesesUpdater(
            feature_weights={},
            graph_memory=Mock(),
            max_match_distance=0.01,
            tolerances={},
            evidence_threshold_config="all",
        )
        base = Hypotheses(
            evidence=np.array([10.0, 6.0]),
            locations=np.zeros((2, 3)),
            poses=np.broadcast_to(np.eye(3), (2, 3, 3)).copy(),
            possible=np.array([False, False]),
        )
        offspring = Hypotheses(
            evidence=np.array([8.0, 8.0, 8.0]),
            locations=np.ones((3, 3)) * 0.002,
            poses=np.broadcast_to(np.eye(3), (3, 3, 3)).copy(),
            possible=np.array([False, False, False]),
        )
        combined = updater.add_hypotheses(base, offspring, graph_id="obj0")
        self.assertEqual(combined.count, 5)
        self.assertEqual(updater.evidence_slope_trackers["obj0"].total_size(), 5)

    def test_default_updater_add_hypotheses_appends(self) -> None:
        updater = DefaultHypothesesUpdater(
            feature_weights={},
            graph_memory=Mock(),
            max_match_distance=0.01,
            tolerances={},
        )
        base = Hypotheses(
            evidence=np.array([10.0]),
            locations=np.zeros((1, 3)),
            poses=np.eye(3)[np.newaxis, ...],
            possible=np.array([False]),
        )
        offspring = Hypotheses(
            evidence=np.array([8.0, 8.0]),
            locations=np.ones((2, 3)) * 0.002,
            poses=np.broadcast_to(np.eye(3), (2, 3, 3)).copy(),
            possible=np.array([False, False]),
        )
        combined = updater.add_hypotheses(base, offspring, graph_id="obj0")
        self.assertEqual(combined.count, 3)


class EvidenceGraphLMOffspringIntegrationTest(TestCase):
    _STEM_NODES = (
        (np.array([0.0, 0.00, 0.0]), np.array([0.05, 0.9, 0.9])),
        (np.array([0.0, 0.01, 0.0]), np.array([0.30, 0.9, 0.9])),
        (np.array([0.0, 0.02, 0.0]), np.array([0.55, 0.9, 0.9])),
        (np.array([0.0, 0.03, 0.0]), np.array([0.80, 0.9, 0.9])),
    )

    def _build_lm_with_bar_object(
        self,
        *,
        sample_offspring_on_goal: bool,
        num_offspring: int = 50,
        rotation_sigma_outer_deg: float = 5.0,
        rotation_sigma_inner_deg: float = 1.0,
        location_sigma_outer: float = 0.005,
        location_sigma_inner: float = 0.001,
        gsg: EvidenceGoalGenerator | None = None,
        initial_possible_poses: str | list[list[float]] = "informed",
    ) -> EvidenceGraphLM:
        lm = EvidenceGraphLM(
            max_match_distance=0.01,
            tolerances={
                "patch": {
                    "hsv": np.array([0.05, 0.2, 0.2]),
                    "principal_curvatures_log": np.ones(2),
                }
            },
            feature_weights={
                "patch": {
                    "hsv": np.array([1.0, 0.0, 0.0]),
                    "pose_vectors": np.ones(3),
                    "principal_curvatures_log": np.zeros(2),
                }
            },
            evidence_threshold_config="all",
            max_graph_size=0.3,
            num_model_voxels_per_dim=100,
            use_multithreading=False,
            gsg=gsg,
            hypotheses_updater_class=BurstSamplingHypothesesUpdater,
            hypotheses_updater_args={
                "initial_possible_poses": initial_possible_poses,
                "sampling_multiplier": 2.0,
                "deletion_trigger_slope": -np.inf,
                "sampling_burst_duration": 1,
                "burst_trigger_slope": -np.inf,
                "max_nneighbors": 3,
                "include_telemetry": True,
            },
            sample_offspring_on_goal=sample_offspring_on_goal,
            num_offspring=num_offspring,
            offspring_rotation_sigma_outer_deg=rotation_sigma_outer_deg,
            offspring_rotation_sigma_inner_deg=rotation_sigma_inner_deg,
            offspring_location_sigma_outer=location_sigma_outer,
            offspring_location_sigma_inner=location_sigma_inner,
        )
        # Learn a 4-node stem object ("new_object0") with distinct colors per node
        ctx = RuntimeContext(rng=np.random.RandomState(0))
        lm.mode = ExperimentMode.TRAIN
        for loc, hsv in self._STEM_NODES:
            lm.exploratory_step(ctx, [_make_sm_message(loc, hsv=hsv)])
        lm.detected_object = "new_object0"
        lm.detected_rotation_r = None
        lm.buffer.stats["detected_location_rel_body"] = lm.buffer.current_location()
        lm.update_ltm_from_stm()
        lm.mode = ExperimentMode.EVAL
        lm.reset_stm()
        lm.init_from_ltm()
        return lm

    def test_offspring_only_added_when_goal_is_emitted_and_flag_enabled(self) -> None:
        gsg = EvidenceGoalGenerator(min_post_goal_success_steps=np.inf)
        lm = self._build_lm_with_bar_object(
            sample_offspring_on_goal=True,
            num_offspring=25,
            gsg=gsg,
        )
        ctx = RuntimeContext(rng=np.random.RandomState(42))

        # Step 0 & Step 1: no goal emitted -> no offspring spawned
        for loc, hsv in self._STEM_NODES[:2]:
            lm.matching_step(ctx, [_make_sm_message(loc, hsv=hsv)])
        count_before_goal = lm._hypotheses["new_object0"].count
        self.assertEqual(gsg.output_goals(), [])
        self.assertGreater(count_before_goal, 0)
        self.assertNotIn(
            "offspring_added_ids", lm.hypotheses_updater_telemetry["new_object0"]
        )

        # Force GSG to emit a hypothesis-testing goal on step 2
        fake_goal = _make_fake_goal(
            np.array([0.0, 0.04, 0.0]), sender_id=lm.learning_module_id
        )
        gsg._check_need_new_output_goal = lambda *_args, **_kwargs: True  # type: ignore[method-assign]
        gsg._generate_goal = lambda *_args, **_kwargs: fake_goal  # type: ignore[method-assign]

        loc2, hsv2 = self._STEM_NODES[2]
        lm.matching_step(ctx, [_make_sm_message(loc2, hsv=hsv2)])
        hyps = lm._hypotheses["new_object0"]
        self.assertEqual(hyps.count, count_before_goal + 25)

        # Offspring start with evidence = MLH - 2.0 (1 pose + 1 feature)
        mlh = lm._get_current_mlh()
        offspring_evidence = hyps.evidence[-25:]
        np.testing.assert_allclose(offspring_evidence, mlh["evidence"] - 2.0)
        self.assertFalse(np.any(hyps.possible[-25:]))

        # Slope tracker stays in sync with hypothesis count
        tracker = lm.hypotheses_updater.evidence_slope_trackers["new_object0"]
        self.assertEqual(tracker.total_size(), hyps.count)

        # Telemetry records the newly added offspring ids
        tel = lm.hypotheses_updater_telemetry["new_object0"]
        self.assertIn("offspring_added_ids", tel)
        self.assertEqual(len(tel["offspring_added_ids"]), 25)
        self.assertEqual(len(tel["ages"]), hyps.count)

    def test_offspring_not_added_when_flag_disabled(self) -> None:
        gsg = EvidenceGoalGenerator(min_post_goal_success_steps=np.inf)
        lm = self._build_lm_with_bar_object(
            sample_offspring_on_goal=False,
            num_offspring=25,
            gsg=gsg,
        )
        ctx = RuntimeContext(rng=np.random.RandomState(42))

        for loc, hsv in self._STEM_NODES[:2]:
            lm.matching_step(ctx, [_make_sm_message(loc, hsv=hsv)])
        count_before_goal = lm._hypotheses["new_object0"].count

        fake_goal = _make_fake_goal(
            np.array([0.0, 0.04, 0.0]), sender_id=lm.learning_module_id
        )
        gsg._check_need_new_output_goal = lambda *_args, **_kwargs: True  # type: ignore[method-assign]
        gsg._generate_goal = lambda *_args, **_kwargs: fake_goal  # type: ignore[method-assign]

        loc2, hsv2 = self._STEM_NODES[2]
        lm.matching_step(ctx, [_make_sm_message(loc2, hsv=hsv2)])
        self.assertEqual(lm._hypotheses["new_object0"].count, count_before_goal)

    def test_offspring_are_punished_by_absent_attended_percept_and_survivors_continue(
        self,
    ) -> None:
        """Verify offspring undergo normal absent-attended-percept culling/penalization.

        When the true MLH is slightly misaligned and gets culled by an absent
        attended percept near the object boundary, offspring predicting a surface
        are also culled/penalized while offspring outside the model survive and
        keep high evidence so recognition can continue.
        """
        gsg = EvidenceGoalGenerator(min_post_goal_success_steps=np.inf)
        lm = self._build_lm_with_bar_object(
            sample_offspring_on_goal=True,
            num_offspring=50,
            rotation_sigma_outer_deg=5.0,
            rotation_sigma_inner_deg=1.0,
            location_sigma_outer=0.005,
            location_sigma_inner=0.001,
            gsg=gsg,
            initial_possible_poses=[[0.0, 0.0, 0.0]],
        )
        ctx = RuntimeContext(rng=np.random.RandomState(7))

        # Steps 0..3: traverse the stem so the aligned MLH pulls far ahead
        for loc, hsv in [
            self._STEM_NODES[0],
            self._STEM_NODES[1],
            self._STEM_NODES[2],
            self._STEM_NODES[1],
        ]:
            lm.matching_step(ctx, [_make_sm_message(loc, hsv=hsv)])

        # Step 4: observe node 2 and emit a hypothesis-testing goal -> spawns 50
        # offspring around the MLH (at y=0.02, identity rotation).
        fake_goal = _make_fake_goal(
            np.array([0.0, 0.033, 0.0]), sender_id=lm.learning_module_id
        )
        gsg._check_need_new_output_goal = lambda *_args, **_kwargs: True  # type: ignore[method-assign]
        gsg._generate_goal = lambda *_args, **_kwargs: fake_goal  # type: ignore[method-assign]

        loc2, hsv2 = self._STEM_NODES[2]
        lm.matching_step(ctx, [_make_sm_message(loc2, hsv=hsv2)])
        pre_absent_hyps = lm._hypotheses["new_object0"]
        pre_absent_count = pre_absent_hyps.count
        pre_absent_mlh_id = int(lm._get_current_mlh()["mlh_id"])
        pre_absent_mlh_ev = float(lm._get_current_mlh()["evidence"])

        # Disable further goal generation before the absent-attended-percept step
        gsg._check_need_new_output_goal = lambda *_args, **_kwargs: False  # type: ignore[method-assign]

        # Step 5: Receive an AbsentAttendedPercept just past the stem tip at y=0.032.
        # Displacement is +0.012 in y: the MLH lands at y=0.032, which is 2 mm
        # from the tip node (y=0.03) <= cull_radius (voxel_size / 2 = 2.5 mm),
        # so the MLH is CULLED. Offspring whose displaced locations land
        # <= 2.5 mm from the tip are also culled, while offspring pushed
        # >= 10 mm away are clamped at mlh_ev - 2.0.
        absent_percept = AbsentAttendedPercept(
            location=np.array([0.0, 0.032, 0.0]),
            sender_id="patch",
            info={"voxel_size": 0.005},
        )
        lm.matching_step(ctx, [absent_percept])

        post_absent_hyps = lm._hypotheses["new_object0"]
        tel = lm.hypotheses_updater_telemetry["new_object0"]

        # Both the original MLH and surface-predicting offspring were culled
        removed_ids = tel["absent_attended_percept_removed_ids"]
        self.assertIn(pre_absent_mlh_id, removed_ids)
        culled_offspring = removed_ids[removed_ids >= pre_absent_count - 50]
        self.assertGreater(len(culled_offspring), 0)
        self.assertLess(post_absent_hyps.count, pre_absent_count)

        # Clamped offspring rescue the object with evidence = pre_absent_mlh_ev - 2.0
        self.assertGreater(post_absent_hyps.count, 0)
        self.assertAlmostEqual(
            float(np.max(post_absent_hyps.evidence)),
            pre_absent_mlh_ev - 2.0,
            places=5,
        )
        # Tracker stays synchronized after culling
        tracker = lm.hypotheses_updater.evidence_slope_trackers["new_object0"]
        self.assertEqual(tracker.total_size(), post_absent_hyps.count)

        # Step 4: Return to node 2 (y=0.02) and verify surviving offspring keep matching
        lm.matching_step(ctx, [_make_sm_message(loc2, hsv=hsv2)])
        self.assertEqual(tracker.total_size(), lm._hypotheses["new_object0"].count)
        self.assertGreater(
            float(lm._get_current_mlh()["evidence"]),
            pre_absent_mlh_ev - 2.0,
        )
