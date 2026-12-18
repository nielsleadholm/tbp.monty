# Copyright 2025-2026 Thousand Brains Project
# Copyright 2023-2024 Numenta Inc.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np

from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.experiments.monty_experiment import (
    MontyExperiment,
    PreEpisodeResult,
)

__all__ = ["MontyObjectRecognitionExperiment", "wrong_compositional_object"]
logger = logging.getLogger(__name__)

LOGOS = ("tbp", "numenta")


def _split_logo(object_name: str) -> tuple[tuple[str, ...], str | None]:
    """Split an object name into its shape and its logo.

    E.g. "024_mug_tbp_horz" is the shape ("mug", "horz") with the logo "tbp", and
    "023_mug" the shape ("mug",) without a logo.

    Returns:
        The tokens of the name other than its numeric prefix and its logo, and the
        logo (None if the object has no logo).
    """
    tokens = object_name.split("_")
    if tokens[0].isdigit():
        tokens = tokens[1:]
    logos = [token for token in tokens if token in LOGOS]
    shape = tuple(token for token in tokens if token not in LOGOS)
    return shape, logos[0] if logos else None


def wrong_compositional_object(
    target: str, object_names: Iterable[str], rng: np.random.RandomState
) -> str | None:
    """Pick an object with the target's shape but a logo other than the target's.

    For a target with a logo, this is the object with the same shape (including
    its orientation) and the other logo, e.g. "026_mug_numenta_horz" for
    "024_mug_tbp_horz". For a target without a logo, it is one of the objects
    with a logo whose shape begins with the target's, sampled uniformly, e.g. one
    of the mugs with either logo, either horizontal or vertical, for "023_mug".

    Args:
        target: Name of the target object.
        object_names: Names of the objects to pick from.
        rng: Random number generator to sample with.

    Returns:
        The name of the picked object, or None if no object qualifies.
    """
    target_shape, target_logo = _split_logo(target)
    candidates = []
    for name in sorted(object_names):
        shape, logo = _split_logo(name)
        if logo is None or logo == target_logo:
            continue
        if target_logo is None:
            same_shape = shape[: len(target_shape)] == target_shape
        else:
            same_shape = shape == target_shape
        if same_shape:
            candidates.append(name)
    if not candidates:
        return None
    return candidates[rng.randint(len(candidates))]


class MontyObjectRecognitionExperiment(MontyExperiment):
    """Experiment customized for object-pose recognition with a single object.

    Adds additional logging of the target object and pose for each episode and
    specific terminal states for object recognition. It also adds code for
    handling a matching and an exploration phase during each episode when training.

    When evaluating, the hypotheses of LMs can be biased towards the wrong
    compositional object at the start of each episode, with the optional
    `compositional_bias` config: a mapping from LM ID to the evidence added to
    every hypothesis of the object picked by `wrong_compositional_object` for the
    episode's target (e.g. the mug with the Numenta logo when the target is the
    mug with the TBP logo).

    Note that this experiment assumes a particular model configuration in order
    for the show_observations method to work: a zoomed-out "view_finder"
    RGBA sensor and an up-close "patch" depth sensor.
    """

    def __init__(self, config) -> None:
        super().__init__(config)
        self.compositional_bias: dict[str, float] = dict(
            config.get("compositional_bias") or {}
        )

    def pre_episode(self) -> PreEpisodeResult:
        result = super().pre_episode()

        # Pass the primary target object and the mapping from semantic IDs to labels
        # to the Monty model for logging and reporting evaluation results.
        if hasattr(self.env_interface, "semantic_id_to_label"):
            self.model.fixme_set_ground_truth(
                self.env_interface.primary_target,
                self.env_interface.semantic_id_to_label,
            )
        else:
            self.model.fixme_set_ground_truth(self.env_interface.primary_target)

        if (
            result.proceed
            and self.compositional_bias
            and self.experiment_mode is ExperimentMode.EVAL
        ):
            self._inject_compositional_bias()

        return result

    def _inject_compositional_bias(self) -> None:
        """Bias the configured LMs towards the wrong compositional object.

        Sampled with its own generator, seeded with the episode seed, so that the
        bias does not change the random draws of the environment.

        Raises:
            ValueError: If a configured LM ID is not one of the model's LMs.
        """
        target = self.env_interface.primary_target.object_name
        rng = np.random.RandomState(self._rng_seed_history[-1])
        lms = {lm.learning_module_id: lm for lm in self.model.learning_modules}
        for lm_id, evidence in self.compositional_bias.items():
            if lm_id not in lms:
                raise ValueError(f"compositional_bias names an unknown LM {lm_id}")
            lm = lms[lm_id]
            biased_object = wrong_compositional_object(
                target, lm.get_all_known_object_ids(), rng
            )
            if biased_object is None:
                logger.info(f"No compositional bias for {target} in {lm_id}")
                continue
            logger.info(
                f"Compositional bias: {lm_id} starts with {evidence} evidence for "
                f"{biased_object} (target {target})"
            )
            lm.set_prior_evidence({biased_object: float(evidence)})
