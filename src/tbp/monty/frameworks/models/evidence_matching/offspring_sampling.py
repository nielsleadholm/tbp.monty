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
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import erf

from tbp.monty.frameworks.models.evidence_matching.hypotheses import Hypotheses
from tbp.monty.geometry import Rotation

_MAX_REJECTION_ITERATIONS = 10_000


def _validate_dog_params(
    sigma_outer: float,
    sigma_inner: float,
    dip_weight: float,
    max_radius: float | None = None,
) -> None:
    """Validate parameters for the radial Difference-of-Gaussians distribution.

    Raises:
        ValueError: If any parameter is outside its valid domain.
    """
    if sigma_outer <= 0:
        raise ValueError(f"sigma_outer must be > 0, got {sigma_outer}")
    if sigma_inner <= 0:
        raise ValueError(f"sigma_inner must be > 0, got {sigma_inner}")
    if sigma_inner >= sigma_outer:
        raise ValueError(
            f"sigma_inner ({sigma_inner}) must be strictly less than "
            f"sigma_outer ({sigma_outer})"
        )
    if not (0.0 <= dip_weight <= 1.0):
        raise ValueError(f"dip_weight must be in [0, 1], got {dip_weight}")
    if max_radius is not None and max_radius <= 0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")


def dog_radial_pdf(
    radii: npt.NDArray[np.float64],
    sigma_outer: float,
    sigma_inner: float,
    dip_weight: float = 1.0,
    max_radius: float | None = None,
) -> npt.NDArray[np.float64]:
    """Evaluate the normalized 1D radial Difference-of-Gaussians PDF on ``r >= 0``.

    The unnormalized density is::

        f(r) = exp(-r^2 / (2 * sigma_outer^2))
               - dip_weight * exp(-r^2 / (2 * sigma_inner^2))

    With ``dip_weight = 1.0`` (default), ``f(0) = 0`` so sampling avoids
    producing offspring nearly identical to the parent MLH, rising steeply over
    ``~sigma_inner`` and decaying as a Gaussian of width ``sigma_outer``.

    Args:
        radii: Non-negative radii at which to evaluate the PDF.
        sigma_outer: Standard deviation of the outer Gaussian envelope.
        sigma_inner: Standard deviation of the inner subtracted Gaussian
            (controls the width of the central dip).
        dip_weight: Depth of the central dip in ``[0, 1]``. Defaults to ``1.0``
            (zero density at ``r = 0``).
        max_radius: Optional upper truncation bound (e.g. ``pi`` for SO(3)
            geodesic rotation angles).

    Returns:
        Normalized PDF values with the same shape as ``radii``.
    """
    _validate_dog_params(sigma_outer, sigma_inner, dip_weight, max_radius)
    r = np.asarray(radii, dtype=np.float64)
    unnorm = np.exp(-0.5 * (r / sigma_outer) ** 2) - dip_weight * np.exp(
        -0.5 * (r / sigma_inner) ** 2
    )
    valid = r >= 0.0
    if max_radius is not None:
        valid = valid & (r <= max_radius)
        norm = math.sqrt(math.pi / 2.0) * (
            sigma_outer * float(erf(max_radius / (math.sqrt(2.0) * sigma_outer)))
            - dip_weight
            * sigma_inner
            * float(erf(max_radius / (math.sqrt(2.0) * sigma_inner)))
        )
    else:
        norm = math.sqrt(math.pi / 2.0) * (sigma_outer - dip_weight * sigma_inner)
    return np.where(valid, unnorm / norm, 0.0)


def dog_radial_mode(
    sigma_outer: float,
    sigma_inner: float,
    dip_weight: float = 1.0,
) -> float:
    """Return the analytical mode of the radial DoG PDF on ``r >= 0``."""
    _validate_dog_params(sigma_outer, sigma_inner, dip_weight)
    ratio = dip_weight * (sigma_outer / sigma_inner) ** 2
    if ratio <= 1.0:
        return 0.0
    inv_diff = (1.0 / sigma_inner**2) - (1.0 / sigma_outer**2)
    return math.sqrt(2.0 * math.log(ratio) / inv_diff)


def dog_radial_mean(
    sigma_outer: float,
    sigma_inner: float,
    dip_weight: float = 1.0,
) -> float:
    """Return the analytical mean of the untruncated radial DoG PDF on ``r >= 0``."""
    _validate_dog_params(sigma_outer, sigma_inner, dip_weight)
    return (
        math.sqrt(2.0 / math.pi)
        * (sigma_outer**2 - dip_weight * sigma_inner**2)
        / (sigma_outer - dip_weight * sigma_inner)
    )


def sample_dog_radii(
    num_samples: int,
    sigma_outer: float,
    sigma_inner: float,
    rng: np.random.RandomState,
    dip_weight: float = 1.0,
    max_radius: float | None = None,
) -> npt.NDArray[np.float64]:
    """Draw exact samples from the radial Difference-of-Gaussians distribution.

    Uses vectorized rejection sampling against the half-normal proposal
    ``|N(0, sigma_outer^2)|``. The acceptance probability at radius ``r`` is::

        1 - dip_weight * exp(-0.5 * r^2 * (1/sigma_inner^2 - 1/sigma_outer^2))

    Args:
        num_samples: Number of radii to draw.
        sigma_outer: Outer Gaussian standard deviation.
        sigma_inner: Inner subtracted Gaussian standard deviation.
        rng: Random number generator.
        dip_weight: Central dip depth in ``[0, 1]``. Defaults to ``1.0``.
        max_radius: Optional upper truncation bound.

    Returns:
        1D array of sampled radii, shape ``(num_samples,)``.

    Raises:
        ValueError: If ``num_samples < 0`` or DoG parameters are invalid.
        RuntimeError: If rejection sampling fails to converge.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    _validate_dog_params(sigma_outer, sigma_inner, dip_weight, max_radius)
    if num_samples == 0:
        return np.empty(0, dtype=np.float64)

    inv_var_diff = (1.0 / sigma_inner**2) - (1.0 / sigma_outer**2)
    expected_accept = max(1.0 - dip_weight * (sigma_inner / sigma_outer), 0.05)

    collected: list[npt.NDArray[np.float64]] = []
    remaining = num_samples
    for _ in range(_MAX_REJECTION_ITERATIONS):
        batch_size = max(math.ceil(remaining / expected_accept * 1.5), 16)
        candidates = np.abs(rng.normal(0.0, sigma_outer, size=batch_size))
        accept_prob = 1.0 - dip_weight * np.exp(-0.5 * (candidates**2) * inv_var_diff)
        u = rng.uniform(0.0, 1.0, size=batch_size)
        mask = u < accept_prob
        if max_radius is not None:
            mask &= candidates <= max_radius
        accepted = candidates[mask]
        if accepted.size > 0:
            if accepted.size >= remaining:
                collected.append(accepted[:remaining])
                remaining = 0
                break
            collected.append(accepted)
            remaining -= accepted.size

    if remaining > 0:
        raise RuntimeError(
            "Difference-of-Gaussians rejection sampling exceeded maximum iterations."
        )
    return np.concatenate(collected).astype(np.float64, copy=False)


def sample_unit_sphere(
    num_samples: int,
    rng: np.random.RandomState,
) -> npt.NDArray[np.float64]:
    """Sample unit vectors uniformly on the 2-sphere ``S^2``.

    Args:
        num_samples: Number of unit vectors to draw.
        rng: Random number generator.

    Returns:
        Array of shape ``(num_samples, 3)`` with unit L2 norm rows.

    Raises:
        ValueError: If ``num_samples < 0``.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    if num_samples == 0:
        return np.empty((0, 3), dtype=np.float64)

    vecs = rng.normal(0.0, 1.0, size=(num_samples, 3))
    norms = np.linalg.norm(vecs, axis=1)
    degenerate = norms < 1e-12
    while np.any(degenerate):
        n_bad = int(np.sum(degenerate))
        vecs[degenerate] = rng.normal(0.0, 1.0, size=(n_bad, 3))
        norms = np.linalg.norm(vecs, axis=1)
        degenerate = norms < 1e-12
    return (vecs / norms[:, np.newaxis]).astype(np.float64, copy=False)


def sample_dog_3d_offsets(
    num_samples: int,
    sigma_outer: float,
    sigma_inner: float,
    rng: np.random.RandomState,
    dip_weight: float = 1.0,
) -> npt.NDArray[np.float64]:
    """Sample isotropic 3D translation offsets with DoG-distributed magnitudes.

    Each offset has a uniformly random direction on ``S^2`` and an L2 magnitude
    drawn from the radial DoG distribution.

    Args:
        num_samples: Number of 3D offset vectors to draw.
        sigma_outer: Outer Gaussian standard deviation (meters).
        sigma_inner: Inner Gaussian standard deviation (meters).
        rng: Random number generator.
        dip_weight: Central dip depth in ``[0, 1]``. Defaults to ``1.0``.

    Returns:
        Array of 3D offsets, shape ``(num_samples, 3)``.
    """
    if num_samples == 0:
        _validate_dog_params(sigma_outer, sigma_inner, dip_weight)
        return np.empty((0, 3), dtype=np.float64)
    radii = sample_dog_radii(
        num_samples=num_samples,
        sigma_outer=sigma_outer,
        sigma_inner=sigma_inner,
        rng=rng,
        dip_weight=dip_weight,
    )
    directions = sample_unit_sphere(num_samples=num_samples, rng=rng)
    return radii[:, np.newaxis] * directions


def sample_dog_so3_rotations(
    base_rotation: Rotation | npt.NDArray[np.float64],
    num_samples: int,
    sigma_outer_deg: float,
    sigma_inner_deg: float,
    rng: np.random.RandomState,
    dip_weight: float = 1.0,
) -> npt.NDArray[np.float64]:
    """Sample SO(3) rotation matrices in a DoG halo around ``base_rotation``.

    Each sample composes ``base_rotation`` with an isotropic axis-angle
    perturbation whose geodesic angle ``theta in [0, pi]`` is drawn from the
    radial DoG distribution and whose rotation axis is uniform on ``S^2``.

    Args:
        base_rotation: Parent rotation as a ``Rotation`` or ``(3, 3)`` matrix.
        num_samples: Number of perturbed rotation matrices to draw.
        sigma_outer_deg: Outer Gaussian standard deviation in degrees.
        sigma_inner_deg: Inner Gaussian standard deviation in degrees.
        rng: Random number generator.
        dip_weight: Central dip depth in ``[0, 1]``. Defaults to ``1.0``.

    Returns:
        Array of SO(3) rotation matrices, shape ``(num_samples, 3, 3)``.
    """
    sigma_outer_rad = math.radians(sigma_outer_deg)
    sigma_inner_rad = math.radians(sigma_inner_deg)
    if num_samples == 0:
        _validate_dog_params(
            sigma_outer_rad, sigma_inner_rad, dip_weight, max_radius=math.pi
        )
        return np.empty((0, 3, 3), dtype=np.float64)

    base_matrix = (
        base_rotation.as_matrix()
        if isinstance(base_rotation, Rotation)
        else np.asarray(base_rotation, dtype=np.float64)
    )
    angles_rad = sample_dog_radii(
        num_samples=num_samples,
        sigma_outer=sigma_outer_rad,
        sigma_inner=sigma_inner_rad,
        rng=rng,
        dip_weight=dip_weight,
        max_radius=math.pi,
    )
    axes = sample_unit_sphere(num_samples=num_samples, rng=rng)
    rotvecs = angles_rad[:, np.newaxis] * axes
    delta_matrices = Rotation.from_rotvec(rotvecs, degrees=False).as_matrix()
    return np.asarray(delta_matrices @ base_matrix, dtype=np.float64)


@dataclass(frozen=True)
class OffspringHypothesisSampler:
    """Samples offspring hypotheses in a DoG cluster around the current MLH.

    Perturbs both the SO(3) object rotation and the 3D object-frame location
    around the MLH using a radial Difference-of-Gaussians (DoG) distribution,
    producing a Gaussian-like neighborhood with a steep central dip so offspring
    explore distinct nearby poses without duplicating the MLH.

    Attributes:
        num_offspring: Number of offspring hypotheses to sample per trigger.
            Defaults to ``50``.
        rotation_sigma_outer_deg: Outer Gaussian std (degrees) for SO(3)
            geodesic angle perturbations. Defaults to ``5.0``.
        rotation_sigma_inner_deg: Inner Gaussian std (degrees) controlling the
            central dip width for SO(3) perturbations. Defaults to ``1.0``.
        location_sigma_outer: Outer Gaussian std (meters) for 3D location
            offsets in object coordinates. Defaults to ``0.0025`` (2.5 mm).
        location_sigma_inner: Inner Gaussian std (meters) controlling the
            central dip width for location offsets. Defaults to ``0.0005``
            (0.5 mm).
        dip_weight: Depth of the central dip in ``[0, 1]``. Defaults to ``1.0``.
    """

    num_offspring: int = 50
    rotation_sigma_outer_deg: float = 5.0
    rotation_sigma_inner_deg: float = 1.0
    location_sigma_outer: float = 0.0025
    location_sigma_inner: float = 0.0005
    dip_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.num_offspring < 0:
            raise ValueError(f"num_offspring must be >= 0, got {self.num_offspring}")
        _validate_dog_params(
            self.rotation_sigma_outer_deg,
            self.rotation_sigma_inner_deg,
            self.dip_weight,
            max_radius=180.0,
        )
        _validate_dog_params(
            self.location_sigma_outer,
            self.location_sigma_inner,
            self.dip_weight,
        )

    def sample(
        self,
        mlh_location: npt.NDArray[np.float64],
        mlh_rotation: Rotation | npt.NDArray[np.float64],
        initial_evidence: float,
        rng: np.random.RandomState,
    ) -> Hypotheses:
        """Sample offspring hypotheses around the given MLH pose and location.

        Args:
            mlh_location: MLH location in object coordinates, shape ``(3,)``.
            mlh_rotation: MLH rotation (``Rotation`` or ``(3, 3)`` matrix).
            initial_evidence: Starting evidence assigned to every offspring
                hypothesis (typically MLH evidence minus one optimal observation).
            rng: Random number generator.

        Returns:
            ``Hypotheses`` containing ``self.num_offspring`` offspring.
        """
        if self.num_offspring == 0:
            return Hypotheses.empty()

        base_location = np.asarray(mlh_location, dtype=np.float64)
        location_offsets = sample_dog_3d_offsets(
            num_samples=self.num_offspring,
            sigma_outer=self.location_sigma_outer,
            sigma_inner=self.location_sigma_inner,
            rng=rng,
            dip_weight=self.dip_weight,
        )
        locations = base_location[np.newaxis, :] + location_offsets
        poses = sample_dog_so3_rotations(
            base_rotation=mlh_rotation,
            num_samples=self.num_offspring,
            sigma_outer_deg=self.rotation_sigma_outer_deg,
            sigma_inner_deg=self.rotation_sigma_inner_deg,
            rng=rng,
            dip_weight=self.dip_weight,
        )
        evidence = np.full(
            self.num_offspring, float(initial_evidence), dtype=np.float64
        )
        possible = np.zeros(self.num_offspring, dtype=np.bool_)
        return Hypotheses(
            evidence=evidence,
            locations=locations,
            poses=poses,
            possible=possible,
        )
