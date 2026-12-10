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

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import numpy.typing as npt

from tbp.monty.geometry import (
    OrientationMatrix,
    SurfaceNormal,
    SurfacePoseVectors,
)


class Message:
    """Message class used as message packages passed in Monty using CMP.

    The cortical messaging protocol (CMP) is used to pass messages between Monty
    components and makes sure we can easily set up arbitrary configurations of them.
    This class makes it easier to define the CMP in one place and defines the content
    and structure of messages passed between Monty components. It also contains some
    helper functions to access and modify the message content.

    States are represented in this format but can be interpreted by the receiver in
    different ways:
       Observed states: states output by sensor modules
       Hypothesized states: states output by learning modules
       Goals: motor output of learning modules

    Attributes:
        location: 3D vector representing the location
        morphological_features: dictionary of morphological features. Should include
            pose_vectors of shape (3,3) and pose_fully_defined (bool).
        non_morphological_features: dictionary of non-morphological features.
        confidence: message confidence. In range [0,1].
        pass_message: boolean indicating whether the message should be delivered to
            the receiver (as opposed to withheld, e.g. on motor-only steps).
        sender_id: string identifying the sender of the message.
        sender_type: string identifying the type of sender. Can be "SM" or "LM".
        process_features_in_lm: boolean indicating whether the receiving learning
            module should process the message's features, as opposed to treating it
            as a location-only message that only syncs the receiver's sense of the
            sensor location. Note that the message may still carry features even when
            this is False (e.g. so the motor system can use them).
    """

    def __init__(
        self,
        # TODO: Consider changing to VectorXYZ
        location: npt.NDArray[np.float64] | None,
        morphological_features: dict[str, Any],
        non_morphological_features: dict[str, Any],
        confidence: float,
        pass_message: bool,
        sender_id: str,
        sender_type: Literal["SM", "LM"],
        process_features_in_lm: bool,
        patch_min_depth: float | None = None,
    ):
        """Initialize a message."""
        self.location = location
        # QUESTION: Divide into pose_dependent and pose_independent features instead?
        self.morphological_features = morphological_features
        self.non_morphological_features = non_morphological_features
        self.confidence = confidence
        self.pass_message = pass_message
        self.sender_id = sender_id
        self.sender_type = sender_type
        self.process_features_in_lm = process_features_in_lm
        self.patch_min_depth = patch_min_depth
        self._set_allowable_sender_types()
        if self.process_features_in_lm:
            self._check_all_attributes()

    def __repr__(self):
        """Return a string representation of the object."""
        location = np.round(self.location, 3) if self.location is not None else None
        repr_string = (
            f"Message from {self.sender_id}:\n"
            f"   Location: {location}.\n"
            f"   Morphological Features: \n"
        )
        if self.morphological_features is not None:
            for feature in self.morphological_features:
                feat_val = self.morphological_features[feature]
                if isinstance(feat_val, np.ndarray):
                    feat_val = np.round(feat_val, 3)
                if feature == "pose_vectors":
                    feat_val = np.round(feat_val.value, 3)
                    repr_string += f"       {feature}: \n"
                    if feat_val.ndim == 1:
                        repr_string += f"           {feat_val}\n"
                    else:
                        for vector in feat_val:
                            repr_string += f"           {vector}\n"
                else:
                    repr_string += f"       {feature}: {feat_val}\n"
        repr_string += "   Non-Morphological Features: \n"
        if self.non_morphological_features is not None:
            for feature in self.non_morphological_features:
                feat_val = self.non_morphological_features[feature]
                if isinstance(feat_val, (np.ndarray, np.float64)):
                    feat_val = np.round(feat_val, 3)
                repr_string += f"       {feature}: {feat_val}\n"
        repr_string += (
            f"   Confidence: {self.confidence}\n"
            f"   Pass Message: {self.pass_message}\n"
            f"   Sender Type: {self.sender_type}\n"
        )
        return repr_string

    def _set_allowable_sender_types(self):
        """Set the allowable sender types of this Message class."""
        self.allowable_sender_types = ("SM", "LM")

    def is_from_sm(self) -> bool:
        return self.sender_type == "SM"

    def is_null(self) -> bool:
        """Return whether this message represents a null observation."""
        return False

    def transform_morphological_features(self, translation=None, rotation=None):
        """Apply translation and/or rotation to morphological features.

        Raises:
            TypeError: If pose_type is not a SurfacePoseVectors or OrientationMatrix.
        """
        if translation is not None:
            self.location += translation
        if rotation is not None:
            pose_vectors = self.morphological_features["pose_vectors"]
            match pose_vectors:
                case SurfacePoseVectors(value=vectors):
                    self.morphological_features["pose_vectors"] = SurfacePoseVectors(
                        np.dot(rotation, vectors)
                    )
                case OrientationMatrix(value=matrix):
                    self.morphological_features["pose_vectors"] = OrientationMatrix(
                        np.dot(rotation, matrix)
                    )
                case _:
                    raise TypeError(f"Cannot transform {type(pose_vectors).__name__}")

    def set_displacement(self, displacement, ppf=None):
        """Add displacement (represented as dict) to message.

        TODO S: Add this to message or in another place?
        """
        self.displacement = {
            "displacement": displacement,
        }
        if ppf is not None:
            self.displacement["ppf"] = ppf

    def get_feature_by_name(self, feature_name):
        if feature_name in self.morphological_features:
            feature_val = self.morphological_features[feature_name]
        elif feature_name in self.non_morphological_features:
            feature_val = self.non_morphological_features[feature_name]
        else:
            raise ValueError(f"Feature {feature_name} not found in message.")
        return feature_val

    def surface_normal(self) -> npt.NDArray[np.float64]:
        """Return the surface normal vector.

        Raises:
            TypeError: If message does not have SurfacePoseVectors or SurfaceNormal
            ValueError: If message does not have pose vectors
        """
        if "pose_vectors" not in self.morphological_features:
            raise ValueError("Message does not have pose vectors")

        match self.morphological_features["pose_vectors"]:
            case SurfacePoseVectors(surface_normal=surface_normal):
                return surface_normal
            case SurfaceNormal(value):
                return value
            case _:
                raise TypeError(
                    "Message does not have SurfacePoseVectors or SurfaceNormal"
                )

    def get_pose_vectors(self):
        """Return the pose vectors."""
        return self.morphological_features["pose_vectors"]

    def curvature_directions(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the curvature direction vectors.

        Raises:
            ValueError: If message does not have SurfacePoseVectors
        """
        if "pose_vectors" not in self.morphological_features:
            raise ValueError("Message does not have SurfacePoseVectors")

        match self.morphological_features["pose_vectors"]:
            case SurfacePoseVectors(
                principal_curvature_1=curvature_1,
                principal_curvature_2=curvature_2,
            ):
                return curvature_1, curvature_2
            case _:
                raise ValueError("Message does not have SurfacePoseVectors")

    def get_center_on_object(self):
        """Return whether the center of the sensor patch is on the object."""
        if "center_on_object" in self.morphological_features:
            return self.morphological_features["center_on_object"]
        if "on_object" in self.morphological_features:
            return self.morphological_features["on_object"]

        # TODO: Use depth values to estimate on_object (either threshold or large
        # displacement)
        return True

    def get_on_object(self):
        """Return whether we think we are on the object or not.

        This is currently used in the policy to stay on the object.
        """
        return self.get_center_on_object()

    def get_patch_on_object(self):
        """Return whether any element of the sensor patch is on an object."""
        if "patch_on_object" in self.morphological_features:
            return self.morphological_features["patch_on_object"]
        return self.get_center_on_object()

    def get_patch_min_depth(self) -> float | None:
        """Return minimum depth among on-object pixels in the patch, if known."""
        if self.patch_min_depth is not None:
            return self.patch_min_depth
        min_depth = self.non_morphological_features.get("min_depth")
        return float(min_depth) if min_depth is not None else None

    def _check_all_attributes(self):
        assert "pose_vectors" in self.morphological_features, (
            "pose_vectors should be in morphological_features but keys are "
            f"{self.morphological_features.keys()}"
        )
        assert isinstance(
            self.morphological_features["pose_vectors"],
            (SurfacePoseVectors, SurfaceNormal, OrientationMatrix),
        ), (
            "pose_vectors must be an instance of SurfacePoseVectors, SurfaceNormal, "
            "or OrientationMatrix but type is "
            f"{type(self.morphological_features['pose_vectors'])}"
        )
        assert "pose_fully_defined" in self.morphological_features
        assert isinstance(self.morphological_features["pose_fully_defined"], bool), (
            "pose_fully_defined must be a boolean but type is "
            f"{type(self.morphological_features['pose_fully_defined'])}"
        )
        if self.location is not None:
            assert self.location.shape == (3,), (
                f"Location must be a 3D vector but shape is {self.location.shape}"
            )
        assert self.confidence >= 0 and self.confidence <= 1, (
            f"Confidence must be in [0,1] but is {self.confidence}"
        )
        assert isinstance(self.pass_message, bool), (
            f"pass_message must be a boolean but is {type(self.pass_message)}"
        )
        assert isinstance(self.process_features_in_lm, bool), (
            "process_features_in_lm must be a boolean but is "
            f"{type(self.process_features_in_lm)}"
        )
        assert isinstance(self.sender_id, str), (
            f"sender_id must be string but is {type(self.sender_id)}"
        )
        assert self.sender_type in self.allowable_sender_types, (
            f"sender_type must be SM or LM but is {self.sender_type}"
        )


class Goal(Message):
    """Specialization of :class:`Message` for goals with null (None) values allowed.

    Specialized form of message that still adheres to the cortical messaging protocol,
    but can have null (None) values associated with the location and morphological
    features.

    Used by goal generators (GSGs) to communicate goals to other GSGs, and
    to motor actuators.

    The message variables generally have the same meaning as for the base
    :class:`Message` class, and they represent the target values for the receiving
    system. Thus if a goal specifies a particular object ID (non-morphological feature)
    in a particular pose (location and morphological features), then the receiving
    system should attempt to achieve that state.

    Note however that for the goal, the confidence corresponds to the conviction
    with which a GSG believes that the current goal should be acted upon. Float
    bound in [0.0, 1.0].
    """

    def __init__(
        self,
        location: npt.NDArray[np.float64] | None,
        morphological_features: dict[str, Any] | None,
        non_morphological_features: dict[str, Any] | None,
        confidence: float,
        pass_message: bool,
        sender_id: str,
        sender_type: str,
        process_features_in_lm: bool,
        goal_tolerances: dict[str, Any] | None,
        info: dict[str, Any] | None = None,
    ):
        """Initialize a goal.

        Args:
            location: the location to move to in global/body-centric coordinates, or
              `None` if the location is not specified as part of the goal.
              For example, this may be a point on an object's surface or a location
              nearby from which a sensor would have a good view of the target point.
            morphological_features: dictionary of morphological features or `None`.
              For example, it may include pose vectors, whether the pose is fully
              defined, etc.
            non_morphological_features: a dictionary containing non-morphological
              features at the target location or `None`.
            confidence: a float between 0 and 1 representing the confidence in the goal.
            pass_message: a boolean indicating whether the goal should be delivered to
              the receiver.
            sender_id: the ID of the sender of the goal (e.g., `"LM_0"`).
            sender_type: the type of sender of the goal (e.g., `"GSG"`).
            process_features_in_lm: a boolean indicating whether the receiving
              learning module should process the goal's features, as opposed to
              treating it as carrying only a target location.
            goal_tolerances: Dictionary of tolerances that GSGs use when determining
                whether the current state of the LM matches the driving goal
                or `None`. As such, a GSG can send a goal with more or less
                strict tolerances if certain elements of the message (e.g. the location
                of a mug vs its orientation) are more or less important.
            info: Optional metadata for logging purposes.
        """
        self.goal_tolerances = goal_tolerances
        self.info = info or {}

        super().__init__(
            location,
            morphological_features,
            non_morphological_features,
            confidence,
            pass_message,
            sender_id,
            sender_type,
            process_features_in_lm,
        )

    def _set_allowable_sender_types(self):
        """Set the allowable sender types of this Message class."""
        self.allowable_sender_types = ("GSG", "SM")

    def _check_all_attributes(self):
        """Overwrite base attribute check to also allow for None values."""
        if self.morphological_features is not None:
            assert "pose_vectors" in self.morphological_features, (
                "pose_vectors should be in morphological_features but keys are "
                f"{self.morphological_features.keys()}"
            )
            assert isinstance(
                self.morphological_features["pose_vectors"],
                (SurfacePoseVectors, SurfaceNormal, OrientationMatrix),
            ), (
                "pose_vectors must be an instance of SurfacePoseVectors, "
                "SurfaceNormal, or OrientationMatrix but type is "
                f"{type(self.morphological_features['pose_vectors'])}"
            )
            assert "pose_fully_defined" in self.morphological_features
            assert (
                isinstance(self.morphological_features["pose_fully_defined"], bool)
            ) or self.morphological_features["pose_fully_defined"] is None, (
                "pose_fully_defined must be a boolean or None but type is "
                f"{type(self.morphological_features['pose_fully_defined'])}"
            )
        if self.location is not None:
            assert self.location.shape == (3,), (
                f"Location must be a 3D vector but shape is {self.location.shape}"
            )

        assert self.confidence >= 0 and self.confidence <= 1, (
            f"Confidence must be in [0,1] but is {self.confidence}"
        )
        assert isinstance(self.pass_message, bool), (
            f"pass_message must be a boolean but is {type(self.pass_message)}"
        )
        assert isinstance(self.sender_id, str), (
            f"sender_id must be string but is {type(self.sender_id)}"
        )
        assert self.sender_type in self.allowable_sender_types, (
            f"sender_type must be in {self.allowable_sender_types} but is "
            f"{self.sender_type}"
        )
        # info is optional, but it must be a dictionary.
        assert isinstance(self.info, dict), "info must be a dictionary"


class NullMessage(Message):
    """Observation of *no surface* at an expected (attended) location.

    Emitted by the attention system when a top-down expectation was not met.
    Carries the attended location but no morphological or non-morphological
    features.
    """

    def __init__(
        self,
        location: npt.NDArray[np.float64],
        sender_id: str,
        confidence: float = 1.0,
        info: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a null observation message.

        Args:
            location: 3D location of the unattended/empty attended voxel center.
            sender_id: Identifier of the sensor module channel this message stands
                in for.
            confidence: Message confidence in [0, 1]. Defaults to 1.0.
            info: Optional metadata dictionary (e.g. voxel coordinates, weight,
                source).
        """
        self.info = info or {}
        location_arr = (
            np.asarray(location, dtype=np.float64) if location is not None else None
        )
        super().__init__(
            location=location_arr,
            morphological_features={},
            non_morphological_features={},
            confidence=confidence,
            pass_message=True,
            sender_id=sender_id,
            sender_type="SM",
            process_features_in_lm=True,
        )
        self._semantic_id = 0

    def is_null(self) -> bool:
        """Return True because this message represents a null observation."""
        return True

    def get_center_on_object(self) -> bool:
        """Null observations are never on an object.

        Returns:
            Always False.
        """
        return False

    def get_on_object(self) -> bool:
        """Null observations are never on an object.

        Returns:
            Always False.
        """
        return False

    def get_patch_on_object(self) -> bool:
        """Null observations never have object elements visible in the patch.

        Returns:
            Always False.
        """
        return False

    def _check_all_attributes(self) -> None:
        """Validate attributes required for a NullMessage."""
        assert self.location is not None, "NullMessage location must not be None"
        assert self.location.shape == (3,), (
            f"Location must be a 3D vector but shape is {self.location.shape}"
        )
        assert self.confidence >= 0 and self.confidence <= 1, (
            f"Confidence must be in [0,1] but is {self.confidence}"
        )
        assert isinstance(self.pass_message, bool), (
            f"pass_message must be a boolean but is {type(self.pass_message)}"
        )
        assert isinstance(self.process_features_in_lm, bool), (
            "process_features_in_lm must be a boolean but is "
            f"{type(self.process_features_in_lm)}"
        )
        assert isinstance(self.sender_id, str), (
            f"sender_id must be string but is {type(self.sender_id)}"
        )
        assert self.sender_type in self.allowable_sender_types, (
            f"sender_type must be SM or LM but is {self.sender_type}"
        )
        assert isinstance(self.info, dict), "info must be a dictionary"


def encode_null_message(msg: NullMessage) -> dict[str, Any]:
    """Encode a NullMessage into a dictionary.

    Args:
        msg: The NullMessage to encode.

    Returns:
        A dictionary containing the NullMessage's attributes.
    """
    return {
        "type": "NullMessage",
        "location": msg.location,
        "confidence": msg.confidence,
        "pass_message": msg.pass_message,
        "process_features_in_lm": msg.process_features_in_lm,
        "sender_id": msg.sender_id,
        "sender_type": msg.sender_type,
        "info": msg.info,
    }


def encode_goal(goal: Goal) -> dict[str, Any]:
    """Encode a goal into a dictionary.

    Args:
        goal: The goal to encode.

    Returns:
        A dictionary containing the goal's attributes.
    """
    return {
        "location": goal.location,
        "morphological_features": goal.morphological_features,
        "non_morphological_features": goal.non_morphological_features,
        "confidence": goal.confidence,
        "pass_message": goal.pass_message,
        "process_features_in_lm": goal.process_features_in_lm,
        "sender_id": goal.sender_id,
        "sender_type": goal.sender_type,
        "goal_tolerances": goal.goal_tolerances,
        "info": goal.info,
    }


def location_mean(messages: Sequence[Message]) -> npt.NDArray[np.float64] | None:
    """Compute the mean location across messages.

    Args:
        messages: Sequence of Message objects.

    Returns:
        The mean of the messages' locations, or None if no message has a location.
    """
    locations = [m.location for m in messages if m.location is not None]
    if not locations:
        return None
    return np.mean(locations, axis=0)


@dataclass(frozen=True)
class AttentionRegion:
    """A sequence of locations, each carrying an attention weight.

    Attributes:
        locations: (N, 3) body-frame locations.
        weights: (N,) attention weight associated with each location.
        top_down: (N,) boolean flags indicating whether each location was proposed
            top-down (e.g. from an LM goal) rather than bottom-up. Defaults to all
            False.
    """

    locations: npt.NDArray[np.floating]
    weights: npt.NDArray[np.floating]
    top_down: npt.NDArray[np.bool_] = None  # type: ignore[assignment]

    MIN_WEIGHT: ClassVar[float] = -1.0
    MAX_WEIGHT: ClassVar[float] = 1.0

    def __post_init__(self) -> None:
        """Coerce the arrays and check they describe the same N locations.

        Raises:
            ValueError: If ``locations`` is not (N, 3), ``weights`` is not
                (N,), or ``top_down`` is not (N,) for the same N.
        """
        locations = np.asarray(self.locations)
        if locations.ndim != 2 or locations.shape[1] != 3:
            raise ValueError(
                f"locations must be of shape (N, 3), got {locations.shape}."
            )

        weights = np.asarray(self.weights)
        if weights.ndim != 1:
            raise ValueError(f"weights must be of shape (N,), got {weights.shape}.")

        if len(locations) != len(weights):
            raise ValueError(
                "locations and weights must describe the same number of points, "
                f"got {len(locations)} locations and {len(weights)} weights."
            )

        if self.top_down is None:
            top_down = np.zeros(len(locations), dtype=bool)
        else:
            top_down = np.asarray(self.top_down, dtype=bool)
            if top_down.ndim != 1:
                raise ValueError(
                    f"top_down must be of shape (N,), got {top_down.shape}."
                )
            if len(locations) != len(top_down):
                raise ValueError(
                    "locations and top_down must describe the same number of points, "
                    f"got {len(locations)} locations and {len(top_down)} top_down "
                    "flags."
                )

        # frozen: assign through the base class.
        object.__setattr__(self, "locations", locations)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "top_down", top_down)

    @classmethod
    def empty(cls) -> AttentionRegion:
        """Return a region consisting of zero locations and weights.

        Returns:
            The empty region.
        """
        return cls(np.empty((0, 3)), np.empty(0), np.empty(0, dtype=bool))

    @classmethod
    def uniform(
        cls,
        locations: npt.ArrayLike,
        weight: float,
        top_down: bool = False,
    ) -> AttentionRegion:
        """Return a region giving every location the same weight.

        Args:
            locations: (N, 3) body-frame locations.
            weight: The attention weight shared by all locations.
            top_down: Whether the region represents top-down attention expectations.

        Returns:
            The region.
        """
        locations = np.asarray(locations, dtype=np.float64)
        return cls(
            locations,
            np.full(len(locations), weight),
            np.full(len(locations), top_down, dtype=bool),
        )

    @classmethod
    def gaussian_like(
        cls,
        locations: npt.ArrayLike,
        weight: float,
        spacing: float = 0.005,
        top_down: bool = False,
    ) -> AttentionRegion:
        """Return a 3x3x3 Gaussian-like region centered on each location.

        For each center location, emits the center with ``weight`` and its 26
        axis/edge/corner neighbor locations (snapped to the centers of the
        neighboring ``spacing``-sized cells to avoid floating-point face
        rounding) with ``weight / 2``. On a voxel grid with ``voxel_size ==
        spacing`` (default 5 mm), each location produces a 15x15x15 mm cube of
        27 voxels with a 5x5x5 mm center voxel at ``weight`` and 26 surrounding
        voxels at ``weight / 2``.

        Args:
            locations: (N, 3) body-frame center locations.
            weight: Peak attention weight at each center; the 26 surrounding
                neighbors receive ``weight / 2``.
            spacing: Cell size / neighbor offset spacing in meters. Defaults to
                0.005 (matching DefaultAttentionSystem's default voxel size).
            top_down: Whether the region represents top-down attention
                expectations.

        Returns:
            The region containing ``27 * N`` locations.

        Raises:
            ValueError: If ``locations`` is not of shape (N, 3) or ``spacing``
                is not positive.
        """
        centers = np.asarray(locations, dtype=np.float64)
        if centers.ndim != 2 or centers.shape[1] != 3:
            raise ValueError(
                f"locations must be of shape (N, 3), got {centers.shape}."
            )
        if spacing <= 0:
            raise ValueError(f"spacing must be positive, got {spacing}.")
        if len(centers) == 0:
            return cls.empty()

        neighbor_offsets = np.array(
            [
                (dx, dy, dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
                if not (dx == 0 and dy == 0 and dz == 0)
            ],
            dtype=np.float64,
        )
        # Snap neighbor points to the center of each neighboring cell so exact
        # multiples of `spacing` never suffer IEEE-754 floor boundary drift.
        center_voxels = np.floor(centers / spacing)
        neighbor_locations = (
            center_voxels[:, np.newaxis, :]
            + neighbor_offsets[np.newaxis, :, :]
            + 0.5
        ) * spacing
        expanded_locations = np.concatenate(
            [centers[:, np.newaxis, :], neighbor_locations], axis=1
        ).reshape(-1, 3)

        per_center_weights = np.full(27, weight / 2.0, dtype=np.float64)
        per_center_weights[0] = weight
        expanded_weights = np.tile(per_center_weights, len(centers))
        expanded_top_down = np.full(len(expanded_locations), top_down, dtype=bool)
        return cls(expanded_locations, expanded_weights, expanded_top_down)

    @classmethod
    def concat(cls, regions: Iterable[AttentionRegion]) -> AttentionRegion:
        """Join regions into one, keeping their order.

        Args:
            regions: Zero or more regions to join.

        Returns:
            One region holding every location of every input region, in order, with
            their associated weights and top_down flags.
        """
        regions = list(regions)
        if not regions:
            return cls.empty()
        return cls(
            np.concatenate([region.locations for region in regions]),
            np.concatenate([region.weights for region in regions]),
            np.concatenate([region.top_down for region in regions]),
        )

    def __len__(self) -> int:
        """Return the number of locations in the region."""
        return len(self.locations)
