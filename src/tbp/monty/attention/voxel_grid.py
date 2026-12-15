# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
import pandas as pd

from tbp.monty.frameworks.models.buffer import BufferEncoder

Voxel = tuple[int, int, int]


VOXEL_LEVELS = ("x", "y", "z")
"""Names of the row index levels. This is for a pandas DataFrame MultiIndex."""


def voxelize_points(
    voxel_size: float,
    points: npt.NDArray[np.floating],
) -> list[Voxel]:
    """Find the voxel containing each point.

    Voxels are half-open: a point on the face shared by two voxels belongs to
    the one with the larger coordinate, i.e. voxel v spans [v, v + 1) along
    each axis, in units of ``voxel_size``.

    Args:
        points: An (N, 3) array of points.
        voxel_size: Edge length of a voxel.

    Returns:
        The voxel of each point, in point order.

    Raises:
        ValueError: If ``points`` is not an (N, 3) array.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be of shape (N, 3), got {points.shape}.")
    voxels = np.floor(points / voxel_size).astype(int)
    return list(map(tuple, voxels.tolist()))


def voxelize_and_bin_points(
    voxel_size: float,
    points: npt.NDArray[np.floating],
    weights: npt.NDArray[np.floating],
    top_down: npt.NDArray[np.bool_] | None = None,
) -> pd.DataFrame:
    """Tabulate each point's voxel alongside its weight and top-down flag.

    The table is the input to per-voxel aggregation: grouping it by
    ``voxel`` bins the points, with each group's index giving the indices
    of the points inside that voxel.

    Args:
        voxel_size: Edge length of a voxel.
        points: An (N, 3) array of points.
        weights: An (N,) array of weights, aligned with ``points``.
        top_down: Optional (N,) boolean array indicating top-down expectations,
            aligned with ``points``. Defaults to all False.

    Raises:
        ValueError: If ``weights`` or ``top_down`` is not an (N,) array.

    Returns:
        A frame with one row per point, holding the point's ``voxel``,
        ``weight``, and ``top_down`` flag.
    """
    if weights.ndim != 1:
        raise ValueError(f"weights must be of shape (N,), got {weights.shape}.")

    voxels = voxelize_points(voxel_size, points)
    if top_down is None:
        top_down_arr = np.zeros(len(weights), dtype=bool)
    else:
        top_down_arr = np.asarray(top_down, dtype=bool)
        if top_down_arr.ndim != 1:
            raise ValueError(
                f"top_down must be of shape (N,), got {top_down_arr.shape}."
            )
        if len(top_down_arr) != len(weights):
            raise ValueError(
                "weights and top_down must have the same length, "
                f"got {len(weights)} weights and {len(top_down_arr)} top_down flags."
            )
    return pd.DataFrame(
        {"voxel": voxels, "weight": weights, "top_down": top_down_arr}
    )


class VoxelGrid:
    """A sparse grid of per-voxel features over 3D space.

    Backed by a pandas DataFrame whose rows are the occupied voxels -- an
    (x, y, z) integer MultiIndex of voxel coordinates (lower corners) -- with
    ``weight`` and ``top_down`` columns.
    """

    _voxel_size: float
    _data: pd.DataFrame

    @classmethod
    def empty(cls, voxel_size: float) -> VoxelGrid:
        return VoxelGrid(
            voxel_size,
            [],
            np.array([], dtype=np.float64),
            np.array([], dtype=bool),
        )

    @classmethod
    def from_pandas(cls, voxel_size: float, data: pd.DataFrame) -> VoxelGrid:
        """Create a voxel grid from a pandas DataFrame.

        Args:
            voxel_size: Edge length of a voxel.
            data: A DataFrame with a MultiIndex of (x, y, z) voxel coordinates, a
                ``weight`` column, and an optional ``top_down`` boolean column
                (defaults to False if absent).

        Returns:
            A voxel grid.
        """
        if isinstance(data, pd.DataFrame) and "top_down" not in data.columns:
            data = data.assign(top_down=False)
        validate_dataframe(data)
        grid = object.__new__(cls)
        grid._voxel_size = voxel_size
        grid._data = data
        return grid

    def __init__(
        self,
        voxel_size: float,
        voxels: list[Voxel],
        weights: npt.NDArray[np.floating],
        top_down: npt.NDArray[np.bool_] | None = None,
    ) -> None:
        """Initialize the voxel grid.

        Args:
            voxel_size: Edge length of a voxel.
            voxels: The occupied voxels.
            weights: The weights of the occupied voxels.
            top_down: Optional boolean array indicating top-down expectation voxels.
                Defaults to all False.
        """
        self._voxel_size = voxel_size
        index = pd.MultiIndex.from_tuples(voxels, names=VOXEL_LEVELS)
        top_down_arr = (
            np.zeros(len(weights), dtype=bool)
            if top_down is None
            else np.asarray(top_down, dtype=bool)
        )
        self._data = pd.DataFrame(
            {"weight": weights, "top_down": top_down_arr},
            index=index,
        )
        validate_dataframe(self._data)

    @property
    def voxel_size(self) -> float:
        """Edge length of a voxel."""
        return self._voxel_size

    def to_pandas(self) -> pd.DataFrame:
        """Return the backing frame, not a copy."""
        return self._data

    def weights_at_points(
        self,
        points: npt.NDArray[np.floating],
        fill_value: float = np.nan,
    ) -> npt.NDArray[np.floating]:
        """Look up voxel's weight at each point.

        Args:
            points: A (N, 3) array of points.
            fill_value: The value reported for points whose voxel is not in
                the grid; defaults to NaN.

        Returns:
            An (N,) array of weights; ``fill_value`` is used for any points in
            unoccupied voxels.
        """
        voxel_index = voxelize_points(self._voxel_size, points)
        return (
            self._data["weight"].reindex(voxel_index, fill_value=fill_value).to_numpy()
        )

    def weights(self) -> npt.NDArray[np.floating]:
        """Return the weights of the occupied voxels."""
        return self._data["weight"].to_numpy()

    def top_down(self) -> npt.NDArray[np.bool_]:
        """Return the top-down flags of the occupied voxels."""
        return self._data["top_down"].to_numpy(dtype=bool)

    def top_down_voxels(self) -> pd.DataFrame:
        """Return rows of occupied voxels that are active top-down expectations.

        Only positively weighted voxels tagged ``top_down`` are included; inhibited
        or zero-weight voxels are excluded.

        Returns:
            A DataFrame slice containing rows with ``top_down & (weight > 0)``.
        """
        return self._data[
            self._data["top_down"].to_numpy(dtype=bool) & (self._data["weight"] > 0)
        ]

    def voxel_centers(
        self, index: Iterable[Voxel] | pd.Index
    ) -> npt.NDArray[np.float64]:
        """Return the 3D world/body-frame center of each voxel in ``index``.

        Args:
            index: Iterable of ``(x, y, z)`` voxel tuples or a MultiIndex.

        Returns:
            A (V, 3) float64 array of voxel center coordinates
            ``(idx + 0.5) * voxel_size``.
        """
        if isinstance(index, pd.MultiIndex):
            coords = index.to_frame(index=False).to_numpy(dtype=np.float64)
        else:
            tuples = list(index)
            if not tuples:
                return np.empty((0, 3), dtype=np.float64)
            coords = np.asarray(tuples, dtype=np.float64)
        return (coords + 0.5) * self._voxel_size

    def clear_top_down(self, index: Iterable[Voxel] | pd.Index) -> None:
        """Clear the ``top_down`` flag on the given voxels in place.

        Keeps the voxels and their weights intact so goal filtering is unaffected.

        Args:
            index: Iterable of ``(x, y, z)`` voxel tuples or a MultiIndex.
        """
        if isinstance(index, pd.MultiIndex):
            if len(index) == 0:
                return
            self._data.loc[index, "top_down"] = False
        else:
            tuples = list(index)
            if not tuples:
                return
            mi = pd.MultiIndex.from_tuples(tuples, names=VOXEL_LEVELS)
            self._data.loc[mi, "top_down"] = False

    def top_down_at_points(
        self,
        points: npt.NDArray[np.floating],
        *,
        neighborhood: int = 0,
    ) -> npt.NDArray[np.bool_]:
        """Return whether each point falls near an active (weight > 0) top-down voxel.

        Args:
            points: An (N, 3) array of points.
            neighborhood: Chebyshev voxel radius around each active top-down voxel.
                ``0`` checks exact voxel membership; ``1`` checks the 3x3x3 voxel
                neighborhood centered on each active top-down voxel.

        Returns:
            An (N,) boolean array.

        Raises:
            ValueError: If ``neighborhood`` is negative or ``points`` is not (N, 3).
        """
        if neighborhood < 0:
            raise ValueError(f"neighborhood must be >= 0, got {neighborhood}.")
        points = np.asarray(points, dtype=np.float64)
        if len(points) == 0:
            return np.empty(0, dtype=bool)
        if neighborhood == 0:
            voxel_index = voxelize_points(self._voxel_size, points)
            is_td = (
                self._data["top_down"]
                .reindex(voxel_index, fill_value=False)
                .to_numpy(dtype=bool)
            )
            is_pos = (
                self._data["weight"]
                .reindex(voxel_index, fill_value=0.0)
                .to_numpy()
                > 0
            )
            return is_td & is_pos

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be of shape (N, 3), got {points.shape}.")
        td = self.top_down_voxels()
        if td.empty:
            return np.zeros(len(points), dtype=bool)
        point_voxels = np.floor(points / self._voxel_size).astype(np.int64)
        td_coords = td.index.to_frame(index=False).to_numpy(dtype=np.int64)
        chebyshev = np.max(
            np.abs(point_voxels[:, np.newaxis, :] - td_coords[np.newaxis, :, :]),
            axis=2,
        )
        return np.any(chebyshev <= neighborhood, axis=1)

    def __len__(self) -> int:
        """Return the number of occupied voxels."""
        return len(self._data)


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate the structure of the voxel grid DataFrame.

    Args:
        df: The DataFrame to validate.

    Raises:
        ValueError: If
          - ``df`` does not have a MultiIndex with level
            names ('x', 'y', 'z').
          - ``df``'s index is not unique.
          - ``df`` does not have a "weight" column.
          - ``df``'s "weight" column is not 1D.
          - ``df`` does not have a "top_down" column.
          - ``df``'s "top_down" column is not 1D.
    """
    if not isinstance(df.index, pd.MultiIndex) or not all(
        level in df.index.names for level in VOXEL_LEVELS
    ):
        raise ValueError(
            f"DataFrame must have a multi-index with level names {VOXEL_LEVELS}."
        )

    if not df.index.is_unique:
        raise ValueError("DataFrame index must be unique.")

    if "weight" not in df.columns:
        raise ValueError("DataFrame must have a 'weight' column.")

    weights = df["weight"].to_numpy()
    if not len(weights.shape) == 1:
        raise ValueError(f"weights must be of shape (N,), got {weights.shape}.")

    if "top_down" not in df.columns:
        raise ValueError("DataFrame must have a 'top_down' column.")

    top_down = df["top_down"].to_numpy()
    if not len(top_down.shape) == 1:
        raise ValueError(f"top_down must be of shape (N,), got {top_down.shape}.")


def encode_voxel_grid(grid: VoxelGrid) -> dict:
    """Encode a voxel grid into a JSON-encodable dictionary.

    Args:
        grid: The grid to encode.

    Returns:
        A dictionary with the grid's ``voxel_size``, its occupied ``voxels``
        as a (V, 3) array, their ``weight`` as a (V,) array, and their
        ``top_down`` flags as a (V,) boolean array.
    """
    df = grid.to_pandas()
    return {
        "voxel_size": grid.voxel_size,
        # As a (V, 3) array: the MultiIndex itself is not JSON-encodable.
        "voxels": df.index.to_frame(index=False).to_numpy(),
        "weight": df["weight"].to_numpy(),
        "top_down": df["top_down"].to_numpy(dtype=bool),
    }


BufferEncoder.register(VoxelGrid, encode_voxel_grid)
