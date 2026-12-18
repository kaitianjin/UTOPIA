"""The two coordinate systems an input may be written in, and the conversion between them.

UTOPIA works on the scale-1 superpixel lattice, where ``(row, col)`` counts superpixels down and
right from the image's top-left corner; ``coordinate_type: superpixel`` inputs are already written
that way. With ``coordinate_type: raw_pixel`` the inputs name raw H&E pixels as ``(y, x)``, and
pixel ``y`` lies in superpixel row ``floor(y * pixel_size_raw / superpixel_size)``. Everything
downstream of the functions here sees superpixels only.

Raw-pixel inputs may list several pixels of one superpixel. :class:`RowGroups` records which rows
of a ``positions.npy`` fall in each superpixel, and combines their measurements into one per
superpixel: gene counts are summed and the most frequent cell-type label is taken.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .config import Config

#: Added before rounding down, so a pixel lying exactly on a superpixel boundary is not pushed
#: into the previous superpixel by floating-point error. Far smaller than one raw pixel.
BOUNDARY_TOLERANCE = 1e-6
#: Input rows read per chunk when the rows of one superpixel are summed, bounding the temporary
#: buffer.
ROW_BLOCK = 25_000


def raw_pixels_per_superpixel(pixel_size_raw: float, superpixel_size: float) -> float:
    """How many raw H&E pixels one superpixel side spans (not necessarily a whole number)."""
    return float(superpixel_size) / float(pixel_size_raw)


def raw_pixel_to_superpixel(
    pixels: np.ndarray, pixel_size_raw: float, superpixel_size: float
) -> np.ndarray:
    """Convert an integer array of raw H&E pixel coordinates to int32 superpixels, shape kept.

    Any pixel inside a superpixel maps to it, so its top-left corner and its centre both work.
    """
    per_superpixel = raw_pixels_per_superpixel(pixel_size_raw, superpixel_size)
    in_superpixels = np.asarray(pixels, dtype=np.float64) / per_superpixel
    return np.floor(in_superpixels + BOUNDARY_TOLERANCE).astype(np.int32)


def raw_pixel_roi_to_superpixel(
    top_left: tuple[int, int],
    height: int,
    width: int,
    pixel_size_raw: float,
    superpixel_size: float,
) -> tuple[tuple[int, int], int, int]:
    """Convert an ROI written in raw H&E pixels to ``(top_left, height, width)`` in superpixels.

    Each edge of the ROI moves to the nearest superpixel boundary, so two ROIs that touch in raw
    pixels still touch, without overlapping, in superpixels.
    """
    per_superpixel = raw_pixels_per_superpixel(pixel_size_raw, superpixel_size)

    def nearest_boundary(pixel: int) -> int:
        """Index of the superpixel boundary nearest to a raw pixel coordinate."""
        return int(np.floor(pixel / per_superpixel + 0.5))

    row_start = nearest_boundary(top_left[0])
    column_start = nearest_boundary(top_left[1])
    row_stop = nearest_boundary(top_left[0] + height)
    column_stop = nearest_boundary(top_left[1] + width)
    return (row_start, column_start), row_stop - row_start, column_stop - column_start


def positions_to_superpixel(positions: np.ndarray, config: Config, sample: str) -> np.ndarray:
    """Return ``(N, 2)`` positions as int32 superpixel ``(row, col)``, whatever they were given in.

    Raw-pixel positions are converted with the named sample's ``pixel_size_raw``; raises unless
    the array is ``(N, 2)`` integers, since a coordinate is never a fraction of a pixel.
    """
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(f"positions must have shape (N, 2), got {positions.shape}")
    if not np.issubdtype(positions.dtype, np.integer):
        raise ValueError(
            f"positions must be integers (int32), got dtype {positions.dtype}; round "
            f"{config.coordinate_type} coordinates before saving them"
        )
    if config.coordinate_type == "raw_pixel":
        pixel_size_raw = config.sample_pixel_size_raw(sample)
        return raw_pixel_to_superpixel(positions, pixel_size_raw, config.superpixel_size)
    return positions.astype(np.int32)


def load_positions(directory: Path, config: Config, sample: str) -> np.ndarray:
    """Read ``<directory>/positions.npy`` of the named sample as int32 superpixel ``(row, col)``.

    Every reader of an input ``positions.npy`` goes through here, so the file's coordinate type
    is interpreted in one place. One row is returned per input row, so several rows can hold the
    same superpixel when raw-pixel rows name different pixels of it; :func:`load_row_groups`
    groups them. Raises if two rows of the file are identical, since a pixel (or, with
    superpixel coordinates, a superpixel) can be listed only once.
    """
    path = Path(directory) / "positions.npy"
    try:
        given = np.load(path)
        positions = positions_to_superpixel(given, config, sample)
        n_repeated = count_repeated_rows(given)
        if n_repeated:
            raise ValueError(_repeated_rows_message(config, n_repeated))
        return positions
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _repeated_rows_message(config: Config, n_repeated: int) -> str:
    """Explain that ``n_repeated`` rows of a ``positions.npy`` repeat an earlier row."""
    if config.coordinate_type == "raw_pixel":
        return (
            f"{n_repeated} row(s) repeat a pixel that an earlier row already lists; a pixel can "
            "be listed once. Rows that name different pixels of one superpixel are allowed, and "
            "their measurements are combined"
        )
    return (
        f"{n_repeated} row(s) repeat a superpixel that an earlier row already lists; with "
        "coordinate_type 'superpixel' a superpixel can be listed once"
    )


def count_repeated_rows(positions: np.ndarray) -> int:
    """Number of rows of ``(N, 2)`` integer ``positions`` that repeat an earlier row.

    On positions as the user wrote them, more than zero means one pixel is listed twice. On
    positions converted to superpixels, it is the number of rows that share their superpixel
    with an earlier row.
    """
    if len(positions) == 0:
        return 0
    return int(len(positions) - len(np.unique(_position_keys(positions))))


def _position_keys(positions: np.ndarray) -> np.ndarray:
    """One int64 number per row that is distinct for every distinct ``(row, col)`` pair.

    The numbers increase in row-major order of the positions.
    """
    rows = positions[:, 0].astype(np.int64)
    columns = positions[:, 1].astype(np.int64)
    n_columns = int(columns.max() - columns.min()) + 1
    return (rows - rows.min()) * n_columns + (columns - columns.min())


@dataclass
class RowGroups:
    """The rows of one ``positions.npy``, grouped by the superpixel they fall in.

    A superpixel is named by its index in ``positions``. Its measurement combines the input rows
    of its group: gene counts are summed and the most frequent cell-type label is taken.
    """

    positions: np.ndarray  # (U, 2) int32 distinct superpixels, in row-major order
    order: np.ndarray  # (N,) input rows, sorted by the superpixel they fall in
    starts: np.ndarray  # (U + 1,) superpixel g holds the rows order[starts[g] : starts[g + 1]]

    @property
    def shared(self) -> bool:
        """Whether any superpixel holds more than one input row."""
        return len(self.order) > len(self.positions)

    def lookup(self, lattice_shape: tuple[int, int]) -> np.ndarray:
        """``(R, C)`` int32 array holding each listed superpixel's index, and -1 elsewhere."""
        index = np.full(lattice_shape, -1, dtype=np.int32)
        index[self.positions[:, 0], self.positions[:, 1]] = np.arange(
            len(self.positions), dtype=np.int32
        )
        return index

    def sum_rows(
        self,
        values: np.ndarray,
        superpixels: np.ndarray,
        columns: np.ndarray | Sequence[int] | None = None,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        """Sum the rows of ``(N, G)`` ``values`` within each of the given superpixels.

        Returns ``(len(superpixels), G)`` of ``dtype``, or only the given ``columns`` of it; the
        sums are taken in ``dtype``, so it must be able to hold them.
        ``values`` may be a memory map: without shared superpixels the rows are read once, and
        otherwise :data:`ROW_BLOCK` input rows are read at a time.
        """
        superpixels = np.asarray(superpixels, dtype=np.int64)
        if not self.shared:
            rows = self.order[superpixels]
            if columns is None:
                return np.asarray(values[rows], dtype=dtype)
            return np.asarray(values[np.ix_(rows, columns)], dtype=dtype)

        n_columns = values.shape[1] if columns is None else len(columns)
        out = np.zeros((len(superpixels), n_columns), dtype=dtype)
        # Sums are taken in ``dtype`` and written straight into ``out``: a wider type would cost
        # a converted copy of every block read. Only fractional values asked for as integers are
        # summed in their own type first, so they are not rounded before they are added.
        round_after = np.issubdtype(values.dtype, np.floating) and not np.issubdtype(
            out.dtype, np.floating
        )
        sizes = self.starts[superpixels + 1] - self.starts[superpixels]
        stops = np.cumsum(sizes)
        first = 0
        while first < len(superpixels):
            # Take superpixels until their rows fill a block; always at least one.
            budget = (stops[first - 1] if first else 0) + ROW_BLOCK
            last = max(first + 1, int(np.searchsorted(stops, budget, side="right")))
            chunk_sizes = sizes[first:last]
            offsets = np.cumsum(chunk_sizes) - chunk_sizes
            # Position of every member row within its superpixel's stretch of ``order``.
            within = np.arange(int(chunk_sizes.sum())) - np.repeat(offsets, chunk_sizes)
            rows = self.order[np.repeat(self.starts[superpixels[first:last]], chunk_sizes) + within]
            block = np.asarray(values[rows] if columns is None else values[np.ix_(rows, columns)])
            if round_after:
                out[first:last] = np.add.reduceat(block, offsets, axis=0)
            else:
                np.add.reduceat(block, offsets, axis=0, dtype=out.dtype, out=out[first:last])
            first = last
        return out

    def most_frequent(self, labels: np.ndarray) -> np.ndarray:
        """Reduce ``(N,)`` integer ``labels`` to one per superpixel: the most frequent of its rows.

        Between labels that are equally frequent the smallest one is taken.
        """
        labels = np.asarray(labels)
        if not self.shared:
            return labels[self.order]

        n_superpixels = len(self.positions)
        superpixel = np.repeat(np.arange(n_superpixels), np.diff(self.starts))
        lowest = int(labels.min())
        n_labels = int(labels.max()) - lowest + 1
        pairs = superpixel * n_labels + (labels[self.order].astype(np.int64) - lowest)
        # Each distinct (superpixel, label) pair and how many rows carry it.
        found, counts = np.unique(pairs, return_counts=True)
        found_superpixel, found_label = found // n_labels, found % n_labels
        # Within a superpixel, the most frequent label first and then the smallest label.
        ranked = np.lexsort((found_label, -counts, found_superpixel))
        leads = np.ones(len(ranked), dtype=bool)
        leads[1:] = found_superpixel[ranked][1:] != found_superpixel[ranked][:-1]
        winners = ranked[leads]
        return (found_label[winners] + lowest).astype(labels.dtype)


def group_rows(positions: np.ndarray) -> RowGroups:
    """Group the rows of ``(N, 2)`` superpixel ``positions`` by the superpixel they hold."""
    positions = np.asarray(positions, dtype=np.int32).reshape(-1, 2)
    if len(positions) == 0:
        return RowGroups(positions, np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64))
    keys = _position_keys(positions)
    order = np.argsort(keys, kind="stable").astype(np.int64)
    sorted_keys = keys[order]
    leads = np.ones(len(order), dtype=bool)
    leads[1:] = sorted_keys[1:] != sorted_keys[:-1]
    starts = np.append(np.flatnonzero(leads), len(order)).astype(np.int64)
    return RowGroups(positions[order[starts[:-1]]], order, starts)


def load_row_groups(directory: Path, config: Config, sample: str) -> RowGroups:
    """Read ``<directory>/positions.npy`` of the named sample, grouped by superpixel."""
    return group_rows(load_positions(directory, config, sample))
