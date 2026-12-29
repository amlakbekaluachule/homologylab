"""Cubical complexes and persistent homology of images.

Simplicial complexes are the natural language for point clouds, but images
-- 2-D photographs, 3-D medical scans, any function sampled on a regular
grid -- come with a geometry of their own.  The cells of a *cubical*
complex are not simplices but elementary cubes: vertices, edges, squares
and cubes (and, in principle, their higher-dimensional analogues, although
this module supports the 2-D and 3-D grids that images actually use).

Elementary cubes
----------------
Fix a grid of shape ``(n_0, ..., n_{d-1})``; its points are the integer
lattice points ``x`` with ``0 <= x_a < n_a``.  An *elementary interval* is
either a single point ``{k}`` or a unit segment ``[k, k + 1]``.  An
*elementary cube* is a product of elementary intervals, one per axis.  It
is therefore determined by two pieces of data:

* its *lower corner* ``x``, the smallest lattice point it contains, and
* the set ``A`` of *extension axes* along which it is a segment rather
  than a point.

A cube with ``|A| = k`` is a *k-cell*: ``A`` empty gives a vertex, one axis
gives an edge, two axes a square, three axes a (solid) cube.  For example
the square with lower corner ``(2, 3)`` extending along both axes has
vertices ``(2, 3)``, ``(3, 3)``, ``(2, 4)`` and ``(3, 4)``.

The *boundary* of a cell drops one extension axis at a time.  For each
axis ``a`` in ``A`` there are two faces: the *lower* face, obtained by
keeping the lower corner and deleting ``a`` from ``A``, and the *upper*
face, obtained by additionally shifting the lower corner one step along
``a``.  Over GF(2) signs vanish, so the boundary is simply the mod-2 sum
of those ``2|A|`` faces::

    d(Q) = sum_{a in A} ( Q_{a, lower} + Q_{a, upper} ).

Applying the formula twice gives zero -- every codimension-2 face of a
cube is reached in exactly two ways, which cancel mod 2 -- so ``d o d = 0``
and homology is well defined, exactly as in the simplicial setting.

Lower-star filtration
---------------------
A grayscale image assigns a number ``f(x)`` to every grid point ``x``.
The *lower-star filtration* lets each cell enter at the largest value
among its vertices::

    f(Q) = max { f(x) : x a vertex of Q }.

Faces have fewer vertices than their cofaces, so ``f(face) <= f(cell)``:
faces never enter after the cells they bound, and the sublevel sets
``K_t = {Q : f(Q) <= t}`` form a filtration of cubical complexes.  A cell
of ``K_t`` is precisely a cell all of whose sample points are already
"on" at level ``t``, which is what makes the lower-star filtration the
right model for thresholding an image: ``K_t`` is the cubical complex
spanned by the pixels whose value is at most ``t``.

Persistence
-----------
Ordering the cells by ``(value, dimension, key)`` refines the filtration
to a total order in which every face precedes its cofaces, and the
standard GF(2) matrix reduction -- the same algorithm as in
:mod:`homologylab.filtration`, re-implemented here because cells are not
simplices -- pairs each creator cell with the cell that destroys its
homology class.  The output is a list of
:class:`~homologylab.filtration.PersistencePair`, so the diagram
utilities of :mod:`homologylab.diagram` apply unchanged.  The creator and
destroyer fields carry an *encoded cell*: the tuple
``(lower_corner, extension_axes)``, which :func:`decode_cell` turns back
into a :class:`CubicalCell`.

Scope and honesty
-----------------
Only 2-D and 3-D images are supported, coefficients are GF(2), and the
reduction stores one Python-int bitset per column, like the rest of the
package.  That is comfortable for images up to a few tens of thousands of
cells (a 12 x 12 x 12 volume already has 12 167 cells... a 16-cubed volume
has over 29 000); it is not a competitor for specialised libraries such as
GUDHI on megapixel images.  Within that scope the results are exact.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from .filtration import PersistencePair
from .gf2 import rank_gf2

__all__ = [
    "CubicalCell",
    "CubicalFiltration",
    "annulus_mask",
    "betti_at",
    "binary_annulus",
    "binary_disk",
    "binary_ring",
    "cell_boundary",
    "cell_count",
    "cell_counts",
    "cell_dimension",
    "cell_filtration_value",
    "cell_key",
    "cell_vertices",
    "cubical_filtration_values",
    "cubical_persistence",
    "decode_cell",
    "encode_cell",
    "enumerate_cells",
    "euler_characteristic_at",
    "gaussian_image",
    "grayscale_ring",
    "hollow_shell_3d",
    "mask_to_image",
    "solid_ball_3d",
    "sublevel_cells",
    "two_blobs",
    "validate_image",
]


# ---------------------------------------------------------------------------
# Elementary cubes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CubicalCell:
    """An elementary cube: a lower corner plus its extension axes.

    ``lower`` is the tuple of grid coordinates of the smallest vertex of
    the cell and ``axes`` the sorted tuple of axes along which the cell
    extends by one unit.  ``CubicalCell((2, 3), ())`` is the vertex
    ``(2, 3)``; ``CubicalCell((2, 3), (0,))`` is the horizontal edge from
    ``(2, 3)`` to ``(3, 3)``; ``CubicalCell((2, 3), (0, 1))`` is the unit
    square with corners ``(2, 3)``, ``(3, 3)``, ``(2, 4)``, ``(3, 4)``.
    """

    lower: tuple[int, ...]
    axes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        lower = tuple(int(c) for c in self.lower)
        axes = tuple(sorted({int(a) for a in self.axes}))
        if not lower:
            raise ValueError("a cell needs at least one coordinate")
        if any(c < 0 for c in lower):
            raise ValueError("cell coordinates must be non-negative")
        if any(a < 0 or a >= len(lower) for a in axes):
            raise ValueError("extension axis out of range for the cell")
        # The dataclass is frozen, so normalise through object.__setattr__.
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "axes", axes)

    @property
    def dim(self) -> int:
        """The dimension of the cell: the number of extension axes."""
        return len(self.axes)

    @property
    def ambient_dim(self) -> int:
        """The dimension of the grid the cell lives in."""
        return len(self.lower)

    @property
    def key(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """A hashable, totally ordered identifier for the cell."""
        return (self.lower, self.axes)

    def as_tuple(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The encoding stored in persistence pairs; see :func:`encode_cell`."""
        return (self.lower, self.axes)

    def vertices(self) -> list[tuple[int, ...]]:
        """The grid points of the cell; see :func:`cell_vertices`."""
        return cell_vertices(self)

    def boundary(self) -> list["CubicalCell"]:
        """The codimension-1 faces of the cell; see :func:`cell_boundary`."""
        return cell_boundary(self)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"CubicalCell(lower={self.lower}, axes={self.axes})"


def encode_cell(cell: CubicalCell) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Encode a cell as the plain tuple stored in a persistence pair.

    The encoding is ``(lower_corner, extension_axes)`` -- exactly the data
    that defines the cell -- so it is lossless and hashable.
    """
    if not isinstance(cell, CubicalCell):
        raise TypeError("encode_cell expects a CubicalCell")
    return (tuple(cell.lower), tuple(cell.axes))


def decode_cell(encoded: Sequence) -> CubicalCell:
    """Recover the :class:`CubicalCell` stored in a persistence pair."""
    try:
        lower, axes = encoded
    except (TypeError, ValueError) as exc:
        raise ValueError(f"not an encoded cubical cell: {encoded!r}") from exc
    return CubicalCell(tuple(int(c) for c in lower), tuple(int(a) for a in axes))


def cell_dimension(cell: CubicalCell) -> int:
    """The dimension of a cell: ``len(cell.axes)``."""
    return len(cell.axes)


def cell_key(cell: CubicalCell) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The sort key identifying a cell among cells of the same dimension."""
    return (cell.lower, cell.axes)


def cell_vertices(cell: CubicalCell) -> list[tuple[int, ...]]:
    """All grid points of a cell, in lexicographic order.

    A k-cell has ``2 ** k`` vertices: for every subset of the extension
    axes, the lower corner shifted by one along exactly those axes.
    """
    vertices = []
    for offsets in product((0, 1), repeat=len(cell.axes)):
        vertex = list(cell.lower)
        for axis, offset in zip(cell.axes, offsets):
            vertex[axis] += offset
        vertices.append(tuple(vertex))
    return sorted(vertices)


def cell_boundary(cell: CubicalCell) -> list[CubicalCell]:
    """The codimension-1 faces in the GF(2) boundary of a cell.

    For each extension axis ``a`` there are two faces, both obtained by
    dropping ``a`` from the extension axes: the lower face keeps the
    lower corner, the upper face shifts it one step along ``a``.  A
    vertex has empty boundary; a k-cell has exactly ``2k`` faces.
    Applying this function twice always yields every cell an even number
    of times -- ``d o d = 0`` -- which the tests check exhaustively on
    small grids.
    """
    faces: list[CubicalCell] = []
    for axis in cell.axes:
        remaining = tuple(a for a in cell.axes if a != axis)
        faces.append(CubicalCell(cell.lower, remaining))
        upper = list(cell.lower)
        upper[axis] += 1
        faces.append(CubicalCell(tuple(upper), remaining))
    return faces


def is_valid_cell(cell: CubicalCell, shape: Sequence[int]) -> bool:
    """Whether a cell fits inside a grid of the given shape.

    Every vertex must be a grid point: along an extension axis the lower
    corner may go up to ``shape[a] - 2`` (the cell reaches one further),
    along any other axis up to ``shape[a] - 1``.
    """
    if len(shape) != cell.ambient_dim:
        return False
    for axis, coordinate in enumerate(cell.lower):
        limit = shape[axis] - 2 if axis in cell.axes else shape[axis] - 1
        if coordinate < 0 or coordinate > limit:
            return False
    return True


# ---------------------------------------------------------------------------
# Images and cell enumeration
# ---------------------------------------------------------------------------

def validate_image(image: np.ndarray) -> np.ndarray:
    """Validate an image and return it as a float numpy array.

    Images must be non-empty 2-D or 3-D arrays.  Non-finite values are
    rejected: NaN has no place in a filtration, since every comparison
    with NaN is false and the resulting order would be meaningless,
    and an infinite value would put cells at infinity and produce
    persistence pairs born and dying at ``inf`` whose persistence is
    NaN -- silently corrupting every downstream diagram statistic.
    """
    array = np.asarray(image, dtype=float)
    if array.ndim not in (2, 3):
        raise ValueError(
            f"cubical persistence supports 2-D and 3-D images, got {array.ndim}-D"
        )
    if array.size == 0 or any(side == 0 for side in array.shape):
        raise ValueError("image must be non-empty")
    if not np.isfinite(array).all():
        raise ValueError("image contains NaN or infinite values")
    return array


def _validate_shape(shape: Sequence[int]) -> tuple[int, ...]:
    shape = tuple(int(side) for side in shape)
    if len(shape) not in (2, 3):
        raise ValueError(f"grid shape must be 2-D or 3-D, got {shape}")
    if any(side <= 0 for side in shape):
        raise ValueError(f"grid sides must be positive, got {shape}")
    return shape


def enumerate_cells(shape: Sequence[int]) -> Iterator[CubicalCell]:
    """Yield every elementary cube of a grid, grouped by dimension.

    For each subset ``A`` of axes -- the extension axes of the cells being
    built -- the lower corner ranges over all coordinates that keep the
    cell inside the grid: ``0 .. shape[a] - 2`` along axes in ``A`` and
    ``0 .. shape[a] - 1`` along the others.  Cells are yielded dimension
    by dimension, lexicographically within each dimension.
    """
    shape = _validate_shape(shape)
    ambient = len(shape)
    for size in range(ambient + 1):
        for axes in combinations(range(ambient), size):
            ranges = [
                range(shape[a] - 1) if a in axes else range(shape[a])
                for a in range(ambient)
            ]
            for lower in product(*ranges):
                yield CubicalCell(tuple(lower), tuple(axes))


def cell_count(shape: Sequence[int], dim: int) -> int:
    """The number of cells of one dimension in a grid, computed in closed form.

    Choosing the extension axes first (``dim`` of the ambient axes), each
    axis contributes a factor ``shape[a] - 1`` if it is an extension axis
    (the lower corner must leave room for the cell) and ``shape[a]``
    otherwise.
    """
    shape = _validate_shape(shape)
    ambient = len(shape)
    if dim < 0 or dim > ambient:
        return 0
    total = 0
    for axes in combinations(range(ambient), dim):
        count = 1
        for axis in range(ambient):
            count *= shape[axis] - 1 if axis in axes else shape[axis]
        total += count
    return total


def cell_counts(shape: Sequence[int]) -> list[int]:
    """``[n_0, n_1, ..., n_d]``: the number of cells in each dimension."""
    shape = _validate_shape(shape)
    return [cell_count(shape, dim) for dim in range(len(shape) + 1)]


def cell_filtration_value(cell: CubicalCell, image: np.ndarray) -> float:
    """The lower-star value of a cell: the max of its vertices' values."""
    array = np.asarray(image, dtype=float)
    return float(max(array[vertex] for vertex in cell_vertices(cell)))


def _ordered_entries(
    image: np.ndarray, max_cell_dim: int | None = None
) -> list[tuple[CubicalCell, float]]:
    """All (cell, value) pairs in filtration order.

    The order is by value, then dimension, then cell key.  Because a
    face's value never exceeds its cofaces' values and a face's dimension
    is strictly smaller, every face precedes every coface in this order --
    exactly what the matrix reduction requires.
    """
    array = validate_image(image)
    if max_cell_dim is None:
        max_cell_dim = array.ndim
    entries = [
        (cell, cell_filtration_value(cell, array))
        for cell in enumerate_cells(array.shape)
        if cell.dim <= max_cell_dim
    ]
    entries.sort(key=lambda entry: (entry[1], entry[0].dim, entry[0].key))
    return entries


def cubical_filtration_values(
    image: np.ndarray,
) -> list[tuple[CubicalCell, float]]:
    """The full lower-star filtration as ordered (cell, value) entries."""
    return _ordered_entries(image)


def sublevel_cells(image: np.ndarray, threshold: float) -> list[CubicalCell]:
    """The cells of the sublevel complex ``K_threshold``, in filtration order."""
    return [cell for cell, value in _ordered_entries(image) if value <= threshold]


class CubicalFiltration:
    """The lower-star filtration of an image, as an ordered entry list.

    This is the cubical analogue of
    :class:`homologylab.filtration.Filtration`: ``entries`` holds every
    cell of the grid together with its lower-star value, sorted so that
    faces always precede their cofaces.
    """

    def __init__(self, image: np.ndarray) -> None:
        self._image = validate_image(image)
        self._entries = _ordered_entries(self._image)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[tuple[CubicalCell, float]]:
        return iter(self._entries)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"CubicalFiltration(shape={self._image.shape}, "
            f"cells={len(self._entries)})"
        )

    @property
    def image(self) -> np.ndarray:
        """A copy of the image this filtration was built from."""
        return np.array(self._image, copy=True)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._image.shape)

    @property
    def entries(self) -> list[tuple[CubicalCell, float]]:
        return list(self._entries)

    @property
    def cells(self) -> list[CubicalCell]:
        return [cell for cell, _ in self._entries]

    @property
    def values(self) -> list[float]:
        return [value for _, value in self._entries]

    def cells_at(self, threshold: float) -> list[CubicalCell]:
        """The cells present at a threshold: those with value <= threshold."""
        return [cell for cell, value in self._entries if value <= threshold]

    def cell_counts(self) -> list[int]:
        """The number of cells of the full grid in each dimension."""
        return cell_counts(self.shape)

    def persistence(self, max_dim: int | None = None) -> list[PersistencePair]:
        """Persistence pairs of this filtration; see :func:`cubical_persistence`."""
        return _persistence(self._entries, self._image.ndim, max_dim)


# ---------------------------------------------------------------------------
# Persistence by GF(2) matrix reduction
# ---------------------------------------------------------------------------

def _reduce_entries(
    entries: list[tuple[CubicalCell, float]],
) -> list[PersistencePair]:
    """Pair creators with destroyers by standard GF(2) matrix reduction.

    Columns of the total boundary matrix are stored as Python-int bitsets
    over the global cell order, exactly as in the simplicial code.  The
    *clearing* optimisation of Chen and Kerber applies verbatim: columns
    are processed from the highest dimension downwards, and a cell that
    has already appeared as the lowest row (the *low*) of a reduced
    column from one dimension up is a creator whose own column is known
    in advance to reduce to zero, so reducing it can be skipped.  Clearing
    is natural here -- it needs nothing about cells beyond their boundary
    and dimension -- so, unlike a simplicial-specific shortcut, there is
    no reason to leave it out.
    """
    index = {cell: i for i, (cell, _value) in enumerate(entries)}
    pivot_column: dict[int, int] = {}  # low row -> reduced column bitset
    paired_creator: dict[int, int] = {}  # creator index -> destroyer index
    creators: list[int] = []

    by_dim: dict[int, list[int]] = {}
    for j, (cell, _value) in enumerate(entries):
        by_dim.setdefault(cell.dim, []).append(j)

    for dim in sorted(by_dim, reverse=True):
        for j in by_dim[dim]:
            if j in paired_creator:
                # Clearing: this cell's class is destroyed by the column
                # that paired it, so its own column reduces to zero.
                creators.append(j)
                continue
            cell = entries[j][0]
            column = 0
            for face in cell_boundary(cell):
                column |= 1 << index[face]
            while column:
                low = column.bit_length() - 1
                if low in pivot_column:
                    column ^= pivot_column[low]
                else:
                    pivot_column[low] = column
                    paired_creator[low] = j
                    break
            else:
                # Reduced to zero (or a vertex): creates a class.
                creators.append(j)

    pairs: list[PersistencePair] = []
    for j in creators:
        creator, birth = entries[j]
        destroyer_index = paired_creator.get(j)
        if destroyer_index is None:
            pairs.append(
                PersistencePair(
                    creator.dim, birth, math.inf, encode_cell(creator), None
                )
            )
        else:
            destroyer, death = entries[destroyer_index]
            pairs.append(
                PersistencePair(
                    creator.dim,
                    birth,
                    death,
                    encode_cell(creator),
                    encode_cell(destroyer),
                )
            )
    pairs.sort(key=lambda pair: (pair.dim, pair.birth, pair.death))
    return pairs


def _persistence(
    entries: list[tuple[CubicalCell, float]],
    ambient_dim: int,
    max_dim: int | None,
) -> list[PersistencePair]:
    """Persistence pairs from precomputed entries, honouring ``max_dim``.

    A class in dimension ``k`` is destroyed by a ``(k + 1)``-cell, so
    computing pairs through dimension ``max_dim`` requires the cells up
    to dimension ``max_dim + 1``; including fewer would leave classes
    spuriously essential.
    """
    if max_dim is not None:
        if max_dim < 0:
            raise ValueError("max_dim must be non-negative")
        cell_limit = min(ambient_dim, max_dim + 1)
        entries = [entry for entry in entries if entry[0].dim <= cell_limit]
    pairs = _reduce_entries(entries)
    if max_dim is not None:
        pairs = [pair for pair in pairs if pair.dim <= max_dim]
    return pairs


def cubical_persistence(
    image: np.ndarray, max_dim: int | None = None
) -> list[PersistencePair]:
    """Persistence pairs of an image under the lower-star filtration.

    ``image`` is a 2-D or 3-D array; grid points carry the image values
    and every cell enters at the maximum of its vertices' values.  The
    result is a list of :class:`PersistencePair` sorted by dimension,
    birth and death, with creator/destroyer given as encoded cells (see
    :func:`encode_cell`).  With ``max_dim=None`` pairs are returned in
    every dimension; otherwise only dimensions up to ``max_dim``, with
    the ``(max_dim + 1)``-cells that destroy those classes still included
    in the computation.
    """
    array = validate_image(image)
    entries = _ordered_entries(array)
    return _persistence(entries, array.ndim, max_dim)


# ---------------------------------------------------------------------------
# Betti numbers of sublevel complexes
# ---------------------------------------------------------------------------

def betti_at(image: np.ndarray, threshold: float) -> list[int]:
    """Betti numbers ``[beta_0, ..., beta_{d-1}]`` of the sublevel complex.

    ``K_threshold`` is the cubical complex of cells whose lower-star
    value is at most ``threshold``.  The numbers are derived from the
    persistence pairs of the full filtration: by the fundamental theorem
    of persistent homology, the classes alive at a threshold form a basis
    of the homology of the sublevel complex at that threshold, so
    counting alive pairs per dimension gives its Betti numbers.
    """
    array = validate_image(image)
    ambient = array.ndim
    pairs = cubical_persistence(array)
    betti = [0] * ambient
    for pair in pairs:
        if pair.dim >= ambient:
            continue
        if pair.birth <= threshold and (pair.is_essential or pair.death > threshold):
            betti[pair.dim] += 1
    return betti


def _betti_via_boundary_ranks(image: np.ndarray, threshold: float) -> list[int]:
    """Betti numbers computed directly from boundary-matrix ranks.

    An independent route to the same numbers as :func:`betti_at`, used
    as a cross-check: with ``n_k`` the number of k-cells present at the
    threshold and ``d_k`` the k-th boundary matrix of the sublevel
    complex, ``beta_k = n_k - rank(d_k) - rank(d_{k+1})`` over GF(2).
    """
    array = validate_image(image)
    ambient = array.ndim
    present = sublevel_cells(array, threshold)
    by_dim: dict[int, list[CubicalCell]] = {}
    for cell in present:
        by_dim.setdefault(cell.dim, []).append(cell)

    def boundary_rank(dim: int) -> int:
        if dim <= 0 or not by_dim.get(dim):
            return 0
        row_index = {cell: i for i, cell in enumerate(by_dim.get(dim - 1, []))}
        columns = []
        for cell in by_dim[dim]:
            bits = 0
            for face in cell_boundary(cell):
                bits |= 1 << row_index[face]
            columns.append(bits)
        return rank_gf2(columns)

    return [
        len(by_dim.get(k, [])) - boundary_rank(k) - boundary_rank(k + 1)
        for k in range(ambient)
    ]


def euler_characteristic_at(image: np.ndarray, threshold: float) -> int:
    """The Euler characteristic of the sublevel complex at ``threshold``.

    ``chi = sum_k (-1)^k n_k`` over the cells present at the threshold.
    For any finite complex this equals the alternating sum of the Betti
    numbers, which the tests use as a cheap global consistency check.
    """
    array = validate_image(image)
    total = 0
    for cell, value in _ordered_entries(array):
        if value <= threshold:
            total += (-1) ** cell.dim
    return total


# ---------------------------------------------------------------------------
# Synthetic images
# ---------------------------------------------------------------------------

def _validate_center(center: Sequence[int], ambient: int) -> tuple[float, ...]:
    center = tuple(float(c) for c in center)
    if len(center) != ambient:
        raise ValueError(f"center must have {ambient} coordinates, got {center}")
    return center


def _distance_field(
    shape: Sequence[int], center: Sequence[float]
) -> np.ndarray:
    """Euclidean distance from ``center`` at every grid point."""
    shape = _validate_shape(shape)
    center = _validate_center(center, len(shape))
    axes = [np.arange(side, dtype=float) for side in shape]
    grids = np.meshgrid(*axes, indexing="ij")
    squared = np.zeros(shape, dtype=float)
    for grid, coordinate in zip(grids, center):
        squared += (grid - coordinate) ** 2
    return np.sqrt(squared)


def _validate_radius(radius: float, name: str = "radius") -> float:
    radius = float(radius)
    if radius < 0:
        raise ValueError(f"{name} must be non-negative, got {radius}")
    return radius


def mask_to_image(
    mask: np.ndarray, foreground: float = 0.0, background: float = 1.0
) -> np.ndarray:
    """Turn a boolean mask into a grayscale image.

    Masked (foreground) points get the ``foreground`` value and the rest
    the ``background`` value, so with the defaults the sublevel complex
    at any threshold in ``[0, 1)`` is exactly the foreground complex.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim not in (2, 3):
        raise ValueError(f"mask must be 2-D or 3-D, got {mask.ndim}-D")
    if mask.size == 0:
        raise ValueError("mask must be non-empty")
    return np.where(mask, float(foreground), float(background))


def binary_disk(
    shape: Sequence[int], center: Sequence[float], radius: float
) -> np.ndarray:
    """A filled disk: 0.0 inside, 1.0 outside (2-D images only).

    The disk is the set of grid points at distance at most ``radius``
    from ``center``.  As a sublevel complex at threshold 0 it is a
    polyomino-style disk: connected and without holes for the radii used
    in practice (radius at least about 1.5, so the set is thick enough
    not to pinch into diagonal-only contacts).
    """
    shape = _validate_shape(shape)
    if len(shape) != 2:
        raise ValueError("binary_disk is a 2-D helper")
    radius = _validate_radius(radius)
    distances = _distance_field(shape, center)
    return mask_to_image(distances <= radius)


def annulus_mask(
    shape: Sequence[int],
    center: Sequence[float],
    inner_radius: float,
    outer_radius: float,
) -> np.ndarray:
    """Boolean mask of an annulus: ``inner_radius <= distance <= outer_radius``."""
    inner_radius = _validate_radius(inner_radius, "inner_radius")
    outer_radius = _validate_radius(outer_radius, "outer_radius")
    if outer_radius < inner_radius:
        raise ValueError("outer_radius must be at least inner_radius")
    distances = _distance_field(shape, center)
    return (distances >= inner_radius) & (distances <= outer_radius)


def binary_annulus(
    shape: Sequence[int],
    center: Sequence[float],
    inner_radius: float,
    outer_radius: float,
) -> np.ndarray:
    """An annulus as an image: 0.0 on the ring, 1.0 elsewhere (2-D only)."""
    shape = _validate_shape(shape)
    if len(shape) != 2:
        raise ValueError("binary_annulus is a 2-D helper")
    return mask_to_image(annulus_mask(shape, center, inner_radius, outer_radius))


def binary_ring(
    shape: Sequence[int],
    center: Sequence[float],
    radius: float,
    width: float = 3.0,
) -> np.ndarray:
    """A ring as an image: 0.0 near the circle of the given radius, else 1.0.

    The ring is the set of grid points with
    ``|distance - radius| <= width / 2``.  The default width of 3 makes
    the ring several pixels thick, which matters: a one-pixel ring can
    touch itself only diagonally, and diagonal contacts are *not* edges
    of a cubical complex, so such a ring falls apart into arcs.  A thick
    ring, by contrast, has the homotopy type of a circle.
    """
    width = float(width)
    if width <= 0:
        raise ValueError("width must be positive")
    radius = _validate_radius(radius)
    return binary_annulus(
        shape, center, max(radius - width / 2.0, 0.0), radius + width / 2.0
    )


def two_blobs(
    shape: Sequence[int],
    centers: Sequence[Sequence[float]],
    radius: float,
) -> np.ndarray:
    """Two separated filled disks (or balls): 0.0 inside either, 1.0 outside.

    ``centers`` must contain exactly two centres, far enough apart (more
    than twice ``radius``, plus a gap) that the blobs are disjoint and do
    not touch, not even at a corner.
    """
    shape = _validate_shape(shape)
    centers = list(centers)
    if len(centers) != 2:
        raise ValueError(f"two_blobs needs exactly two centers, got {len(centers)}")
    radius = _validate_radius(radius)
    mask = np.zeros(shape, dtype=bool)
    for center in centers:
        mask |= _distance_field(shape, center) <= radius
    return mask_to_image(mask)


def solid_ball_3d(
    shape: Sequence[int], center: Sequence[float], radius: float
) -> np.ndarray:
    """A solid ball: 0.0 inside, 1.0 outside (3-D images only)."""
    shape = _validate_shape(shape)
    if len(shape) != 3:
        raise ValueError("solid_ball_3d is a 3-D helper")
    radius = _validate_radius(radius)
    distances = _distance_field(shape, center)
    return mask_to_image(distances <= radius)


def hollow_shell_3d(
    shape: Sequence[int],
    center: Sequence[float],
    radius: float,
    thickness: float = 2.0,
) -> np.ndarray:
    """A hollow spherical shell: 0.0 on the shell, 1.0 elsewhere (3-D only).

    The shell is the set of grid points with
    ``radius - thickness < distance <= radius``: the solid ball of the
    given radius with its inner ball of radius ``radius - thickness``
    removed, leaving a void of radius about ``radius - thickness``
    enclosed by a wall ``thickness`` voxels thick.

    Why not the naive one-voxel band ``|distance - radius| <= 0.5``?
    Because in the vertex lower-star model such a band is *not* a closed
    surface: wherever the sphere steps diagonally across a unit square,
    that square is missing from the complex, and the band's complex
    turns out to have dozens of independent loops and no enclosed void
    at all (``beta_2 = 0``).  A wall two voxels thick, by contrast, is
    filled in by squares and cubes wherever it turns, and its sublevel
    complex at threshold 0 has the homology of a sphere:
    ``beta = [1, 0, 1]``.  The thin band remains available as
    ``mask_to_image(np.abs(distances - radius) <= 0.5)`` for anyone who
    wants to see the difference.
    """
    shape = _validate_shape(shape)
    if len(shape) != 3:
        raise ValueError("hollow_shell_3d is a 3-D helper")
    radius = _validate_radius(radius)
    thickness = float(thickness)
    if thickness <= 0:
        raise ValueError("thickness must be positive")
    if thickness >= radius:
        raise ValueError("thickness must be smaller than radius, else no void")
    distances = _distance_field(shape, center)
    shell = (distances > radius - thickness) & (distances <= radius)
    return mask_to_image(shell)


def grayscale_ring(
    shape: Sequence[int],
    center: Sequence[float],
    radius: float,
    width: float = 3.0,
    ring_value: float = 0.0,
    fill_value: float = 3.0,
    background_value: float = 1.0,
) -> np.ndarray:
    """A grayscale ring whose hole fills at a known, separate value.

    Grid points on the ring (``|distance - radius| <= width / 2``) get
    ``ring_value``; points strictly inside the ring get ``fill_value``;
    everything else gets ``background_value``.  With the defaults the
    loop class is born at 0, survives the arrival of the background at 1,
    and dies exactly at 3, when the interior points enter and the cells
    spanning the hole appear -- a lower-star persistence pair whose
    birth and death are known by construction.
    """
    shape = _validate_shape(shape)
    if len(shape) != 2:
        raise ValueError("grayscale_ring is a 2-D helper")
    radius = _validate_radius(radius)
    width = float(width)
    if width <= 0:
        raise ValueError("width must be positive")
    distances = _distance_field(shape, center)
    image = np.full(shape, float(background_value), dtype=float)
    image[distances < radius - width / 2.0] = float(fill_value)
    image[np.abs(distances - radius) <= width / 2.0] = float(ring_value)
    return image


def gaussian_image(
    shape: Sequence[int],
    centers: Sequence[Sequence[float]],
    sigma: float = 1.5,
    amplitude: float = 1.0,
) -> np.ndarray:
    """A smooth grayscale image: a sum of Gaussian bumps (negated).

    The image is ``-amplitude * sum exp(-dist^2 / (2 sigma^2))`` over the
    given centres, so the bumps are *wells*: sublevel sets grow out of
    the centres as the threshold rises, merging when the wells meet.
    Useful for tests and examples that want genuinely grayscale (not
    merely binary) input with predictable components.
    """
    shape = _validate_shape(shape)
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    image = np.zeros(shape, dtype=float)
    for center in centers:
        distances = _distance_field(shape, center)
        image -= float(amplitude) * np.exp(-(distances**2) / (2.0 * sigma**2))
    return image
