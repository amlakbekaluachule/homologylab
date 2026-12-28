"""Filtrations and persistent homology.

A *filtration* is a nested sequence of simplicial complexes
K_0 subset K_1 subset ... subset K_N, recorded here as an ordered list of
(simplex, value) pairs: each simplex enters the complex at its value, and
faces never enter after their cofaces.  As the value grows, homology
classes are *born* (a simplex creates a new cycle) and *die* (a simplex
fills a cycle in).  The standard matrix-reduction algorithm pairs each
creator simplex with the simplex that destroys its class, producing
persistence pairs (birth, death) per dimension.  Long-lived pairs are the
signal; short-lived pairs are noise.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .complex import Simplex, SimplicialComplex, boundary_faces


@dataclass(frozen=True)
class PersistencePair:
    """One homology class: born at ``birth``, dying at ``death``.

    ``death`` is ``math.inf`` for essential classes that never die within
    the filtration.  ``creator`` / ``destroyer`` are the simplices whose
    addition created / destroyed the class (destroyer is None if essential).
    """

    dim: int
    birth: float
    death: float
    creator: Simplex
    destroyer: Simplex | None = None

    @property
    def persistence(self) -> float:
        return self.death - self.birth

    @property
    def is_essential(self) -> bool:
        return math.isinf(self.death)


class Filtration:
    """An ordered list of (simplex, value) entries forming a filtration."""

    # Tie-breaking (documented behaviour): the total order is by value,
    # then dimension (faces before cofaces at equal value), then
    # lexicographic simplex order.  This order is total and deterministic
    # regardless of the order entries are supplied in, so filtrations
    # with many simplices at an identical value (duplicate points,
    # regular grids, collinear configurations) always reduce to the
    # same persistence pairs.
    def __init__(self, entries: Iterable[tuple[Iterable[int], float]]) -> None:
        cleaned: dict[Simplex, float] = {}
        for simplex, value in entries:
            simplex = tuple(sorted({int(v) for v in simplex}))
            if not simplex:
                raise ValueError("empty simplex in filtration")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(
                    "filtration values must be finite; a simplex entering "
                    "at NaN or infinity would corrupt the total order and "
                    "silently produce meaningless persistence pairs"
                )
            # A simplex enters at the earliest value it is given; faces are
            # forced in no later than their cofaces below.
            if simplex not in cleaned or value < cleaned[simplex]:
                cleaned[simplex] = value
        # Close under faces: every face must be present, entering no later
        # than the simplex itself.
        for simplex, value in list(cleaned.items()):
            for size in range(1, len(simplex)):
                for face in combinations(simplex, size):
                    if face not in cleaned or cleaned[face] > value:
                        cleaned[face] = value
        # Total order refining the filtration: by value, then dimension
        # (faces before cofaces at equal value), then lexicographic.
        self._entries: list[tuple[Simplex, float]] = sorted(
            cleaned.items(), key=lambda kv: (kv[1], len(kv[0]), kv[0])
        )

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    @property
    def entries(self) -> list[tuple[Simplex, float]]:
        return list(self._entries)

    @property
    def simplices(self) -> list[Simplex]:
        return [s for s, _ in self._entries]

    @property
    def values(self) -> list[float]:
        return [v for _, v in self._entries]

    def complex_at(self, threshold: float) -> SimplicialComplex:
        """The subcomplex of simplices with value <= threshold."""
        return SimplicialComplex([s for s, v in self._entries if v <= threshold])

    def persistence(self) -> list[PersistencePair]:
        """Compute persistence pairs by standard GF(2) matrix reduction.

        Columns of the total boundary matrix are processed left to right.
        Each column is reduced by earlier columns sharing its lowest
        (largest-index) 1-entry, the *low* pivot.  A column that reduces
        to zero creates a homology class; a column that survives pairs its
        low pivot (the creator) with itself (the destroyer).
        """
        index = {s: i for i, s in enumerate(self.simplices)}
        pivot_column: dict[int, int] = {}  # low row -> reduced column bitset
        paired_creator: dict[int, int] = {}  # creator index -> destroyer index
        creators: list[int] = []

        # Clearing optimisation (Chen-Kerber): process dimensions from
        # high to low.  A simplex already known to be a paired creator
        # (from the dimension above) has a column that reduces to zero,
        # so its reduction can be skipped entirely.
        by_dim: dict[int, list[int]] = {}
        for j, (simplex, _value) in enumerate(self._entries):
            by_dim.setdefault(len(simplex) - 1, []).append(j)
        for dim in sorted(by_dim, reverse=True):
            for j in by_dim[dim]:
                if j in paired_creator:
                    creators.append(j)
                    continue
                simplex = self._entries[j][0]
                column = 0
                for face in boundary_faces(simplex):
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
            creator, birth = self._entries[j]
            destroyer_index = paired_creator.get(j)
            if destroyer_index is None:
                pairs.append(
                    PersistencePair(len(creator) - 1, birth, math.inf, creator, None)
                )
            else:
                destroyer, death = self._entries[destroyer_index]
                pairs.append(
                    PersistencePair(len(creator) - 1, birth, death, creator, destroyer)
                )
        pairs.sort(key=lambda p: (p.dim, p.birth, p.death))
        return pairs


    def persistence_with_representatives(
        self,
    ) -> list[tuple[PersistencePair, tuple[Simplex, ...]]]:
        """Persistence pairs together with a representative cycle each.

        Runs the standard reduction again, this time tracking for every
        column ``j`` both its reduced boundary column ``R_j`` and the
        transformation column ``V_j`` (the chain of same-dimension
        simplices whose boundary is ``R_j``; all arithmetic over GF(2)).

        The representative cycle of a pair is then:

        * finite pair of dimension ``k >= 1``: the support of
          ``R_destroyer``.  This is a genuine ``k``-cycle -- it is the
          boundary of the chain ``V_destroyer``, so its own boundary
          vanishes by d o d = 0 -- and it contains the creator simplex
          (the low pivot of ``R_destroyer``), so it represents the class
          born at the creator, and it is killed exactly by the destroyer.
        * essential pair of dimension ``k >= 1``: the support of
          ``V_creator``.  The creator's column reduces to zero, i.e.
          ``R_creator = d(V_creator) = 0``, so ``V_creator`` is itself a
          cycle; it contains the creator and is never a boundary in the
          filtration (otherwise the class would not be essential).
        * dimension 0: the creator vertex itself, representing its
          connected component.

        Cycles are returned as tuples of simplices in filtration order.
        This recomputation is more expensive than :meth:`persistence`
        (it tracks the transformation matrix and does not use the
        clearing optimisation), so call it only when cycles are needed.
        """
        index = {s: i for i, s in enumerate(self.simplices)}
        pivot_r: dict[int, int] = {}  # low row -> reduced column bitset
        pivot_v: dict[int, int] = {}  # low row -> transformation bitset
        paired_creator: dict[int, int] = {}
        creator_v: dict[int, int] = {}
        creators: list[int] = []

        for j, (simplex, _value) in enumerate(self._entries):
            column = 0
            for face in boundary_faces(simplex):
                column |= 1 << index[face]
            v = 1 << j
            while column:
                low = column.bit_length() - 1
                if low in pivot_r:
                    column ^= pivot_r[low]
                    v ^= pivot_v[low]
                else:
                    pivot_r[low] = column
                    pivot_v[low] = v
                    paired_creator[low] = j
                    break
            else:
                creators.append(j)
                creator_v[j] = v

        def bits_to_simplices(bits: int) -> tuple[Simplex, ...]:
            out = []
            while bits:
                low_bit = bits & -bits
                out.append(self._entries[low_bit.bit_length() - 1][0])
                bits ^= low_bit
            return tuple(out)

        results: list[tuple[PersistencePair, tuple[Simplex, ...]]] = []
        for j in creators:
            creator, birth = self._entries[j]
            dim = len(creator) - 1
            destroyer_index = paired_creator.get(j)
            if dim == 0:
                cycle: tuple[Simplex, ...] = (creator,)
            elif destroyer_index is None:
                cycle = bits_to_simplices(creator_v[j])
            else:
                cycle = bits_to_simplices(pivot_r[j])
            if destroyer_index is None:
                pair = PersistencePair(dim, birth, math.inf, creator, None)
            else:
                destroyer, death = self._entries[destroyer_index]
                pair = PersistencePair(dim, birth, death, creator, destroyer)
            results.append((pair, cycle))
        results.sort(key=lambda pc: (pc[0].dim, pc[0].birth, pc[0].death))
        return results


def representative_cycle(
    filtration: Filtration, pair: PersistencePair
) -> tuple[Simplex, ...]:
    """A representative cycle for ``pair`` of ``filtration``.

    See :meth:`Filtration.persistence_with_representatives` for the
    construction.  Raises ``ValueError`` if ``pair`` is not one of the
    filtration's persistence pairs (matched on dimension, creator and
    destroyer).
    """
    for candidate, cycle in filtration.persistence_with_representatives():
        if (
            candidate.dim == pair.dim
            and candidate.creator == pair.creator
            and candidate.destroyer == pair.destroyer
        ):
            return cycle
    raise ValueError("pair is not a persistence pair of this filtration")


# ---------------------------------------------------------------------------
# Vietoris-Rips filtrations from point clouds
# ---------------------------------------------------------------------------

def pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix of an (n, d) point cloud."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must be an (n, d) array")
    if not np.all(np.isfinite(points)):
        raise ValueError(
            "points must be finite; NaN or infinite coordinates make "
            "distances NaN/infinite and silently corrupt the filtration"
        )
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def rips_filtration(
    points: np.ndarray,
    max_dim: int = 2,
    threshold: float = math.inf,
) -> Filtration:
    """Vietoris-Rips filtration of a point cloud.

    A simplex enters at its diameter (the largest pairwise distance among
    its vertices); vertices enter at 0.  ``max_dim`` is the highest
    homology dimension of interest, so simplices up to dimension
    ``max_dim + 1`` are included -- a k-dimensional class is killed by a
    (k+1)-simplex, and omitting those would leave spurious essential
    classes.  Only simplices with diameter at most ``threshold`` are
    included; cliques are grown from the threshold graph, so sparse
    thresholds stay cheap even for a few hundred points.  With
    ``threshold=inf`` every clique is present, which grows combinatorially
    -- pass a threshold for clouds beyond ~25 points.

    Edge cases (documented behaviour): an empty cloud gives an empty
    filtration (no pairs); a single point gives one essential H0 class;
    duplicate points are allowed -- their zero-distance edges enter at
    value 0, producing zero-persistence H0 pairs.  ``max_dim`` must be
    >= 0 and ``threshold`` must be >= 0 (or ``inf``); NaN thresholds and
    non-finite point coordinates raise ``ValueError``.
    """
    if max_dim < 0:
        raise ValueError(f"max_dim must be >= 0, got {max_dim!r}")
    threshold = float(threshold)
    if math.isnan(threshold) or threshold < 0:
        raise ValueError(
            f"threshold must be >= 0 or inf, got {threshold!r}")
    distances = pairwise_distances(points)
    n = distances.shape[0]
    entries: list[tuple[Simplex, float]] = [((i,), 0.0) for i in range(n)]
    simplex_dim_limit = max_dim + 1
    if simplex_dim_limit < 1 or n < 2:
        return Filtration(entries)

    adjacency: list[set[int]] = [set() for _ in range(n)]
    for i, j in combinations(range(n), 2):
        if distances[i, j] <= threshold:
            adjacency[i].add(j)
            adjacency[j].add(i)
            entries.append(((i, j), float(distances[i, j])))

    def grow(clique: Simplex, candidates: set[int], diameter: float) -> None:
        if len(clique) - 1 >= simplex_dim_limit:
            return
        for v in sorted(candidates):
            if v <= clique[-1]:
                continue
            new_clique = clique + (v,)
            # Incremental diameter: the new clique's diameter is the old
            # diameter or the largest distance from v into the clique --
            # no need to rescan every pair of the new clique.
            new_diameter = diameter
            for u in clique:
                d = float(distances[v, u])
                if d > new_diameter:
                    new_diameter = d
            entries.append((new_clique, new_diameter))
            grow(new_clique, candidates & adjacency[v], new_diameter)

    if simplex_dim_limit >= 2:
        for i in range(n):
            grow((i,), {j for j in adjacency[i] if j > i}, 0.0)
    return Filtration(entries)


def _validate_rips_args(max_dim: int, threshold: float) -> float:
    if max_dim < 0:
        raise ValueError(f"max_dim must be >= 0, got {max_dim!r}")
    threshold = float(threshold)
    if math.isnan(threshold) or threshold < 0:
        raise ValueError(f"threshold must be >= 0 or inf, got {threshold!r}")
    return threshold


def stream_rips_blocks(
    points: np.ndarray,
    max_dim: int = 2,
    threshold: float = math.inf,
    chunk_size: int = 1024,
):
    """Yield the Rips filtration's simplices in blocks of <= chunk_size.

    The construction is genuinely chunked: edges are enumerated and
    tested against ``threshold`` one block at a time (an edge block is
    discarded as soon as it is yielded -- the full edge list is never
    materialised), the threshold graph's adjacency is accumulated
    block by block, and higher-dimensional cliques grown from that
    adjacency are likewise buffered and yielded one block at a time.
    Peak auxiliary memory beyond the adjacency sets and the caller's
    own storage of the result is O(chunk_size).  Concatenating the
    blocks gives exactly the entries of :func:`rips_filtration` on the
    same input (the :class:`Filtration` constructor re-sorts anyway).

    ``chunk_size`` must be a positive integer.
    """
    if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    chunk_size = int(chunk_size)
    threshold = _validate_rips_args(max_dim, threshold)
    distances = pairwise_distances(points)
    n = distances.shape[0]
    simplex_dim_limit = max_dim + 1

    block: list[tuple[Simplex, float]] = []

    def flush():
        nonlocal block
        if block:
            out, block = block, []
            return out
        return None

    # Vertices, in blocks.
    for i in range(n):
        block.append(((i,), 0.0))
        if len(block) >= chunk_size:
            yield block
            block = []
    if n < 2 or simplex_dim_limit < 1:
        if (out := flush()) is not None:
            yield out
        return

    # Edges, enumerated and threshold-tested in blocks; adjacency is
    # accumulated as each block passes through.
    adjacency: list[set[int]] = [set() for _ in range(n)]
    for i, j in combinations(range(n), 2):
        d = float(distances[i, j])
        if d <= threshold:
            adjacency[i].add(j)
            adjacency[j].add(i)
            block.append(((i, j), d))
            if len(block) >= chunk_size:
                yield block
                block = []

    # Higher cliques from the accumulated adjacency, buffered in blocks.
    if simplex_dim_limit >= 2:
        def grow(clique: Simplex, candidates: set[int], diameter: float) -> None:
            if len(clique) - 1 >= simplex_dim_limit:
                return
            for v in sorted(candidates):
                if v <= clique[-1]:
                    continue
                new_diameter = diameter
                for u in clique:
                    d = float(distances[v, u])
                    if d > new_diameter:
                        new_diameter = d
                new_clique = clique + (v,)
                # Size-2 cliques are the edges, already yielded above;
                # only higher cliques are new here.
                if len(new_clique) > 2:
                    block.append((new_clique, new_diameter))
                grow(new_clique, candidates & adjacency[v], new_diameter)

        for i in range(n):
            grow((i,), {j for j in adjacency[i] if j > i}, 0.0)
            # Flush opportunistically between root cliques so a single
            # dense neighbourhood cannot grow the buffer without bound
            # beyond the simplices of one root's clique tree.
            while len(block) >= chunk_size:
                yield block[:chunk_size]
                block = block[chunk_size:]
    if (out := flush()) is not None:
        yield out


def rips_filtration_streaming(
    points: np.ndarray,
    max_dim: int = 2,
    threshold: float = math.inf,
    chunk_size: int = 1024,
) -> Filtration:
    """Rips filtration built by consuming :func:`stream_rips_blocks`.

    The resulting filtration -- and therefore its persistence pairs --
    is identical to :func:`rips_filtration` on the same input; the
    difference is that construction processes edges and cliques in
    blocks of at most ``chunk_size`` instead of materialising the
    whole entry list at once.
    """
    return Filtration(
        entry
        for block in stream_rips_blocks(
            points, max_dim=max_dim, threshold=threshold,
            chunk_size=chunk_size)
        for entry in block
    )


def persistence_pairs(
    points: np.ndarray,
    max_dim: int = 2,
    threshold: float = math.inf,
) -> list[PersistencePair]:
    """Rips persistence pairs of a point cloud, dimensions <= max_dim."""
    pairs = rips_filtration(points, max_dim=max_dim, threshold=threshold).persistence()
    return [p for p in pairs if p.dim <= max_dim]
