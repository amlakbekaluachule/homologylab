"""Persistence diagrams: statistics and distances.

A persistence diagram is the multiset of (birth, death) points of the
persistence pairs in one dimension.  Two diagrams are compared by matching
their points, allowing points to be matched to the diagonal (birth = death)
at cost (death - birth) / 2 under the L-infinity ground metric -- the
standard construction behind the bottleneck and Wasserstein distances.

Both distances are computed exactly for small diagrams: bottleneck by
binary search over a bipartite-matching decision problem, Wasserstein-1
by the Hungarian algorithm on the diagonal-augmented cost matrix.
Essential (infinite-death) classes must agree in count, otherwise the
distance is infinite; they are otherwise ignored, as is standard when
comparing finite diagrams.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .filtration import PersistencePair

Point = tuple[float, float]


def diagram_points(
    pairs: Sequence[PersistencePair], dim: int, include_essential: bool = False
) -> list[Point]:
    """(birth, death) points of pairs in one dimension."""
    return [
        (p.birth, p.death)
        for p in pairs
        if p.dim == dim and (include_essential or not p.is_essential)
    ]


def _essential_count(pairs: Sequence[PersistencePair], dim: int) -> int:
    return sum(1 for p in pairs if p.dim == dim and p.is_essential)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def total_persistence(pairs: Sequence[PersistencePair], dim: int | None = None) -> float:
    """Sum of lifetimes of finite pairs (optionally in one dimension)."""
    return sum(
        p.persistence
        for p in pairs
        if not p.is_essential and (dim is None or p.dim == dim)
    )


def persistence_entropy(pairs: Sequence[PersistencePair], dim: int | None = None) -> float:
    """Shannon entropy of the lifetime distribution (natural log).

    Zero when there is at most one finite pair.  High entropy means many
    features of comparable lifetime; low entropy means a few dominant ones.
    """
    lifetimes = [
        p.persistence
        for p in pairs
        if not p.is_essential and p.persistence > 0 and (dim is None or p.dim == dim)
    ]
    total = sum(lifetimes)
    if total <= 0 or len(lifetimes) < 2:
        return 0.0
    return -sum((l / total) * math.log(l / total) for l in lifetimes)


def longest_lived(
    pairs: Sequence[PersistencePair], dim: int, count: int = 1
) -> list[PersistencePair]:
    """The ``count`` longest-lived pairs in a dimension.

    Essential classes (infinite persistence) sort first.
    """
    in_dim = [p for p in pairs if p.dim == dim]
    return sorted(in_dim, key=lambda p: p.persistence, reverse=True)[:count]


# ---------------------------------------------------------------------------
# Matching machinery
# ---------------------------------------------------------------------------

def _ground_cost(a: Point, b: Point) -> float:
    """L-infinity distance between diagram points."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _diagonal_cost(a: Point) -> float:
    """Cost of matching a point to the diagonal."""
    return (a[1] - a[0]) / 2.0


def _augmented_cost_matrix(a: Sequence[Point], b: Sequence[Point]) -> list[list[float]]:
    """(n+m) x (n+m) cost matrix: points-to-points, points-to-diagonal."""
    n, m = len(a), len(b)
    size = n + m
    cost = [[0.0] * size for _ in range(size)]
    for i in range(n):
        for j in range(m):
            cost[i][j] = _ground_cost(a[i], b[j])
        for j in range(n):
            cost[i][m + j] = _diagonal_cost(a[i]) if j == i else math.inf
    for i in range(m):
        for j in range(m):
            cost[n + i][j] = _diagonal_cost(b[j]) if j == i else math.inf
        # diagonal-to-diagonal block stays 0
    return cost


def _hungarian(cost: list[list[float]]) -> float:
    """Minimum-cost perfect matching of a square cost matrix (Hungarian)."""
    n = len(cost)
    if n == 0:
        return 0.0
    # Potentials formulation, O(n^3).  Columns are 1-indexed; p[j] is the
    # row matched to column j, way[] reconstructs augmenting paths.
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = -1
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    total = 0.0
    for j in range(1, n + 1):
        if p[j]:
            total += cost[p[j] - 1][j - 1]
    return total


def _has_matching(cost: list[list[float]], limit: float) -> bool:
    """True iff a perfect matching exists using only edges of cost <= limit."""
    n = len(cost)
    match_to_row = [-1] * n

    def augment(row: int, seen: list[bool]) -> bool:
        for col in range(n):
            if seen[col] or cost[row][col] > limit:
                continue
            seen[col] = True
            if match_to_row[col] == -1 or augment(match_to_row[col], seen):
                match_to_row[col] = row
                return True
        return False

    return all(augment(row, [False] * n) for row in range(n))


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------

def wasserstein1(
    pairs_a: Sequence[PersistencePair],
    pairs_b: Sequence[PersistencePair],
    dim: int,
) -> float:
    """1-Wasserstein distance between diagrams in one dimension.

    Exact, via the Hungarian algorithm.  Infinite if the numbers of
    essential classes differ.
    """
    if _essential_count(pairs_a, dim) != _essential_count(pairs_b, dim):
        return math.inf
    a = diagram_points(pairs_a, dim)
    b = diagram_points(pairs_b, dim)
    return _hungarian(_augmented_cost_matrix(a, b))


def bottleneck(
    pairs_a: Sequence[PersistencePair],
    pairs_b: Sequence[PersistencePair],
    dim: int,
) -> float:
    """Bottleneck distance between diagrams in one dimension.

    The smallest epsilon such that the diagrams can be matched with every
    point moving at most epsilon (L-infinity).  Exact for small diagrams
    by binary search over the sorted candidate costs.
    """
    if _essential_count(pairs_a, dim) != _essential_count(pairs_b, dim):
        return math.inf
    a = diagram_points(pairs_a, dim)
    b = diagram_points(pairs_b, dim)
    if not a and not b:
        return 0.0
    cost = _augmented_cost_matrix(a, b)
    candidates = sorted({c for row in cost for c in row if math.isfinite(c)})
    lo, hi = 0, len(candidates) - 1
    # Invariant: matching exists at candidates[hi].
    while lo < hi:
        mid = (lo + hi) // 2
        if _has_matching(cost, candidates[mid]):
            hi = mid
        else:
            lo = mid + 1
    return candidates[lo]
