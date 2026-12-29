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

import numpy as np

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
    """Minimum-cost perfect matching of a square cost matrix (Hungarian).

    Potentials formulation, O(n^3).  Columns are 1-indexed; p[j] is
    the row matched to column j, way[] reconstructs augmenting paths.
    For matrices of order >= 32 the inner column scan is vectorised
    with NumPy (the same algorithm, with the same first-index
    tie-breaking; the optimal value agrees with the pure-Python loop
    up to floating-point summation order in the final total); below
    that the pure-Python loop is faster than the array setup.  The
    vectorised path matters in practice: the augmented matrix of a
    few-hundred-point diagram has order ~900, where the pure-Python
    scan needed ~30 s per call and the vectorised scan ~6 s.
    """
    n = len(cost)
    if n == 0:
        return 0.0
    if n >= 32:
        return _hungarian_vectorised(cost)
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


def _hungarian_vectorised(cost: list[list[float]]) -> float:
    """The potentials Hungarian algorithm with a NumPy inner scan.

    Identical algorithm and tie-breaking to :func:`_hungarian`'s
    pure-Python loop (strict ``<`` for ``minv`` updates, first index
    winning the ``delta`` minimum -- ``np.argmin`` semantics), with
    the per-column updates done as array operations.  The final total
    is summed from the original list matrix, in the same order.
    """
    n = len(cost)
    matrix = np.asarray(cost, dtype=float)
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int)
    way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, math.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            cur = matrix[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:] = np.where(better, cur, minv[1:])
            way[1:] = np.where(better, j0, way[1:])
            candidates = np.where(free, minv[1:], math.inf)
            j1 = int(np.argmin(candidates)) + 1
            delta = float(minv[j1])
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
    total = 0.0
    for j in range(1, n + 1):
        if p[j]:
            total += cost[int(p[j]) - 1][j - 1]
    return total


def _has_matching(cost: list[list[float]], limit: float) -> bool:
    """True iff a perfect matching exists using only edges of cost <= limit.

    Hopcroft-Karp over adjacency lists precomputed for this limit,
    in the standard layered formulation: BFS assigns each row its
    alternating distance from the free rows and records ``dist_nil``,
    the length of a shortest augmenting path; DFS then only follows
    edges that step from layer k to layer k + 1 (distances strictly
    increase along a descent, so no visited set is needed and no
    cycle is possible), pruning exhausted rows to infinite distance
    for the rest of the phase.  A phase that finds no augmenting
    path (``dist_nil`` infinite) proves the matching maximum.

    The previous implementation ran Kuhn's augmenting-path search
    directly over the dense cost matrix: on the ~900 x 900 augmented
    matrices of a few-hundred-point diagram it needed ~3 s per call,
    and :func:`bottleneck` calls it ~log2(#candidate costs) times,
    which made one bottleneck evaluation take ~30 s.  Precomputing
    the (at small limits, sparse) adjacency once per call and using
    Hopcroft-Karp brings a call down to ~0.06 s on the same matrices.
    The DFS is iterative so augmenting paths of any length cannot
    hit the recursion limit.
    """
    n = len(cost)
    adjacency = [
        [col for col in range(n) if cost[row][col] <= limit]
        for row in range(n)
    ]
    pair_row = [-1] * n  # row -> matched column
    pair_col = [-1] * n  # column -> matched row
    dist = [math.inf] * n
    dist_nil = math.inf

    def bfs() -> bool:
        """Layer rows by alternating distance; set ``dist_nil``."""
        nonlocal dist_nil
        queue: list[int] = []
        for row in range(n):
            if pair_row[row] == -1:
                dist[row] = 0
                queue.append(row)
            else:
                dist[row] = math.inf
        dist_nil = math.inf
        head = 0
        while head < len(queue):
            row = queue[head]
            head += 1
            if dist[row] < dist_nil:
                for col in adjacency[row]:
                    other = pair_col[col]
                    if other == -1:
                        dist_nil = dist[row] + 1
                    elif dist[other] == math.inf:
                        dist[other] = dist[row] + 1
                        queue.append(other)
        return dist_nil != math.inf

    def dfs(start: int) -> bool:
        """Find one shortest augmenting path from ``start`` (iterative)."""
        # Stack frames are (row, next neighbour index); ``chosen[k]``
        # is the column through which the search descended from frame
        # k to frame k + 1, i.e. the augmenting path so far.
        stack: list[tuple[int, int]] = [(start, 0)]
        chosen: list[int] = []
        while stack:
            row, next_idx = stack[-1]
            if next_idx < len(adjacency[row]):
                stack[-1] = (row, next_idx + 1)
                col = adjacency[row][next_idx]
                other = pair_col[col]
                if other == -1:
                    if dist[row] + 1 > dist_nil:
                        continue
                    # Augment: match the top frame through ``col`` and
                    # flip every edge along the descent path.
                    pair_row[row] = col
                    pair_col[col] = row
                    for k in range(len(stack) - 2, -1, -1):
                        above = stack[k][0]
                        edge_col = chosen[k]
                        pair_row[above] = edge_col
                        pair_col[edge_col] = above
                    return True
                if dist[other] == dist[row] + 1:
                    chosen.append(col)
                    stack.append((other, 0))
            else:
                stack.pop()
                while len(chosen) > len(stack) - 1 and chosen:
                    chosen.pop()
                dist[row] = math.inf  # dead end: prune for this phase
        return False

    matching = 0
    while bfs():
        for row in range(n):
            if pair_row[row] == -1 and dfs(row):
                matching += 1
    return matching == n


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
