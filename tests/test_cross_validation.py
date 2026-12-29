"""Cross-validation: independent implementations checked against each other.

Advanced scrutiny wave.  Each test here pins a relationship between two
*independent* routes to the same mathematical quantity, or a known
answer computed by hand, so a regression in either route is caught:

* alpha-complex H0 deaths are exactly half the Rips H0 deaths (the
  union of balls of radius r merges two components exactly when the
  Rips complex at scale 2r does), on seeded random clouds;
* the alpha diagram of the 3x3 unit grid is known by hand: eight H0
  deaths at 1/2 and four square loops born at 1/2, dying at sqrt(2)/2;
* the Rips diagram of a unit square has its one loop at (1, sqrt(2));
* persistence pairs of a Rips filtration reproduce the Betti numbers
  of ``complex_at`` at every probed scale, on clouds with heavy
  duplication and distance ties (integer lattice points);
* the general p-Wasserstein distance (statistics) agrees with
  brute-force enumeration of all matchings of the diagonal-augmented
  diagrams, for several (p, q) ground-metric combinations;
* the optimised matching internals of homologylab.diagram
  (Hopcroft-Karp bottleneck decisions, NumPy-vectorised Hungarian)
  agree with the plain textbook algorithms on medium diagrams;
* every witness-complex simplex value lies in the interleaving window
  [diam/2, diam] proved in the witness module docstring.
"""

from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from homologylab import persistence_pairs, pointclouds
from homologylab.alpha import alpha_persistence
from homologylab.filtration import PersistencePair, pairwise_distances, rips_filtration
from homologylab.statistics import wasserstein
from homologylab.witness import witness_filtration


# ---------------------------------------------------------------------------
# Alpha complex vs Rips, and hand-computed alpha answers
# ---------------------------------------------------------------------------

def test_alpha_h0_deaths_are_half_rips_h0_deaths():
    rng = np.random.default_rng(3)
    for _ in range(10):
        points = rng.random((12, 2)) * 3.0
        alpha_deaths = sorted(
            p.death for p in alpha_persistence(points, max_dim=0)
            if not p.is_essential
        )
        rips_deaths = sorted(
            p.death / 2.0 for p in persistence_pairs(points, max_dim=0)
            if not p.is_essential
        )
        assert alpha_deaths == pytest.approx(rips_deaths)


def test_alpha_grid_known_answer():
    # 3x3 unit grid: components merge at half the unit spacing; each of
    # the four unit squares is a loop born at 1/2 (its edges complete)
    # and dying at sqrt(2)/2 (the alpha value of its two right
    # triangles: half their longest edge, the diagonal).
    grid = np.array([[i, j] for i in range(3) for j in range(3)], float)
    pairs = alpha_persistence(grid, max_dim=1)
    h0_deaths = sorted(
        p.death for p in pairs if p.dim == 0 and not p.is_essential)
    assert h0_deaths == pytest.approx([0.5] * 8)
    loops = sorted(
        (p.birth, p.death) for p in pairs
        if p.dim == 1 and p.persistence > 1e-9
    )
    assert [b for b, _ in loops] == pytest.approx([0.5] * 4)
    assert [d for _, d in loops] == pytest.approx([math.sqrt(2) / 2.0] * 4)


def test_rips_unit_square_known_answer():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    pairs = persistence_pairs(square, max_dim=1)
    loops = [
        (p.birth, p.death) for p in pairs
        if p.dim == 1 and p.persistence > 1e-9
    ]
    assert len(loops) == 1
    assert loops[0][0] == pytest.approx(1.0)
    assert loops[0][1] == pytest.approx(math.sqrt(2))


# ---------------------------------------------------------------------------
# Persistence pairs vs Betti numbers of the threshold complex
# ---------------------------------------------------------------------------

def test_pairs_reproduce_betti_numbers_under_ties_and_duplicates():
    # Integer lattice points: many duplicate points and exactly equal
    # distances, the regime where tie-breaking in the filtration order
    # decides the pairing.  Whatever the pairing, the pairs alive at a
    # scale must count the Betti numbers of the complex at that scale.
    rng = np.random.default_rng(21)
    for _ in range(8):
        points = rng.integers(0, 3, size=(9, 2)).astype(float)
        filtration = rips_filtration(points, max_dim=2, threshold=3.0)
        pairs = filtration.persistence()
        for threshold in (0.0, 0.5, 1.0, math.sqrt(2), 1.5, 2.0, 2.5, 3.0):
            betti = filtration.complex_at(threshold).betti_numbers(2)
            alive = [0, 0, 0]
            for pair in pairs:
                if pair.dim <= 2 and pair.birth <= threshold and (
                    pair.is_essential or pair.death > threshold
                ):
                    alive[pair.dim] += 1
            assert alive == betti


# ---------------------------------------------------------------------------
# General Wasserstein vs brute-force matching enumeration
# ---------------------------------------------------------------------------

def _brute_wasserstein(a_points, b_points, p, q):
    """W_p by enumerating every perfect matching of the augmented cost
    matrix (feasible only for the tiny diagrams used here)."""
    def diagonal_cost(point):
        persistence = point[1] - point[0]
        if math.isinf(q):
            return persistence / 2.0
        return persistence * 2.0 ** (1.0 / q - 1.0)

    def ground_cost(x, y):
        db, dd = abs(x[0] - y[0]), abs(x[1] - y[1])
        if math.isinf(q):
            return max(db, dd)
        return (db ** q + dd ** q) ** (1.0 / q)

    n, m = len(a_points), len(b_points)
    size = n + m

    def cost(row, col):
        if row < n and col < m:
            return ground_cost(a_points[row], b_points[col])
        if row < n and col >= m:  # a-point to its own diagonal slot
            return diagonal_cost(a_points[row]) if col - m == row else math.inf
        if row >= n and col < m:  # b-point from its own diagonal slot
            return diagonal_cost(b_points[col]) if row - n == col else math.inf
        return 0.0  # diagonal to diagonal

    best = math.inf
    for perm in itertools.permutations(range(size)):
        total = 0.0
        for row, col in enumerate(perm):
            c = cost(row, col)
            if math.isinf(c):
                break
            total += c ** p
        else:
            best = min(best, total)
    return best ** (1.0 / p)


def _pairs_from_points(points, dim=0):
    return [
        PersistencePair(dim, birth, death, (0,), (1,))
        for birth, death in points
    ]


def test_wasserstein_matches_brute_force_enumeration():
    rng = random.Random(42)
    for _ in range(60):
        a_points = [
            (b, b + rng.random() * 2.0)
            for b in (rng.random() * 2.0 for _ in range(rng.randint(0, 3)))
        ]
        b_points = [
            (b, b + rng.random() * 2.0)
            for b in (rng.random() * 2.0 for _ in range(rng.randint(0, 3)))
        ]
        for p, q in [(2, 2), (1, math.inf), (2, math.inf), (3, 1)]:
            got = wasserstein(
                _pairs_from_points(a_points), _pairs_from_points(b_points),
                0, p=p, q=q,
            )
            expected = _brute_wasserstein(a_points, b_points, p, q)
            assert got == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# Optimised matching internals vs straightforward reference versions
# ---------------------------------------------------------------------------
# bottleneck / wasserstein1 use a Hopcroft-Karp decision problem and a
# NumPy-vectorised Hungarian scan once the augmented matrix reaches
# order 32 (see homologylab.diagram).  The diagrams below are large
# enough to engage both optimised paths, and the results are compared
# against the straightforward textbook algorithms written out here.

def _reference_bottleneck(a_points, b_points):
    """Bottleneck distance via binary search + plain Kuhn matching."""
    n, m = len(a_points), len(b_points)
    size = n + m

    def cost(row, col):
        if row < n and col < m:
            return max(abs(a_points[row][0] - b_points[col][0]),
                       abs(a_points[row][1] - b_points[col][1]))
        if row < n and col >= m:
            return (a_points[row][1] - a_points[row][0]) / 2.0 \
                if col - m == row else math.inf
        if row >= n and col < m:
            return (b_points[col][1] - b_points[col][0]) / 2.0 \
                if row - n == col else math.inf
        return 0.0

    matrix = [[cost(r, c) for c in range(size)] for r in range(size)]

    def has_matching(limit):
        match_to_row = [-1] * size

        def augment(row, seen):
            for col in range(size):
                if seen[col] or matrix[row][col] > limit:
                    continue
                seen[col] = True
                if match_to_row[col] == -1 or augment(match_to_row[col], seen):
                    match_to_row[col] = row
                    return True
            return False

        return all(augment(r, [False] * size) for r in range(size))

    candidates = sorted(
        {c for row in matrix for c in row if math.isfinite(c)})
    lo, hi = 0, len(candidates) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if has_matching(candidates[mid]):
            hi = mid
        else:
            lo = mid + 1
    return candidates[lo]


def _reference_hungarian_total(cost):
    """Minimum assignment total by the plain potentials algorithm."""
    n = len(cost)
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
    return sum(cost[p[j] - 1][j - 1] for j in range(1, n + 1) if p[j])


def test_optimised_matching_matches_reference_on_medium_diagrams():
    from homologylab.diagram import (
        _augmented_cost_matrix,
        _hungarian,
        bottleneck,
        wasserstein1,
    )

    rng = random.Random(1234)
    for _ in range(8):
        a_points = [
            (b, b + rng.random() * 2.0)
            for b in (rng.random() * 2.0 for _ in range(rng.randint(17, 20)))
        ]
        b_points = [
            (b, b + rng.random() * 2.0)
            for b in (rng.random() * 2.0 for _ in range(rng.randint(17, 20)))
        ]
        pairs_a = _pairs_from_points(a_points)
        pairs_b = _pairs_from_points(b_points)
        # Augmented order is 34..40, always >= 32: both the
        # Hopcroft-Karp and vectorised-Hungarian paths are exercised.
        # (The reference Kuhn search is kept on small diagrams
        # deliberately: its dense-graph worst case is exactly the
        # performance trap the library implementations fix.)
        assert bottleneck(pairs_a, pairs_b, 0) == pytest.approx(
            _reference_bottleneck(a_points, b_points), abs=1e-12)
        reference_total = _reference_hungarian_total(
            _augmented_cost_matrix(a_points, b_points))
        assert wasserstein1(pairs_a, pairs_b, 0) == pytest.approx(
            reference_total, rel=1e-9)
        assert _hungarian(_augmented_cost_matrix(a_points, b_points)) == \
            pytest.approx(reference_total, rel=1e-9)


# ---------------------------------------------------------------------------
# Witness interleaving window
# ---------------------------------------------------------------------------

def test_witness_values_within_interleaving_window():
    # Proved in homologylab.witness: with every landmark a witness,
    # diam(sigma)/2 <= value(sigma) <= diam(sigma) for every simplex.
    points = pointclouds.circle(14)
    distances = pairwise_distances(points)
    filtration = witness_filtration(points, list(range(14)), max_dim=2)
    assert len(filtration) > 14  # the check below is not vacuous
    for simplex, value in filtration.entries:
        if len(simplex) < 2:
            assert value == 0.0
            continue
        diameter = max(
            distances[i, j] for i, j in itertools.combinations(simplex, 2)
        )
        assert diameter / 2.0 - 1e-12 <= value <= diameter + 1e-12
