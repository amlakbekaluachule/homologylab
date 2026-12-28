"""Scrutiny pass: edge cases, brute-force diagram distances, properties.

Findings pinned here (each was probed by hand first):

* NaN / infinite point coordinates used to flow into the distance
  matrix and silently produce meaningless pairs (e.g. two essential
  H0 classes for a 2-point cloud with a NaN).  Now a clean ValueError.
* A NaN filtration value silently produced a pair born at NaN.
  Now a clean ValueError from ``Filtration``.
* ``max_dim < 0`` and negative / NaN ``threshold`` were silently
  accepted and returned empty or vertex-only filtrations.  Now
  clean ValueErrors.
* Empty cloud, single point, duplicate points and collinear clouds
  were already correct; their behaviour is documented and pinned.
* Filtration tie-breaking (value, dimension, lexicographic) makes
  the reduction deterministic under input shuffling -- pinned.
* ``bottleneck`` / ``wasserstein1`` agree with brute-force matching
  enumeration on 200 seeded random small diagrams -- pinned.
* The Rips clique growth now computes diameters incrementally
  (old diameter vs. distances from the new vertex) instead of
  rescanning every pair of every new clique.  Measured on this
  machine (noisy_circle(40), construction only, median of 5):
  max_dim=1: 0.184s -> 0.054s; max_dim=2: 1.475s -> 0.775s,
  with identical simplex counts and identical pairs (the existing
  geometry tests pin the pairs).
"""

import itertools
import math
import random

import numpy as np
import pytest

from homologylab import Filtration, persistence_pairs, pointclouds
from homologylab.diagram import bottleneck, wasserstein1
from homologylab.filtration import PersistencePair, pairwise_distances, rips_filtration


# ---------------------------------------------------------------------------
# Edge cases: documented behaviour or clean documented errors
# ---------------------------------------------------------------------------

def test_empty_point_cloud_has_no_pairs():
    assert persistence_pairs(np.empty((0, 2))) == []
    assert len(rips_filtration(np.empty((0, 2)))) == 0


def test_single_point_is_one_essential_h0():
    pairs = persistence_pairs(np.array([[3.0, -1.0]]))
    assert len(pairs) == 1
    assert pairs[0].dim == 0 and pairs[0].is_essential
    assert pairs[0].creator == (0,)


def test_duplicate_points_zero_distance_pairs():
    # Two coincident points merge at 0: one zero-persistence H0 pair,
    # one finite pair at the distance to the third point, one essential.
    pts = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    pairs = persistence_pairs(pts, max_dim=1)
    h0 = sorted((p.birth, p.death) for p in pairs if p.dim == 0)
    assert h0 == [(0.0, 0.0), (0.0, 1.0), (0.0, math.inf)]


def test_collinear_points_have_no_persistent_h1():
    pts = np.array([[float(i), 0.0] for i in range(4)])
    pairs = persistence_pairs(pts, max_dim=1)
    assert all(p.persistence == 0 for p in pairs if p.dim == 1)
    assert sum(p.is_essential for p in pairs if p.dim == 0) == 1


def test_nonfinite_points_raise():
    with pytest.raises(ValueError):
        persistence_pairs(np.array([[0.0, 0.0], [np.nan, 0.0]]))
    with pytest.raises(ValueError):
        pairwise_distances(np.array([[0.0, 0.0], [np.inf, 0.0]]))


def test_negative_max_dim_raises():
    pts = np.array([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        rips_filtration(pts, max_dim=-1)
    with pytest.raises(ValueError):
        persistence_pairs(pts, max_dim=-2)


def test_bad_threshold_raises():
    pts = np.array([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        rips_filtration(pts, threshold=-1.0)
    with pytest.raises(ValueError):
        rips_filtration(pts, threshold=float("nan"))


def test_nonfinite_filtration_value_raises():
    with pytest.raises(ValueError):
        Filtration([((0,), float("nan"))])
    with pytest.raises(ValueError):
        Filtration([((0,), math.inf)])


def test_large_max_dim_on_small_cloud_is_harmless():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    pairs = persistence_pairs(pts, max_dim=5)
    assert sum(p.is_essential for p in pairs if p.dim == 0) == 1
    assert all(p.dim <= 2 for p in pairs)


def test_tie_breaking_is_deterministic_under_shuffling():
    # A square has many simplices at identical values (sides at 1,
    # diagonals and triangles at sqrt(2)); shuffling the supplied
    # entries must not change the entries order or the pairs.
    entries = [
        ((0,), 0.0), ((1,), 0.0), ((2,), 0.0), ((3,), 0.0),
        ((0, 1), 1.0), ((1, 2), 1.0), ((2, 3), 1.0), ((0, 3), 1.0),
        ((0, 2), math.sqrt(2)), ((1, 3), math.sqrt(2)),
        ((0, 1, 2), math.sqrt(2)), ((0, 2, 3), math.sqrt(2)),
    ]
    base = Filtration(entries)
    rng = random.Random(1234)
    for _ in range(10):
        shuffled = entries[:]
        rng.shuffle(shuffled)
        other = Filtration(shuffled)
        assert other.entries == base.entries
        assert other.persistence() == base.persistence()


# ---------------------------------------------------------------------------
# Brute-force verification of diagram distances
# ---------------------------------------------------------------------------

def _brute_distances(a_pts, b_pts):
    """(bottleneck, wasserstein1) by enumerating all perfect matchings
    of the diagonal-augmented bipartite graph."""
    from homologylab.diagram import _augmented_cost_matrix

    cost = _augmented_cost_matrix(a_pts, b_pts)
    n = len(cost)
    if n == 0:
        return 0.0, 0.0
    best_max, best_sum = math.inf, math.inf
    for perm in itertools.permutations(range(n)):
        vals = [cost[i][perm[i]] for i in range(n)]
        if any(math.isinf(v) for v in vals):
            continue
        best_max = min(best_max, max(vals))
        best_sum = min(best_sum, sum(vals))
    return best_max, best_sum


def _pairs(points):
    return [PersistencePair(0, b, d, (i,)) for i, (b, d) in enumerate(points)]


def test_diagram_distances_match_brute_force_on_random_diagrams():
    rng = random.Random(20261228)
    for _ in range(200):
        def mk():
            pts = []
            for _ in range(rng.randint(0, 3)):
                b = rng.choice([0.0, 0.5, 1.0, 2.0])
                d = b + rng.choice([0.0, 0.5, 1.0, 2.0, 3.0])
                pts.append((b, d))
            return pts

        a_pts, b_pts = mk(), mk()
        exp_bn, exp_w1 = _brute_distances(a_pts, b_pts)
        assert bottleneck(_pairs(a_pts), _pairs(b_pts), 0) == pytest.approx(exp_bn)
        assert wasserstein1(_pairs(a_pts), _pairs(b_pts), 0) == pytest.approx(exp_w1)


# ---------------------------------------------------------------------------
# Property: Betti numbers from the persistence pipeline vs brute-force
# rank computation on the subcomplex (SimplicialComplex.betti_numbers,
# which is boundary-matrix rank over GF(2) -- an independent path).
# ---------------------------------------------------------------------------

def test_betti_from_pairs_matches_brute_force_ranks_random_clouds():
    rng = np.random.default_rng(99)
    for trial in range(15):
        n = int(rng.integers(5, 10))
        pts = rng.normal(0, 1, (n, 2))
        if trial % 5 == 4:
            pts[1] = pts[0]  # duplicate point: zero distances included
        filtration = rips_filtration(pts, max_dim=2, threshold=1.5)
        pairs = filtration.persistence()
        for threshold in (0.2, 0.6, 1.0, 1.5):
            betti = filtration.complex_at(threshold).betti_numbers(2)
            alive = [
                sum(
                    1 for p in pairs
                    if p.dim == k and p.birth <= threshold < p.death
                )
                for k in range(3)
            ]
            assert betti == alive, f"trial {trial} threshold {threshold}"
