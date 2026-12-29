"""Witness complex: maxmin landmarks and the witness filtration.

The correctness bridge is empirical and stated as such: on the
seeded configurations below, the witness diagram is compared with
the full Rips diagram of the whole cloud via the exact bottleneck
distance, and the asserted tolerances are the ones those
configurations actually meet (with headroom).  The witness H1 death
is systematically early -- the loop fills once a witness inside it
sees the surrounding landmarks -- so the H1 tolerance is looser
than the H0 one; this is a property of the construction, not a bug.
"""

import math

import numpy as np
import pytest

from homologylab import (
    bottleneck,
    longest_lived,
    persistence_pairs,
    pointclouds,
)
from homologylab.witness import (
    maxmin_landmarks,
    witness_filtration,
    witness_persistence,
)


# ---------------------------------------------------------------------------
# Maxmin landmark selection
# ---------------------------------------------------------------------------

def test_maxmin_is_deterministic_and_spread():
    points = pointclouds.noisy_circle(40, seed=7)
    a = maxmin_landmarks(points, 10, seed=3)
    b = maxmin_landmarks(points, 10, seed=3)
    assert a == b
    assert len(set(a)) == 10
    assert all(0 <= i < 40 for i in a)
    # Covering: every point is within 0.75 of some landmark (the
    # maxmin covering radius shrinks as landmarks are added; 10
    # landmarks on a noisy unit circle achieve well under this).
    from homologylab import pairwise_distances
    d = pairwise_distances(points)
    covering = d[:, a].min(axis=1).max()
    assert covering < 0.75
    more = maxmin_landmarks(points, 20, seed=3)
    assert d[:, more].min(axis=1).max() <= covering + 1e-12


def test_maxmin_full_set_and_validation():
    points = pointclouds.circle(8)
    assert sorted(maxmin_landmarks(points, 8, seed=1)) == list(range(8))
    assert len(maxmin_landmarks(points, 1)) == 1
    with pytest.raises(ValueError):
        maxmin_landmarks(points, 0)
    with pytest.raises(ValueError):
        maxmin_landmarks(points, 9)
    with pytest.raises(ValueError):
        maxmin_landmarks(points, 2.5)


def test_maxmin_first_landmark_seeded():
    points = pointclouds.circle(10)
    starts = {maxmin_landmarks(points, 3, seed=s)[0] for s in range(6)}
    assert len(starts) > 1  # the seed actually moves the start


# ---------------------------------------------------------------------------
# Filtration values: the interleaving bounds, checked directly
# ---------------------------------------------------------------------------

def test_simplex_values_within_interleaving_bounds():
    points = pointclouds.circle(12)
    filtration = witness_filtration(points, list(range(12)), max_dim=1)
    from homologylab import pairwise_distances
    d = pairwise_distances(points)
    for simplex, value in filtration.entries:
        if len(simplex) < 2:
            assert value == 0.0
            continue
        diameter = max(d[i, j] for i in simplex for j in simplex)
        assert diameter / 2 - 1e-12 <= value <= diameter + 1e-12


def test_witness_filtration_validation():
    points = pointclouds.circle(6)
    with pytest.raises(ValueError):
        witness_filtration(points, [0, 0, 1])
    with pytest.raises(ValueError):
        witness_filtration(points, [0, 7])
    with pytest.raises(ValueError):
        witness_filtration(points, [])
    with pytest.raises(ValueError):
        witness_filtration(points, [0, 1], max_dim=-1)
    with pytest.raises(ValueError):
        witness_filtration(points, [0, 1], threshold=math.nan)
    with pytest.raises(ValueError):
        witness_persistence(points)  # neither landmarks nor n_landmarks
    with pytest.raises(ValueError):
        witness_persistence(points, landmarks=[0, 1], n_landmarks=2)


def test_witness_single_landmark():
    points = pointclouds.circle(6)
    pairs = witness_persistence(points, landmarks=[3], max_dim=1)
    assert len(pairs) == 1
    assert pairs[0].dim == 0 and pairs[0].is_essential


# ---------------------------------------------------------------------------
# Correctness bridge: witness diagram vs full Rips diagram
# ---------------------------------------------------------------------------

def test_bridge_circle_all_landmarks():
    # Landmarks = the whole cloud: the strongest form of the bridge.
    # H0 agrees with Rips exactly on these configurations; H1 agrees
    # to the stated tolerance (the witness loop dies early, at
    # sqrt(2) instead of the Rips death, on a unit circle).
    for n, h1_tol in ((12, 0.35), (20, 0.45)):
        points = pointclouds.circle(n)
        rips = persistence_pairs(points, max_dim=1)
        witness = witness_persistence(points, landmarks=list(range(n)),
                                      max_dim=1)
        assert bottleneck(rips, witness, 0) == pytest.approx(0.0)
        assert bottleneck(rips, witness, 1) <= h1_tol
        # The loop itself is recovered with the exact Rips birth and
        # a substantial lifetime: its death is systematically early
        # (sqrt(2) instead of the Rips death on a unit circle), so it
        # keeps >= 70% of the Rips persistence on these configurations
        # (measured: 0.74x and 0.75x for n = 12 and n = 20).
        loop = longest_lived(witness, dim=1)[0]
        rips_loop = longest_lived(rips, dim=1)[0]
        assert loop.birth == pytest.approx(rips_loop.birth)
        assert loop.persistence >= 0.70 * rips_loop.persistence


def test_bridge_two_circles_all_landmarks():
    points = pointclouds.two_circles(10)
    rips = persistence_pairs(points, max_dim=1, threshold=2.0)
    witness = witness_persistence(points, landmarks=list(range(20)),
                                  max_dim=1, threshold=2.0)
    assert bottleneck(rips, witness, 0) == pytest.approx(0.0)
    assert bottleneck(rips, witness, 1) <= 0.35
    loops = [p for p in witness if p.dim == 1 and p.persistence > 0.5]
    assert len(loops) == 2  # both loops recovered


def test_bridge_noisy_circle_landmark_subsample():
    # The actual use case: 14 maxmin landmarks summarise 40 points.
    # Stated tolerance: bottleneck <= 0.35 in dimensions 0 and 1.
    points = pointclouds.noisy_circle(40, seed=7)
    landmarks = maxmin_landmarks(points, 14, seed=3)
    rips = persistence_pairs(points, max_dim=1, threshold=2.5)
    witness = witness_persistence(points, landmarks=landmarks,
                                  max_dim=1, threshold=2.5)
    assert bottleneck(rips, witness, 0) <= 0.35
    assert bottleneck(rips, witness, 1) <= 0.35
    # One long H1 bar is recovered (the circle's loop).
    loop = longest_lived(witness, dim=1)[0]
    assert loop.persistence >= 0.5


def test_witness_persistence_n_landmarks_path():
    points = pointclouds.noisy_circle(30, seed=7)
    pairs = witness_persistence(points, n_landmarks=10, max_dim=1,
                                threshold=2.0, seed=2)
    assert any(p.dim == 0 and p.is_essential for p in pairs)
    loop = longest_lived(pairs, dim=1)[0]
    assert loop.persistence >= 0.4
