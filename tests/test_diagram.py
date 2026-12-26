import math

import pytest

from homologylab import (
    PersistencePair,
    bottleneck,
    persistence_entropy,
    persistence_pairs,
    pointclouds,
    total_persistence,
    wasserstein1,
)


def pair(dim, birth, death):
    return PersistencePair(dim=dim, birth=birth, death=death, creator=(0,))


def test_statistics():
    pairs = [pair(1, 0.0, 1.0), pair(1, 0.0, 3.0), pair(0, 0.0, math.inf)]
    assert total_persistence(pairs) == 4.0
    assert total_persistence(pairs, dim=1) == 4.0
    assert total_persistence(pairs, dim=0) == 0.0
    # Lifetimes 1 and 3: entropy of (1/4, 3/4).
    expected = -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))
    assert persistence_entropy(pairs, dim=1) == pytest.approx(expected)
    assert persistence_entropy([pair(1, 0.0, 1.0)]) == 0.0


def test_distances_to_self_are_zero():
    pairs = persistence_pairs(pointclouds.circle(16), max_dim=1)
    assert bottleneck(pairs, pairs, dim=1) == 0.0
    assert wasserstein1(pairs, pairs, dim=1) == pytest.approx(0.0)


def test_bottleneck_hand_computed():
    a = [pair(1, 0.0, 2.0)]
    b = [pair(1, 0.0, 3.0)]
    # Match points: move death by 1 (L-inf).  Diagonal matching costs
    # max(1.0, 1.5) = 1.5, so bottleneck = 1.
    assert bottleneck(a, b, dim=1) == pytest.approx(1.0)
    assert wasserstein1(a, b, dim=1) == pytest.approx(1.0)


def test_wasserstein_diagonal_matching():
    a = [pair(1, 0.0, 2.0), pair(1, 0.0, 0.4)]
    b = [pair(1, 0.0, 2.0)]
    # Extra short bar matches to the diagonal at cost 0.2.
    assert wasserstein1(a, b, dim=1) == pytest.approx(0.2)
    assert bottleneck(a, b, dim=1) == pytest.approx(0.2)


def test_essential_count_mismatch_is_infinite():
    a = [pair(0, 0.0, math.inf)]
    b = [pair(0, 0.0, math.inf), pair(0, 0.0, math.inf)]
    assert bottleneck(a, b, dim=0) == math.inf
    assert wasserstein1(a, b, dim=0) == math.inf


def test_stability_under_noise():
    """Small noise moves the H1 diagram only a little (stability theorem)."""
    import numpy as np

    points = pointclouds.circle(30)
    rng = np.random.default_rng(2)
    perturbed = points + rng.normal(0, 0.03, points.shape)
    clean = persistence_pairs(points, max_dim=1)
    noisy = persistence_pairs(perturbed, max_dim=1, threshold=2.0)
    # Observed bottleneck distance is ~0.097 for this seed.
    assert bottleneck(clean, noisy, dim=1) < 0.15
    assert wasserstein1(clean, noisy, dim=1) < 0.15


def test_circle_vs_clusters_diagrams_differ():
    circle = persistence_pairs(pointclouds.circle(20), max_dim=1)
    clusters = persistence_pairs(pointclouds.two_clusters(), max_dim=1)
    # The circle's long loop has no counterpart in the clusters.
    assert bottleneck(circle, clusters, dim=1) > 0.5
