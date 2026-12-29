"""Sliced Wasserstein distance and kernel (Carriere-Cuturi-Oudot).

Pins three things: the exact agreement with the Hungarian
Wasserstein distance on simple 1-point diagrams (against the empty
diagram, where SW_2 has a closed form); the metric basics (zero
self-distance, symmetry); and positive-semidefiniteness of the
p = 1 kernel's Gram matrices on seeded random diagram sets --
plus the honest counterexample: the p = 2 Gaussian form is *not*
PSD in general, and the suite records that rather than hiding it.
"""

import math

import numpy as np
import pytest

from homologylab import gram_matrix, persistence_pairs, pointclouds, wasserstein1
from homologylab.filtration import PersistencePair
from homologylab.statistics import (
    gram_matrix_from_points,
    sliced_wasserstein,
    sliced_wasserstein_from_points,
    sliced_wasserstein_kernel_from_points,
)


def random_diagrams(count=8, seed=5, max_points=6):
    rng = np.random.default_rng(seed)
    diagrams = []
    for _ in range(count):
        pts = []
        for _ in range(rng.integers(1, max_points)):
            b = float(rng.uniform(0, 2))
            pts.append((b, b + float(rng.uniform(0.05, 2))))
        diagrams.append(pts)
    return diagrams


def assert_psd(gram):
    assert np.allclose(gram, gram.T)
    eig = np.linalg.eigvalsh((gram + gram.T) / 2)
    assert eig.min() >= -1e-8


# ---------------------------------------------------------------------------
# Agreement with the exact Wasserstein distance on 1-point diagrams
# ---------------------------------------------------------------------------

def test_sliced_agrees_with_exact_on_single_point_vs_empty():
    # A = {(0.3, 1.7)} against the empty diagram.  Exact W1 (and
    # bottleneck) charge the diagonal cost (1.7 - 0.3) / 2 = 0.7.
    # SW_2 has the same closed form: the squared projection of the
    # point-to-diagonal vector averages to ((d - b) / 2)^2 over a
    # half-turn, exactly, for any n_directions >= 3.
    pair = PersistencePair(0, 0.3, 1.7, (0,))
    exact = wasserstein1([pair], [], 0)
    assert exact == pytest.approx(0.7)
    for m in (3, 10, 50):
        sw = sliced_wasserstein_from_points(
            [(0.3, 1.7)], [], p=2, n_directions=m)
        assert sw == pytest.approx(exact, abs=1e-9)


def test_sliced_self_distance_and_symmetry():
    a = [(0.1, 0.9), (0.4, 2.0), (0.0, 0.3)]
    b = [(0.2, 1.1), (0.9, 1.4)]
    assert sliced_wasserstein_from_points(a, a) == pytest.approx(0.0)
    assert sliced_wasserstein_from_points([], []) == 0.0
    sab = sliced_wasserstein_from_points(a, b, p=2, n_directions=30)
    sba = sliced_wasserstein_from_points(b, a, p=2, n_directions=30)
    assert sab == pytest.approx(sba)
    assert sab > 0.0
    # p = 1 is a different average of the same projections: positive,
    # symmetric, zero on the diagonal.
    s1 = sliced_wasserstein_from_points(a, b, p=1, n_directions=30)
    assert s1 > 0.0
    assert sliced_wasserstein_from_points(a, a, p=1) == pytest.approx(0.0)


def test_sliced_pairs_api_and_validation():
    pairs_a = persistence_pairs(pointclouds.circle(12), max_dim=1,
                                threshold=1.5)
    pairs_b = persistence_pairs(pointclouds.two_circles(10), max_dim=1,
                                threshold=1.5)
    value = sliced_wasserstein(pairs_a, pairs_b, dim=1)
    assert value > 0.0
    assert sliced_wasserstein(pairs_a, pairs_a, dim=1) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        sliced_wasserstein_from_points([(0.0, 1.0)], [], p=0.5)
    with pytest.raises(ValueError):
        sliced_wasserstein_from_points([(0.0, 1.0)], [], n_directions=0)
    with pytest.raises(ValueError):
        sliced_wasserstein_from_points([(0.0, math.inf)], [])
    with pytest.raises(ValueError):
        sliced_wasserstein_kernel_from_points([(0.0, 1.0)], [], sigma=0.0)


# ---------------------------------------------------------------------------
# Kernel: PSD for p = 1 (the CCO kernel); honestly not for p = 2
# ---------------------------------------------------------------------------

def test_sliced_kernel_gram_is_psd_for_p1():
    for seed in (5, 11, 23):
        diagrams = random_diagrams(seed=seed)
        gram = gram_matrix_from_points(
            diagrams, kernel="sliced", sigma=1.0, p=1, n_directions=25)
        assert_psd(gram)
        assert np.allclose(np.diag(gram), 1.0)
        assert np.all(gram <= 1.0 + 1e-12)
        assert np.all(gram > 0.0)


def test_sliced_kernel_p2_gaussian_form_is_not_psd_in_general():
    # Documented behaviour, not a bug: exp(-SW_2^2 / 2 sigma^2) has
    # no positive-definiteness guarantee, and this seeded set is a
    # concrete counterexample (smallest eigenvalue about -0.013).
    # The p = 1 Laplace form is the PSD kernel; see the docstring of
    # sliced_wasserstein_kernel_from_points.
    diagrams = random_diagrams(seed=5)
    gram = gram_matrix_from_points(
        diagrams, kernel="sliced", sigma=1.0, p=2, n_directions=25)
    eig = np.linalg.eigvalsh((gram + gram.T) / 2)
    assert eig.min() < -1e-3
    # It remains a symmetric similarity with unit diagonal.
    assert np.allclose(np.diag(gram), 1.0)
    assert np.all(gram > 0.0) and np.all(gram <= 1.0 + 1e-12)


def test_sliced_kernel_self_is_one():
    a, b = random_diagrams(count=2)
    assert sliced_wasserstein_kernel_from_points(a, a) == pytest.approx(1.0)
    kab = sliced_wasserstein_kernel_from_points(a, b)
    assert 0.0 < kab < 1.0


def test_gram_matrix_pairs_api_sliced():
    pairs_a = persistence_pairs(pointclouds.circle(12), max_dim=1,
                                threshold=1.5)
    pairs_b = persistence_pairs(pointclouds.two_circles(10), max_dim=1,
                                threshold=1.5)
    gram = gram_matrix([pairs_a, pairs_b, pairs_a], dim=1,
                       kernel="sliced", sigma=1.0, p=1, n_directions=25)
    assert gram.shape == (3, 3)
    assert_psd(gram)
    assert gram[0, 2] == pytest.approx(1.0)  # identical diagrams
