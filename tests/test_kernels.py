"""Diagram kernels: landscape L2 kernel and persistence-image
Gaussian kernel.  Both are positive-definite by construction
(inner product of landscapes; Gaussian kernel on PI vectors), and
the tests pin the consequences: symmetric PSD Gram matrices,
self-kernel identities, and Cauchy-Schwarz / unit-diagonal bounds.
"""

import numpy as np
import pytest

from homologylab import gram_matrix, persistence_pairs, pointclouds
from homologylab.statistics import (
    gram_matrix_from_points,
    landscape_kernel_from_points,
    landscape_norm_from_points,
    persistence_image_kernel_from_points,
)


def random_diagrams(count=6, seed=5):
    rng = np.random.default_rng(seed)
    diagrams = []
    for _ in range(count):
        pts = []
        for _ in range(rng.integers(1, 6)):
            b = float(rng.uniform(0, 2))
            pts.append((b, b + float(rng.uniform(0.05, 2))))
        diagrams.append(pts)
    return diagrams


def assert_psd(gram):
    assert np.allclose(gram, gram.T)
    eig = np.linalg.eigvalsh((gram + gram.T) / 2)
    assert eig.min() >= -1e-8


def test_landscape_gram_is_symmetric_psd():
    diagrams = random_diagrams()
    gram = gram_matrix_from_points(diagrams, kernel="landscape", resolution=201)
    assert_psd(gram)


def test_image_gram_is_symmetric_psd():
    diagrams = random_diagrams()
    gram = gram_matrix_from_points(
        diagrams, kernel="image", sigma=10.0, resolution=(10, 10))
    assert_psd(gram)
    # Gaussian kernel: unit diagonal is the maximum.
    assert np.allclose(np.diag(gram), 1.0)
    assert np.all(gram <= 1.0 + 1e-12)
    for i in range(len(diagrams)):
        for j in range(len(diagrams)):
            assert gram[i, i] >= gram[i, j]


def test_landscape_self_kernel_is_squared_landscape_norm():
    diagrams = random_diagrams(count=3)
    for pts in diagrams:
        k_self = landscape_kernel_from_points(pts, pts, resolution=401)
        norm = landscape_norm_from_points(pts, resolution=401)
        assert k_self == pytest.approx(norm ** 2, rel=1e-9)


def test_landscape_kernel_cauchy_schwarz():
    a, b = random_diagrams(count=2)
    kab = landscape_kernel_from_points(a, b, resolution=201)
    kaa = landscape_kernel_from_points(a, a, resolution=201)
    kbb = landscape_kernel_from_points(b, b, resolution=201)
    assert kab >= 0
    assert kab <= np.sqrt(kaa * kbb) + 1e-9


def test_image_kernel_self_is_one_and_positive():
    a, b = random_diagrams(count=2)
    assert persistence_image_kernel_from_points(a, a, sigma=10.0) == pytest.approx(1.0)
    kab = persistence_image_kernel_from_points(a, b, sigma=10.0)
    assert 0.0 < kab < 1.0


def test_gram_matrix_from_pairs_api():
    pairs_a = persistence_pairs(pointclouds.circle(12), max_dim=1, threshold=1.5)
    pairs_b = persistence_pairs(pointclouds.two_circles(10), max_dim=1, threshold=1.5)
    gram = gram_matrix([pairs_a, pairs_b, pairs_a], dim=1,
                       kernel="landscape", resolution=201)
    assert gram.shape == (3, 3)
    assert_psd(gram)
    assert gram[0, 2] == pytest.approx(gram[0, 0])  # identical diagrams


def test_unknown_kernel_raises():
    with pytest.raises(ValueError):
        gram_matrix_from_points(random_diagrams(count=2), kernel="nope")
    with pytest.raises(ValueError):
        persistence_image_kernel_from_points([(0.0, 1.0)], [(0.0, 1.0)], sigma=0.0)
