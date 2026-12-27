"""Tests for homologylab.statistics.

Expected values are hand-computed from the definitions: tent functions
are triangles, landscapes are their pointwise order statistics, the
silhouette is a persistence-weighted average of tents, persistence
images are Gaussian kernel densities in birth-persistence coordinates,
and the general Wasserstein distance is checked against explicit
matchings on tiny diagrams.
"""

import math

import numpy as np
import pytest

from homologylab import PersistencePair
from homologylab.diagram import bottleneck, wasserstein1
from homologylab.statistics import (
    betti_curve,
    evaluate_landscapes,
    evaluate_silhouette,
    landscape,
    landscape_distance,
    landscape_from_points,
    landscape_norm,
    landscape_norm_from_points,
    persistence_image,
    persistence_image_from_points,
    pixel_centers,
    silhouette,
    silhouette_from_points,
    tent_value,
    tent_values,
    wasserstein,
    weight_arctan,
    weight_constant,
    weight_linear,
)


def pair(dim, birth, death):
    return PersistencePair(dim=dim, birth=birth, death=death, creator=(0,))


def pairs_from_points(points, dim=1):
    return [pair(dim, b, d) for b, d in points]


# ---------------------------------------------------------------------------
# Tent functions
# ---------------------------------------------------------------------------

def test_tent_single_interval_hand_values():
    # Interval (0, 2): tent rises 0 -> 1 on [0, 1], falls 1 -> 0 on
    # [1, 2], peak (2 - 0) / 2 = 1 at the midpoint t = 1.
    assert tent_value((0.0, 2.0), 0.0) == pytest.approx(0.0)
    assert tent_value((0.0, 2.0), 0.5) == pytest.approx(0.5)
    assert tent_value((0.0, 2.0), 1.0) == pytest.approx(1.0)
    assert tent_value((0.0, 2.0), 1.5) == pytest.approx(0.5)
    assert tent_value((0.0, 2.0), 2.0) == pytest.approx(0.0)
    assert tent_value((0.0, 2.0), 3.0) == pytest.approx(0.0)
    assert tent_value((0.0, 2.0), -1.0) == pytest.approx(0.0)


def test_tent_values_matrix_shape_and_rows():
    points = [(0.0, 2.0), (1.0, 5.0)]
    ts = np.array([0.0, 1.0, 2.0, 3.0, 5.0])
    values = tent_values(points, ts)
    assert values.shape == (2, 5)
    # (0, 2): 0, 1, 0, 0, 0.  (1, 5): peak 2 at t = 3.
    np.testing.assert_allclose(values[0], [0.0, 1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(values[1], [0.0, 0.0, 1.0, 2.0, 0.0])


def test_tent_rejects_invalid_points():
    with pytest.raises(ValueError):
        tent_value((2.0, 1.0), 0.0)  # death before birth
    with pytest.raises(ValueError):
        tent_value((0.0, math.inf), 0.0)  # essential: no finite tent


# ---------------------------------------------------------------------------
# Landscapes: exact evaluation
# ---------------------------------------------------------------------------

def test_landscape_single_interval_exact():
    # Single interval (0, 2): lambda_1 is its tent, lambda_2 == 0.
    ts = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5])
    values = evaluate_landscapes([(0.0, 2.0)], ts, k_max=2)
    assert values.shape == (2, len(ts))
    np.testing.assert_allclose(values[0],
                               [0.0, 0.25, 0.5, 1.0, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(values[1], np.zeros(len(ts)))


def test_landscape_two_intervals_hand_values():
    # Intervals (0, 2) and (0, 4).  Tent values by hand:
    #   t = 1: tents are 1 and 1        -> lambda = (1, 1)
    #   t = 2: tents are 0 and 2        -> lambda = (2, 0)
    #   t = 3: tents are 0 and 1        -> lambda = (1, 0)
    #   t = 0.5: tents are 0.5 and 0.5  -> lambda = (0.5, 0.5)
    points = [(0.0, 2.0), (0.0, 4.0)]
    ts = np.array([0.5, 1.0, 2.0, 3.0])
    values = evaluate_landscapes(points, ts, k_max=2)
    np.testing.assert_allclose(values[0], [0.5, 1.0, 2.0, 1.0])
    np.testing.assert_allclose(values[1], [0.5, 1.0, 0.0, 0.0])


def test_landscape_empty_diagram_is_zero():
    ts = np.linspace(0.0, 1.0, 5)
    values = evaluate_landscapes([], ts, k_max=3)
    assert values.shape == (3, 5)
    np.testing.assert_allclose(values, 0.0)
    xs, grid_values = landscape_from_points([], k_max=2, resolution=7)
    assert len(xs) == 7
    np.testing.assert_allclose(grid_values, 0.0)
    xs, pair_values = landscape([], dim=1, k_max=2, resolution=7)
    np.testing.assert_allclose(pair_values, 0.0)


def test_landscape_grid_matches_exact_evaluation():
    points = [(0.0, 2.0), (0.0, 4.0), (1.0, 3.0)]
    xs, values = landscape_from_points(points, k_max=3, resolution=41,
                                       x_range=(0.0, 4.0))
    assert values.shape == (3, 41)
    exact = evaluate_landscapes(points, xs, k_max=3)
    np.testing.assert_allclose(values, exact)


def test_landscape_default_range_and_pairs_api():
    pairs = pairs_from_points([(1.0, 3.0), (2.0, 6.0)])
    xs, values = landscape(pairs, dim=1, k_max=2, resolution=11)
    # Default range is (min birth, max death) = (1, 6).
    assert xs[0] == pytest.approx(1.0)
    assert xs[-1] == pytest.approx(6.0)
    assert values.shape == (2, 11)
    # Other dimensions contribute nothing.
    _, other = landscape(pairs, dim=0, k_max=2, resolution=11)
    np.testing.assert_allclose(other, 0.0)


def test_landscape_excludes_essential_classes():
    pairs = pairs_from_points([(0.0, 2.0)]) + [pair(1, 0.0, math.inf)]
    xs, values = landscape(pairs, dim=1, k_max=1, resolution=5,
                           x_range=(0.0, 2.0))
    np.testing.assert_allclose(values[0], [0.0, 0.5, 1.0, 0.5, 0.0])


def test_landscape_validation():
    with pytest.raises(ValueError):
        landscape_from_points([(0.0, 1.0)], resolution=1)
    with pytest.raises(ValueError):
        landscape_from_points([(0.0, 1.0)], k_max=0)
    with pytest.raises(ValueError):
        landscape_from_points([(0.0, 1.0)], x_range=(2.0, 1.0))
    with pytest.raises(ValueError):
        evaluate_landscapes([(0.0, math.inf)], [0.0])


# ---------------------------------------------------------------------------
# Landscape norms and distances
# ---------------------------------------------------------------------------

def test_landscape_norm_single_interval():
    # Tent of (0, 2): integral of tent^2 = 2 * int_0^1 t^2 dt = 2/3,
    # so the L2 norm is sqrt(2/3).  Trapezoid on a fine grid.
    value = landscape_norm_from_points([(0.0, 2.0)], k_max=1,
                                       resolution=2001,
                                       x_range=(0.0, 2.0))
    assert value == pytest.approx(math.sqrt(2.0 / 3.0), abs=1e-4)
    pairs = pairs_from_points([(0.0, 2.0)])
    assert landscape_norm(pairs, dim=1, k_max=1, resolution=2001,
                          x_range=(0.0, 2.0)) == pytest.approx(value)


def test_landscape_norm_empty_is_zero():
    assert landscape_norm_from_points([], k_max=3) == 0.0


def test_landscape_distance_identical_is_zero():
    pairs = pairs_from_points([(0.0, 2.0), (1.0, 4.0), (0.5, 1.5)])
    assert landscape_distance(pairs, pairs, dim=1) == pytest.approx(0.0)


def test_landscape_distance_positive_for_different_diagrams():
    a = pairs_from_points([(0.0, 2.0)])
    b = pairs_from_points([(0.0, 4.0)])
    assert landscape_distance(a, b, dim=1) > 0.5


def test_landscape_distance_small_under_small_perturbation():
    # Moving one death from 2.0 to 2.1 changes only lambda_1, and only
    # slightly: the computed distance is ~0.10, certainly in (0, 0.2).
    a = pairs_from_points([(0.0, 2.0)])
    b = pairs_from_points([(0.0, 2.1)])
    distance = landscape_distance(a, b, dim=1, k_max=1)
    assert 0.0 < distance < 0.2
    assert distance == pytest.approx(0.1, abs=0.02)


def test_landscape_distance_symmetric():
    a = pairs_from_points([(0.0, 2.0), (0.0, 3.0)])
    b = pairs_from_points([(0.5, 2.5)])
    assert landscape_distance(a, b, dim=1) == pytest.approx(
        landscape_distance(b, a, dim=1))


# ---------------------------------------------------------------------------
# Silhouette
# ---------------------------------------------------------------------------

def test_silhouette_single_interval_equals_tent():
    points = [(0.0, 2.0)]
    ts = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(evaluate_silhouette(points, ts),
                               [0.0, 0.5, 1.0, 0.5, 0.0])
    xs, values = silhouette_from_points(points, resolution=5,
                                        x_range=(0.0, 2.0))
    np.testing.assert_allclose(values, [0.0, 0.5, 1.0, 0.5, 0.0])


def test_silhouette_empty_is_zero():
    xs, values = silhouette([], dim=1, resolution=9)
    assert len(xs) == 9
    np.testing.assert_allclose(values, 0.0)


def test_silhouette_concentrates_near_long_interval():
    # Intervals (0, 2) with weight 2 and (0, 20) with weight 20 at
    # power = 1.  At t = 10 the tents are 0 and 10, so the silhouette
    # is (2 * 0 + 20 * 10) / 22 = 200 / 22 ~ 9.09: almost entirely the
    # long interval's tent, not the plain average (which would be 5).
    points = [(0.0, 2.0), (0.0, 20.0)]
    value = evaluate_silhouette(points, [10.0], power=1.0)[0]
    assert value == pytest.approx(200.0 / 22.0)
    assert value > 9.0


def test_silhouette_power_zero_is_plain_average():
    # power = 0: weights are all 1.  At t = 2 the tents of (0, 2) and
    # (0, 4) are 0 and 2, so the average is exactly 1.
    points = [(0.0, 2.0), (0.0, 4.0)]
    value = evaluate_silhouette(points, [2.0], power=0.0)[0]
    assert value == pytest.approx(1.0)
    # At t = 1 both tents are 1, average 1 as well.
    assert evaluate_silhouette(points, [1.0], power=0.0)[0] == \
        pytest.approx(1.0)


def test_silhouette_pairs_api_and_validation():
    pairs = pairs_from_points([(0.0, 2.0)])
    xs, values = silhouette(pairs, dim=1, resolution=5, x_range=(0.0, 2.0))
    np.testing.assert_allclose(values, [0.0, 0.5, 1.0, 0.5, 0.0])
    with pytest.raises(ValueError):
        silhouette_from_points([(0.0, 1.0)], power=-1.0)
    with pytest.raises(ValueError):
        silhouette_from_points([(0.0, 1.0)], resolution=0)


# ---------------------------------------------------------------------------
# Persistence image weights
# ---------------------------------------------------------------------------

def test_weight_functions_exact_values():
    # arctan: arctan(0) = 0, arctan(1) = pi/4.
    assert weight_arctan(0.0) == pytest.approx(0.0)
    assert weight_arctan(1.0) == pytest.approx(math.pi / 4.0)
    # linear: p / max_p, or the raw p without a maximum.
    assert weight_linear(2.0, max_persistence=4.0) == pytest.approx(0.5)
    assert weight_linear(3.0) == pytest.approx(3.0)
    # constant: always 1.
    assert weight_constant(0.0) == pytest.approx(1.0)
    assert weight_constant(7.5) == pytest.approx(1.0)
    np.testing.assert_allclose(weight_arctan(np.array([0.0, 1.0])),
                               [0.0, math.pi / 4.0])


# ---------------------------------------------------------------------------
# Persistence images
# ---------------------------------------------------------------------------

_IMAGE_KWARGS = dict(resolution=(81, 81), spread=0.3, weight="constant",
                     x_range=(-2.0, 2.0), y_range=(0.0, 4.0))


def _image_mass(image, x_range, y_range, resolution):
    nx, ny = resolution
    dx = (x_range[1] - x_range[0]) / nx
    dy = (y_range[1] - y_range[0]) / ny
    return float(image.sum() * dx * dy)


def test_persistence_image_empty_is_zero():
    image = persistence_image_from_points([], resolution=(10, 12))
    assert image.shape == (12, 10)
    np.testing.assert_allclose(image, 0.0)
    image = persistence_image([], dim=1, resolution=(10, 12))
    np.testing.assert_allclose(image, 0.0)


def test_persistence_image_single_point_mass_and_peak():
    # Point (0, 2) -> birth-persistence (0, 2), weight 1 (constant).
    # On a fine grid spanning several spreads around the point, the
    # pixel-centre mass sum * dx * dy approximates the weight 1.
    image = persistence_image_from_points([(0.0, 2.0)], **_IMAGE_KWARGS)
    assert image.shape == (81, 81)
    assert np.all(image >= 0.0)
    mass = _image_mass(image, (-2.0, 2.0), (0.0, 4.0), (81, 81))
    assert mass == pytest.approx(1.0, abs=0.02)
    # The maximum sits at the pixel nearest (birth, persistence)
    # = (0, 2): the central pixel of both ranges.
    row, col = np.unravel_index(np.argmax(image), image.shape)
    xs = pixel_centers((-2.0, 2.0), 81)
    ys = pixel_centers((0.0, 4.0), 81)
    assert xs[col] == pytest.approx(0.0, abs=0.05)
    assert ys[row] == pytest.approx(2.0, abs=0.05)


def test_persistence_image_total_mass_sums_weights():
    # Two points with constant weights: total mass ~ 2.
    points = [(-0.5, 1.5), (0.5, 2.5)]  # -> (b, p) = (-0.5, 2), (0.5, 2)
    image = persistence_image_from_points(points, **_IMAGE_KWARGS)
    mass = _image_mass(image, (-2.0, 2.0), (0.0, 4.0), (81, 81))
    assert mass == pytest.approx(2.0, abs=0.05)


def test_persistence_image_birth_shift_moves_mass():
    kwargs = dict(resolution=(101, 41), spread=0.25, weight="constant",
                  x_range=(-2.0, 3.0), y_range=(0.0, 4.0))
    first = persistence_image_from_points([(0.0, 2.0)], **kwargs)
    second = persistence_image_from_points([(1.0, 3.0)], **kwargs)
    # Both points have persistence 2; births are 0 and 1.
    _, col_first = np.unravel_index(np.argmax(first), first.shape)
    _, col_second = np.unravel_index(np.argmax(second), second.shape)
    xs = pixel_centers((-2.0, 3.0), 101)
    assert col_second > col_first
    assert xs[col_second] - xs[col_first] == pytest.approx(1.0, abs=0.06)


def test_persistence_image_pairs_api_and_validation():
    pairs = pairs_from_points([(0.0, 2.0)])
    image = persistence_image(pairs, dim=1, resolution=(20, 20))
    assert image.shape == (20, 20)
    assert np.all(image >= 0.0)
    assert image.sum() > 0.0
    with pytest.raises(ValueError):
        persistence_image_from_points([(0.0, 1.0)], weight="bogus")
    with pytest.raises(ValueError):
        persistence_image_from_points([(0.0, 1.0)], spread=0.0)
    with pytest.raises(ValueError):
        persistence_image_from_points([(0.0, 1.0)], resolution=(1, 5))


# ---------------------------------------------------------------------------
# Betti curve
# ---------------------------------------------------------------------------

def test_betti_curve_hand_example_with_essential():
    # Intervals: (0, 2), (1, 3), and an essential class born at 0.5.
    #   x = 0.0: only (0, 2) alive                -> 1
    #   x = 0.5: (0, 2) + essential               -> 2
    #   x = 1.5: all three                        -> 3
    #   x = 2.0: (0, 2) has died; (1, 3) + ess.   -> 2
    #   x = 2.5: (1, 3) + essential               -> 2
    #   x = 3.0: only the essential class         -> 1
    #   x = 10 : only the essential class         -> 1
    pairs = [pair(0, 0.0, 2.0), pair(0, 1.0, 3.0), pair(0, 0.5, math.inf),
             pair(1, 0.0, 100.0)]  # other dimension: ignored
    xs = np.array([0.0, 0.5, 1.5, 2.0, 2.5, 3.0, 10.0])
    counts = betti_curve(pairs, dim=0, xs=xs)
    np.testing.assert_array_equal(counts, [1, 2, 3, 2, 2, 1, 1])
    np.testing.assert_array_equal(betti_curve(pairs, dim=1, xs=[50.0]), [1])
    np.testing.assert_array_equal(betti_curve([], dim=0, xs=[0.0, 1.0]),
                                  [0, 0])


# ---------------------------------------------------------------------------
# General Wasserstein distance
# ---------------------------------------------------------------------------

def _random_pairs(rng, n_points, dim=1):
    births = rng.uniform(0.0, 2.0, size=n_points)
    deaths = births + rng.uniform(0.1, 2.0, size=n_points)
    return [pair(dim, float(b), float(d)) for b, d in zip(births, deaths)]


def test_wasserstein_distance_to_self_is_zero():
    rng = np.random.default_rng(7)
    for _ in range(5):
        pairs = _random_pairs(rng, 4)
        assert wasserstein(pairs, pairs, dim=1, p=1) == pytest.approx(0.0)
        assert wasserstein(pairs, pairs, dim=1, p=2) == pytest.approx(0.0)
        assert wasserstein(pairs, pairs, dim=1, p=2, q=math.inf) == \
            pytest.approx(0.0)


def test_wasserstein_symmetry():
    rng = np.random.default_rng(11)
    a = _random_pairs(rng, 3)
    b = _random_pairs(rng, 4)
    for p, q in [(1, 2), (2, 2), (2, math.inf), (3, 1)]:
        assert wasserstein(a, b, dim=1, p=p, q=q) == pytest.approx(
            wasserstein(b, a, dim=1, p=p, q=q))


def test_wasserstein_p1_qinf_agrees_with_wasserstein1():
    rng = np.random.default_rng(3)
    for _ in range(6):
        a = _random_pairs(rng, int(rng.integers(0, 5)))
        b = _random_pairs(rng, int(rng.integers(0, 5)))
        assert wasserstein(a, b, dim=1, p=1, q=math.inf) == pytest.approx(
            wasserstein1(a, b, dim=1))


def test_wasserstein_single_point_hand_computed():
    a = pairs_from_points([(0.0, 2.0)])
    b = pairs_from_points([(0.0, 4.0)])
    # q = inf, p = 1: matching the points costs max(0, 2) = 2; matching
    # both to the diagonal costs 1 + 2 = 3.  Minimum is 2.
    assert wasserstein(a, b, dim=1, p=1, q=math.inf) == pytest.approx(2.0)
    # q = 2, p = 2: point-to-point L2 cost is sqrt(0^2 + 2^2) = 2, so
    # the powered cost is 4.  The diagonal alternative costs, in
    # powered terms, (2 / sqrt(2))^2 + (4 / sqrt(2))^2 = 2 + 8 = 10.
    # Minimum powered sum is 4, hence W = sqrt(4) = 2.
    assert wasserstein(a, b, dim=1, p=2, q=2) == pytest.approx(2.0)
    # q = 2, p = 1: point-to-point 2 vs diagonal sqrt(2) + 2 sqrt(2)
    # = 3 sqrt(2) ~ 4.24; minimum is 2.
    assert wasserstein(a, b, dim=1, p=1, q=2) == pytest.approx(2.0)


def test_wasserstein_diagonal_matching_hand_computed():
    # One point against the empty diagram: it must go to the diagonal.
    a = pairs_from_points([(0.0, 2.0)])
    # q = inf: diagonal cost (2 - 0) / 2 = 1, for both p = 1 and p = 2
    # (a single term: (1^p)^(1/p) = 1).
    assert wasserstein(a, [], dim=1, p=1, q=math.inf) == pytest.approx(1.0)
    assert wasserstein(a, [], dim=1, p=2, q=math.inf) == pytest.approx(1.0)
    # q = 2: diagonal cost 2 * 2^(1/2 - 1) = sqrt(2).
    assert wasserstein(a, [], dim=1, p=1, q=2) == pytest.approx(math.sqrt(2))


def test_wasserstein_empty_vs_empty_is_zero():
    assert wasserstein([], [], dim=1) == 0.0
    assert wasserstein([], [], dim=0, p=1, q=1) == 0.0


def test_wasserstein_essential_mismatch_is_infinite():
    a = [pair(0, 0.0, math.inf)]
    b = [pair(0, 0.0, math.inf), pair(0, 1.0, math.inf)]
    assert wasserstein(a, b, dim=0) == math.inf
    assert wasserstein(a, a, dim=0) == 0.0


def test_wasserstein_large_p_agrees_with_bottleneck():
    # (0, 2) vs (0, 4) with q = inf: bottleneck is 2 (point matching),
    # and W_p = (2^p)^(1/p) = 2 exactly for every p, since the
    # diagonal alternative (1^p + 2^p)^(1/p) is larger.  So at p = 16
    # the agreement with the bottleneck distance is exact here.
    a = pairs_from_points([(0.0, 2.0)])
    b = pairs_from_points([(0.0, 4.0)])
    bn = bottleneck(a, b, dim=1)
    assert bn == pytest.approx(2.0)
    assert wasserstein(a, b, dim=1, p=16, q=math.inf) == pytest.approx(bn)
    assert wasserstein(a, b, dim=1, p=math.inf, q=math.inf) == \
        pytest.approx(bn)
    # In general W_p >= bottleneck and W_inf equals it: check the
    # bound on a two-point example for a few finite p.
    c = pairs_from_points([(0.0, 2.0), (0.0, 0.4)])
    d = pairs_from_points([(0.0, 2.0)])
    bn_cd = bottleneck(c, d, dim=1)
    for p in (1, 2, 4):
        assert wasserstein(c, d, dim=1, p=p, q=math.inf) >= \
            bn_cd - 1e-12


def test_wasserstein_validation():
    a = pairs_from_points([(0.0, 1.0)])
    with pytest.raises(ValueError):
        wasserstein(a, a, dim=1, p=0.5)
    with pytest.raises(ValueError):
        wasserstein(a, a, dim=1, q=0.0)
    with pytest.raises(ValueError):
        wasserstein(a, a, dim=1, p=math.nan)
