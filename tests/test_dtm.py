"""Distance-to-measure and the DTM-weighted Rips filtration.

The headline test is the robustness claim, measured on one seeded
configuration: a noisy 30-point circle contaminated with three gross
outliers.  Plain Rips on the contaminated cloud sits at bottleneck
4.46 from the clean cloud's diagram in H0 (each outlier is an
isolated component for most of the filtration); the DTM filtration
of the same contaminated cloud sits at 0.79.  In H1 the two are
comparable (0.21 either way) -- DTM's win here is H0 robustness,
and the test says exactly that, no more.
"""

import math

import numpy as np
import pytest

from homologylab import bottleneck, longest_lived, persistence_pairs, pointclouds
from homologylab.dtm import distance_to_measure, dtm_filtration, dtm_persistence

OUTLIERS = np.array([[6.0, 6.0], [-7.0, 3.0], [5.0, -6.0]])


def contaminated():
    clean = pointclouds.noisy_circle(30, seed=7)
    return clean, np.vstack([clean, OUTLIERS])


# ---------------------------------------------------------------------------
# DTM values themselves
# ---------------------------------------------------------------------------

def test_dtm_hand_computed():
    # Points on a line at 0, 1, 2, 10.  Leave-one-out, k = 2:
    # x=0: neighbours 1, 2 -> sqrt((1 + 4) / 2); x=10: neighbours 2, 1
    # at distances 8, 9 -> sqrt((64 + 81) / 2).
    points = np.array([[0.0], [1.0], [2.0], [10.0]])
    dtm = distance_to_measure(points, k=2)
    assert dtm[0] == pytest.approx(math.sqrt(2.5))
    assert dtm[3] == pytest.approx(math.sqrt(72.5))
    assert dtm[1] == pytest.approx(math.sqrt(1.0))  # neighbours 0 and 2
    # k = 1 is the distance to the nearest other point.
    assert distance_to_measure(points, k=1)[3] == pytest.approx(8.0)


def test_dtm_queries():
    points = pointclouds.circle(12)
    at_points = distance_to_measure(points, k=3)
    # Every point of a regular 12-gon has the same neighbourhood.
    assert np.allclose(at_points, at_points[0])
    far = distance_to_measure(points, k=3, queries=np.array([[10.0, 0.0]]))
    assert far[0] > 8.0  # a far-away query has a large DTM
    centre = distance_to_measure(points, k=3, queries=np.array([[0.0, 0.0]]))
    assert centre[0] == pytest.approx(1.0)  # all distances are 1


def test_dtm_mass_matches_k():
    points = pointclouds.noisy_circle(30, seed=7)
    by_k = distance_to_measure(points, k=3)
    by_mass = distance_to_measure(points, mass=0.1)  # ceil(0.1 * 30) = 3
    assert np.allclose(by_k, by_mass)


def test_dtm_validation():
    points = pointclouds.circle(6)
    with pytest.raises(ValueError):
        distance_to_measure(points, k=0)
    with pytest.raises(ValueError):
        distance_to_measure(points, k=6)  # leave-one-out needs k <= n-1
    with pytest.raises(ValueError):
        distance_to_measure(points, k=2, mass=0.5)
    with pytest.raises(ValueError):
        distance_to_measure(points, mass=0.0)
    with pytest.raises(ValueError):
        distance_to_measure(points, mass=1.5)
    with pytest.raises(ValueError):
        dtm_filtration(points, k=2, max_dim=-1)
    with pytest.raises(ValueError):
        dtm_filtration(points, k=2, threshold=math.nan)


def test_dtm_weights_flag_outliers():
    _, dirty = contaminated()
    weights = distance_to_measure(dirty, k=5)
    # Measured on this configuration: clean points up to 0.55, the
    # three gross outliers from 6.67 up -- a >12x separation.
    assert weights[:30].max() < 0.6   # dense circle points
    assert weights[30:].min() > 5.0   # the three gross outliers


# ---------------------------------------------------------------------------
# The filtration
# ---------------------------------------------------------------------------

def test_dtm_filtration_vertex_values():
    points = pointclouds.circle(10)
    filtration = dtm_filtration(points, k=3, max_dim=1)
    weights = distance_to_measure(points, k=3)
    vertex_values = {s[0]: v for s, v in filtration.entries if len(s) == 1}
    for i in range(10):
        assert vertex_values[i] == pytest.approx(weights[i])
        assert vertex_values[i] > 0.0  # unlike Rips, vertices enter late


def test_dtm_recovers_circle_loop():
    points = pointclouds.noisy_circle(30, seed=7)
    pairs = dtm_persistence(points, k=5, max_dim=1, threshold=3.0)
    loop = longest_lived(pairs, dim=1)[0]
    # The loop survives under DTM weighting; its birth is shifted up
    # by the local DTM values, so its persistence (measured 0.68) is
    # shorter than the plain-Rips loop's -- robustness, not a copy.
    assert loop.persistence >= 0.6


def test_dtm_threshold_excludes_heavy_vertices():
    _, dirty = contaminated()
    filtration = dtm_filtration(dirty, k=5, max_dim=1, threshold=3.0)
    present = {s[0] for s, _ in filtration.entries if len(s) == 1}
    assert present == set(range(30))  # outliers (DTM > 5) are absent


# ---------------------------------------------------------------------------
# Robustness: the diagram is closer to the clean diagram with DTM
# ---------------------------------------------------------------------------

def test_dtm_diagram_closer_to_clean_than_rips():
    clean, dirty = contaminated()
    clean_rips = persistence_pairs(clean, max_dim=1, threshold=3.0)
    dirty_rips = persistence_pairs(dirty, max_dim=1, threshold=10.0)
    dirty_dtm = dtm_persistence(dirty, k=5, max_dim=1, threshold=10.0)

    # H0: the dramatic win.  Measured on this configuration: plain
    # Rips 4.46, DTM 0.79.
    b_rips_h0 = bottleneck(clean_rips, dirty_rips, 0)
    b_dtm_h0 = bottleneck(clean_rips, dirty_dtm, 0)
    assert b_rips_h0 >= 3.0
    assert b_dtm_h0 <= 1.0
    assert b_dtm_h0 < 0.35 * b_rips_h0

    # H1: comparable either way (measured 0.21 both); DTM must not be
    # meaningfully worse.
    b_rips_h1 = bottleneck(clean_rips, dirty_rips, 1)
    b_dtm_h1 = bottleneck(clean_rips, dirty_dtm, 1)
    assert b_dtm_h1 <= b_rips_h1 + 0.02


# ---------------------------------------------------------------------------
# Degenerate clouds (advanced scrutiny wave)
# ---------------------------------------------------------------------------

def test_dtm_single_point_is_zero_by_convention():
    # Regression: a single point used to fail with the nonsense bound
    # "k must satisfy 1 <= k <= 0".  Leave-one-out DTM has no
    # neighbours to measure to, so the value is 0 by the package's
    # single-point convention (as in homologylab.mapper's filters),
    # and the DTM persistence of one point is the same single
    # essential H0 class plain Rips gives.
    points = np.array([[3.0, -1.0]])
    assert distance_to_measure(points) == pytest.approx([0.0])
    assert distance_to_measure(points, k=1) == pytest.approx([0.0])
    with pytest.raises(ValueError):
        distance_to_measure(points, k=1, mass=0.5)  # still exclusive
    pairs = dtm_persistence(points)
    assert len(pairs) == 1
    assert pairs[0].dim == 0 and pairs[0].is_essential
    assert pairs[0].birth == pytest.approx(0.0)
    rips_pairs = persistence_pairs(points)
    assert len(rips_pairs) == 1 and rips_pairs[0].is_essential


def test_dtm_empty_cloud_raises_cleanly():
    # Regression: an empty cloud used to fail with "1 <= k <= -1".
    empty = np.empty((0, 2))
    with pytest.raises(ValueError, match="at least one point"):
        distance_to_measure(empty)
    with pytest.raises(ValueError, match="at least one point"):
        distance_to_measure(empty, queries=np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError):
        dtm_persistence(empty)


def test_dtm_single_point_cloud_with_queries_still_works():
    # The queries path never had the leave-one-out problem: k <= n
    # there, so a one-point cloud answers queries normally.
    points = np.array([[0.0, 0.0]])
    values = distance_to_measure(points, k=1, queries=np.array([[3.0, 4.0]]))
    assert values == pytest.approx([5.0])
