"""Tests for the 2D alpha complex: Delaunay triangulation + persistence.

The Delaunay checks are deliberately independent of the implementation:
the convex hull in this file is a separate monotone-chain routine, hull
areas are computed with the shoelace formula, circumcircles are checked
directly from their centre/radius definition, and the triangle count is
the Euler-formula count ``2n - 2 - h`` for a triangulation of ``n``
points whose convex hull has ``h`` vertices (all hull points extreme,
as holds almost surely for the seeded random clouds used here).
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest

from homologylab import pointclouds
from homologylab.alpha import (
    alpha_complex_at,
    alpha_filtration,
    alpha_persistence,
    circumcenter,
    circumcircle,
    circumradius,
    convex_hull,
    delaunay_edges,
    delaunay_triangulation,
    diametral_ball_is_empty,
    edge_alpha_values,
    edge_index,
    incircle,
    is_gabriel_edge,
    orientation,
    point_in_circumcircle,
    signed_triangle_area,
    triangle_alpha_values,
    triangle_area,
    triangle_classification,
)
from homologylab.filtration import persistence_pairs

TOL = 1e-7


# ---------------------------------------------------------------------------
# Independent helpers (not shared with the implementation under test)
# ---------------------------------------------------------------------------

def _hull_indices(points: np.ndarray) -> list[int]:
    """Monotone-chain convex hull, CCW, extreme points only."""
    order = sorted(
        range(len(points)), key=lambda i: (points[i, 0], points[i, 1])
    )

    def cross(o: int, a: int, b: int) -> float:
        return float(
            (points[a, 0] - points[o, 0]) * (points[b, 1] - points[o, 1])
            - (points[a, 1] - points[o, 1]) * (points[b, 0] - points[o, 0])
        )

    lower: list[int] = []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(i)
    upper: list[int] = []
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]


def _polygon_area(points: np.ndarray, indices: list[int]) -> float:
    """Shoelace area of the polygon through ``indices``."""
    total = 0.0
    for a, b in zip(indices, indices[1:] + indices[:1]):
        total += points[a, 0] * points[b, 1] - points[b, 0] * points[a, 1]
    return abs(total) / 2.0


def _random_cloud(seed: int, n: int = 18, scale: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((n, 2)) * scale


def _assert_valid_triangulation(points: np.ndarray, triangles) -> None:
    """Shared Delaunay validity checks, from first principles."""
    n = len(points)
    for tri in triangles:
        # All triangle vertices are input points, all distinct.
        assert len(set(tri)) == 3
        assert all(0 <= v < n for v in tri)
        # Counterclockwise orientation.
        a, b, c = (points[i] for i in tri)
        assert orientation(a, b, c) > 0
        assert signed_triangle_area(a, b, c) > 0
        # Empty circumcircle: no other point strictly inside.
        centre, radius = circumcircle(a, b, c)
        for k in range(n):
            if k in tri:
                continue
            dist = float(np.linalg.norm(points[k] - centre))
            assert dist >= radius - 1e-7, (tri, k, dist, radius)
    # The triangles tile the convex hull exactly.
    hull = _hull_indices(points)
    tri_area = sum(
        triangle_area(points[a], points[b], points[c]) for a, b, c in triangles
    )
    assert tri_area == pytest.approx(_polygon_area(points, hull), abs=1e-7)


# ---------------------------------------------------------------------------
# Geometric helpers
# ---------------------------------------------------------------------------

class TestGeometryHelpers:
    def test_orientation_signs(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 0.0])
        c = np.array([0.0, 1.0])
        assert orientation(a, b, c) > 0
        assert orientation(a, c, b) < 0
        assert orientation(a, b, np.array([2.0, 0.0])) == pytest.approx(0.0)

    def test_triangle_area(self):
        a = np.array([0.0, 0.0])
        b = np.array([4.0, 0.0])
        c = np.array([0.0, 3.0])
        assert triangle_area(a, b, c) == pytest.approx(6.0)
        assert signed_triangle_area(a, c, b) == pytest.approx(-6.0)

    def test_circumcenter_of_right_triangle_is_hypotenuse_midpoint(self):
        a = np.array([0.0, 0.0])
        b = np.array([2.0, 0.0])
        c = np.array([0.0, 2.0])
        centre = circumcenter(a, b, c)
        assert centre == pytest.approx(np.array([1.0, 1.0]))
        assert circumradius(a, b, c) == pytest.approx(math.sqrt(2.0))

    def test_circumcircle_passes_through_all_three_points(self):
        rng = np.random.default_rng(42)
        for _ in range(10):
            a, b, c = rng.random((3, 2))
            if abs(orientation(a, b, c)) < 0.05:
                continue
            centre, radius = circumcircle(a, b, c)
            for p in (a, b, c):
                assert float(np.linalg.norm(p - centre)) == pytest.approx(
                    radius, abs=1e-9
                )

    def test_circumcenter_collinear_raises(self):
        with pytest.raises(ValueError):
            circumcenter(
                np.array([0.0, 0.0]),
                np.array([1.0, 0.0]),
                np.array([2.0, 0.0]),
            )

    def test_equilateral_circumradius(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 0.0])
        c = np.array([0.5, math.sqrt(3.0) / 2.0])
        assert circumradius(a, b, c) == pytest.approx(1.0 / math.sqrt(3.0))

    def test_incircle_predicate(self):
        a = np.array([0.0, 0.0])
        b = np.array([2.0, 0.0])
        c = np.array([0.0, 2.0])
        inside = np.array([0.25, 0.25])
        outside = np.array([3.0, 3.0])
        on_circle = np.array([2.0, 2.0])  # completes the square
        assert incircle(a, b, c, inside) > 0
        assert point_in_circumcircle(a, b, c, inside)
        assert incircle(a, b, c, outside) < 0
        assert not point_in_circumcircle(a, b, c, outside)
        assert incircle(a, b, c, on_circle) == pytest.approx(0.0, abs=1e-9)
        assert not point_in_circumcircle(a, b, c, on_circle)

    @pytest.mark.parametrize(
        "coords,expected",
        [
            # Equilateral: acute.
            (((0, 0), (1, 0), (0.5, math.sqrt(3) / 2)), "acute"),
            # 3-4-5 triangle: right.
            (((0, 0), (3, 0), (0, 4)), "right"),
            # Long base, low apex: obtuse at the apex.
            (((0, 0), (4, 0), (1, 0.5)), "obtuse"),
        ],
    )
    def test_triangle_classification(self, coords, expected):
        a, b, c = (np.array(p, dtype=float) for p in coords)
        assert triangle_classification(a, b, c) == expected


# ---------------------------------------------------------------------------
# Delaunay triangulation on random clouds
# ---------------------------------------------------------------------------

class TestDelaunayRandom:
    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
    @pytest.mark.parametrize("n", [8, 15, 25])
    def test_random_clouds(self, seed, n):
        points = _random_cloud(seed * 100 + n, n=n)
        triangles = delaunay_triangulation(points)
        _assert_valid_triangulation(points, triangles)
        # Euler count: a triangulation of n points with h hull
        # vertices has exactly 2n - 2 - h triangles and 3n - 3 - h
        # edges.
        h = len(_hull_indices(points))
        assert len(triangles) == 2 * n - 2 - h
        assert len(delaunay_edges(triangles)) == 3 * n - 3 - h

    def test_deterministic_output(self):
        points = _random_cloud(7)
        assert delaunay_triangulation(points) == delaunay_triangulation(points)

    def test_no_duplicate_triangles(self):
        points = _random_cloud(8, n=30)
        triangles = delaunay_triangulation(points)
        assert len({tuple(sorted(t)) for t in triangles}) == len(triangles)

    def test_edge_index_structure(self):
        points = _random_cloud(9, n=20)
        triangles = delaunay_triangulation(points)
        index = edge_index(triangles)
        hull = set(_hull_indices(points))
        hull_edges = {
            tuple(sorted((hull_list[i], hull_list[(i + 1) % len(hull_list)])))
            for i, hull_list in enumerate([sorted(hull, key=list(hull).index)])
        }
        # Interior edges have two incident triangles, hull edges one.
        for edge, incident in index.items():
            assert 1 <= len(incident) <= 2
            for tri in incident:
                assert edge[0] in tri and edge[1] in tri
        ones = {e for e, inc in index.items() if len(inc) == 1}
        # The singly-incident edges are exactly the hull boundary cycle:
        # each hull vertex is in exactly two of them.
        from collections import Counter

        degree = Counter(v for edge in ones for v in edge)
        assert set(degree) == hull
        assert all(d == 2 for d in degree.values())
        assert hull_edges  # (kept simple; the degree check is the test)

    def test_convex_hull_helper_agrees_with_independent_hull(self):
        for seed in range(5):
            points = _random_cloud(seed, n=16)
            assert set(convex_hull(points)) == set(_hull_indices(points))

    def test_translation_and_scaling_invariance(self):
        points = _random_cloud(11, n=14)
        base = {tuple(sorted(t)) for t in delaunay_triangulation(points)}
        moved = {tuple(sorted(t)) for t in delaunay_triangulation(points * 5 + 7)}
        assert base == moved


# ---------------------------------------------------------------------------
# Delaunay triangulation on structured / degenerate sets
# ---------------------------------------------------------------------------

class TestDelaunayStructured:
    def test_grid_cocircular_degeneracies(self):
        # Every unit square is cocircular: either diagonal is a valid
        # Delaunay choice.  Assert a valid covering triangulation and
        # the empty-circle property up to tolerance, not a diagonal.
        points = np.array(
            [[i, j] for i in range(4) for j in range(4)], dtype=float
        )
        triangles = delaunay_triangulation(points)
        _assert_valid_triangulation(points, triangles)
        # 9 unit squares, 2 triangles each.
        assert len(triangles) == 18

    def test_points_on_a_circle(self):
        for n in (8, 12, 20):
            points = pointclouds.circle(n)
            triangles = delaunay_triangulation(points)
            _assert_valid_triangulation(points, triangles)
            # Triangulating a convex n-gon gives n - 2 triangles.
            assert len(triangles) == n - 2

    def test_two_clusters(self):
        points = pointclouds.two_clusters()
        triangles = delaunay_triangulation(points)
        _assert_valid_triangulation(points, triangles)

    def test_noisy_circle_cloud(self):
        points = pointclouds.noisy_circle(30)
        triangles = delaunay_triangulation(points)
        _assert_valid_triangulation(points, triangles)

    def test_figure_eight_crossing_is_a_duplicate_point(self):
        # The lemniscate parametrisation passes through the origin
        # twice, so the cloud literally contains a coincident pair
        # and the documented duplicate behaviour applies.
        with pytest.raises(ValueError, match="duplicate"):
            delaunay_triangulation(pointclouds.figure_eight(30))

    def test_single_triangle(self):
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        assert delaunay_triangulation(points) == [(0, 1, 2)]

    def test_square_picks_a_diagonal(self):
        points = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        )
        triangles = delaunay_triangulation(points)
        assert len(triangles) == 2
        _assert_valid_triangulation(points, triangles)

    def test_interior_point_is_connected(self):
        points = np.array(
            [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [1.0, 1.0]]
        )
        triangles = delaunay_triangulation(points)
        # The centre point fans to all four corners.
        assert len(triangles) == 4
        assert all(4 in tri for tri in triangles)


# ---------------------------------------------------------------------------
# Alpha values
# ---------------------------------------------------------------------------

class TestAlphaValues:
    def test_vertex_values_are_zero(self):
        points = _random_cloud(3, n=10)
        filtration = alpha_filtration(points)
        values = dict(filtration.entries)
        for i in range(len(points)):
            assert values[(i,)] == 0.0

    def test_equilateral_triangle_values(self):
        points = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3) / 2]]
        )
        tri_values = triangle_alpha_values(points, delaunay_triangulation(points))
        assert tri_values[(0, 1, 2)] == pytest.approx(1 / math.sqrt(3))
        edge_values = edge_alpha_values(points, delaunay_triangulation(points))
        # Each edge is Gabriel (opposite vertex outside the diametral
        # ball), so each is worth half its length.
        assert all(v == pytest.approx(0.5) for v in edge_values.values())
        assert all(is_gabriel_edge(points, i, j) for i, j in edge_values)

    def test_right_triangle_value_is_half_hypotenuse(self):
        points = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
        tri_values = triangle_alpha_values(points, delaunay_triangulation(points))
        assert tri_values[(0, 1, 2)] == pytest.approx(2.5)

    def test_obtuse_triangle_value_is_half_longest_edge(self):
        points = np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 0.5]])
        triangles = delaunay_triangulation(points)
        tri_values = triangle_alpha_values(points, triangles)
        assert tri_values[(0, 1, 2)] == pytest.approx(2.0)

    def test_longest_edge_of_obtuse_triangle_is_not_gabriel(self):
        # The apex sees the long base under an obtuse angle, i.e. it
        # lies inside the base's diametral ball (Thales).
        points = np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 0.5]])
        assert not diametral_ball_is_empty(points, 0, 1)
        assert not is_gabriel_edge(points, 0, 1)
        # Its alpha value therefore comes from its triangle: 2.0.
        edge_values = edge_alpha_values(points, delaunay_triangulation(points))
        assert edge_values[(0, 1)] == pytest.approx(2.0)

    def test_non_gabriel_edge_takes_min_incident_triangle_value(self):
        points = _random_cloud(21, n=20)
        triangles = delaunay_triangulation(points)
        tri_values = triangle_alpha_values(points, triangles)
        edge_values = edge_alpha_values(points, triangles)
        index = edge_index(triangles)
        for edge, value in edge_values.items():
            if is_gabriel_edge(points, *edge):
                length = float(np.linalg.norm(points[edge[0]] - points[edge[1]]))
                assert value == pytest.approx(length / 2)
            else:
                expected = min(
                    tri_values[tuple(sorted(t))] for t in index[edge]
                )
                assert value == pytest.approx(expected)

    def test_raw_values_are_face_monotone(self):
        # Asserted on the raw geometric values (via the public value
        # dicts), not merely after Filtration closure.
        for seed in range(6):
            points = _random_cloud(seed + 30, n=18)
            triangles = delaunay_triangulation(points)
            tri_values = triangle_alpha_values(points, triangles)
            edge_values = edge_alpha_values(points, triangles)
            for tri, value in tri_values.items():
                for edge in combinations(tri, 2):
                    assert edge_values[tuple(sorted(edge))] <= value + 1e-9
            assert all(v >= 0.0 for v in edge_values.values())


# ---------------------------------------------------------------------------
# Filtration validity
# ---------------------------------------------------------------------------

class TestFiltrationValidity:
    def test_entries_are_only_delaunay_simplices(self):
        points = _random_cloud(41, n=16)
        triangles = delaunay_triangulation(points)
        delaunay = {(i,) for i in range(len(points))}
        delaunay |= set(delaunay_edges(triangles))
        delaunay |= {tuple(sorted(t)) for t in triangles}
        filtration = alpha_filtration(points)
        for simplex, _value in filtration.entries:
            assert simplex in delaunay

    def test_filtration_values_are_face_monotone(self):
        points = pointclouds.two_clusters()
        values = dict(alpha_filtration(points).entries)
        for simplex, value in values.items():
            for face in combinations(simplex, len(simplex) - 1):
                if face:
                    assert values[tuple(sorted(face))] <= value + 1e-12

    def test_filtration_is_sorted_by_value(self):
        points = _random_cloud(43, n=14)
        values = alpha_filtration(points).values
        assert values == sorted(values)

    def test_max_dim_zero_has_no_triangles(self):
        points = _random_cloud(44, n=12)
        filtration = alpha_filtration(points, max_dim=0)
        assert all(len(s) <= 2 for s in filtration.simplices)

    def test_max_dim_one_still_includes_triangles_as_destroyers(self):
        points = _random_cloud(45, n=12)
        filtration = alpha_filtration(points, max_dim=1)
        assert any(len(s) == 3 for s in filtration.simplices)
        # ... and hence has no spurious essential H1 classes.
        pairs = alpha_persistence(points, max_dim=1)
        assert all(not p.is_essential for p in pairs if p.dim == 1)

    def test_negative_max_dim_raises(self):
        with pytest.raises(ValueError):
            alpha_filtration(_random_cloud(46, n=5), max_dim=-1)


# ---------------------------------------------------------------------------
# Alpha vs Rips, and persistence on known examples
# ---------------------------------------------------------------------------

class TestAlphaVsRips:
    @pytest.mark.parametrize("n", [12, 16, 20])
    def test_circle_has_one_long_lived_h1(self, n):
        points = pointclouds.circle(n)
        pairs = alpha_persistence(points)
        h1 = [p for p in pairs if p.dim == 1]
        long_lived = [p for p in h1 if p.persistence > 0.3]
        assert len(long_lived) == 1
        loop = long_lived[0]
        # Birth: half the adjacent-point chord length.
        chord = 2.0 * math.sin(math.pi / n)
        assert loop.birth == pytest.approx(chord / 2, abs=1e-9)
        # Death: the common circumradius of the circle points.
        assert loop.death == pytest.approx(1.0, abs=1e-9)
        # Every other H1 pair is born and dies at the same value.
        for p in h1:
            if p is not loop:
                assert p.persistence == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize(
        "points",
        [
            pointclouds.circle(14),
            pointclouds.two_clusters(n_per=10),
            _random_cloud(51, n=12),
        ],
    )
    def test_h0_merges_agree_with_rips_up_to_convention(self, points):
        # Alpha values are radii, Rips values are diameters, so the
        # H0 death scales differ by exactly the factor 2 -- the merge
        # *events* (which edges, in which order) are the same.
        alpha_deaths = sorted(
            p.death
            for p in alpha_persistence(points, max_dim=0)
            if p.dim == 0 and not p.is_essential
        )
        rips_deaths = sorted(
            p.death
            for p in persistence_pairs(points, max_dim=0)
            if p.dim == 0 and not p.is_essential
        )
        assert len(alpha_deaths) == len(rips_deaths) == len(points) - 1
        for a, r in zip(alpha_deaths, rips_deaths):
            assert 2.0 * a == pytest.approx(r, abs=1e-9)

    def test_two_clusters_have_one_dominant_h0_death(self):
        points = pointclouds.two_clusters()
        deaths = sorted(
            p.death
            for p in alpha_persistence(points, max_dim=0)
            if p.dim == 0 and not p.is_essential
        )
        # The final merge (between the clusters) dwarfs the rest.
        assert deaths[-1] > 2.0 * deaths[-2]

    def test_no_essential_h1_for_a_generic_cloud(self):
        points = _random_cloud(52, n=15)
        pairs = alpha_persistence(points)
        assert all(not p.is_essential for p in pairs if p.dim >= 1)
        assert sum(1 for p in pairs if p.dim == 0 and p.is_essential) == 1


# ---------------------------------------------------------------------------
# alpha_complex_at and Betti numbers
# ---------------------------------------------------------------------------

class TestAlphaComplexAt:
    def test_at_zero_only_vertices(self):
        points = _random_cloud(61, n=13)
        complex_ = alpha_complex_at(points, 0.0)
        assert complex_.betti_numbers() == [len(points)]
        assert complex_.f_vector() == (len(points),)

    def test_at_negative_value_empty(self):
        points = _random_cloud(62, n=6)
        assert len(alpha_complex_at(points, -1.0)) == 0

    def test_at_huge_value_is_the_contractible_delaunay_complex(self):
        for points in (
            _random_cloud(63, n=17),
            pointclouds.two_clusters(n_per=8),
            pointclouds.circle(11),
        ):
            complex_ = alpha_complex_at(points, 1e9)
            assert complex_.betti_numbers() == [1, 0, 0]
            assert complex_.euler_characteristic() == 1

    def test_circle_intermediate_value_has_beta1_one(self):
        for n in (12, 16, 20):
            points = pointclouds.circle(n)
            edge_scale = math.sin(math.pi / n)  # half the chord length
            midway = (edge_scale + 1.0) / 2.0  # below the circumradius
            complex_ = alpha_complex_at(points, midway)
            betti = complex_.betti_numbers(2)
            assert betti[0] == 1
            assert betti[1] == 1

    def test_circle_below_edge_scale_has_no_edges(self):
        points = pointclouds.circle(12)
        edge_scale = math.sin(math.pi / 12)
        complex_ = alpha_complex_at(points, edge_scale * 0.99)
        assert complex_.betti_numbers() == [12]

    def test_complex_grows_monotonically(self):
        points = _random_cloud(64, n=14)
        sizes = [
            len(alpha_complex_at(points, v))
            for v in (0.0, 0.1, 0.3, 0.6, 1.0, 1e9)
        ]
        assert sizes == sorted(sizes)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_one_point(self):
        points = np.array([[1.0, 2.0]])
        assert delaunay_triangulation(points) == []
        filtration = alpha_filtration(points)
        assert filtration.entries == [((0,), 0.0)]
        pairs = alpha_persistence(points)
        assert len(pairs) == 1
        assert pairs[0].dim == 0 and pairs[0].is_essential
        assert alpha_complex_at(points, 0.0).betti_numbers() == [1]

    def test_two_points(self):
        points = np.array([[0.0, 0.0], [2.0, 0.0]])
        assert delaunay_triangulation(points) == []
        pairs = alpha_persistence(points)
        finite = [p for p in pairs if not p.is_essential]
        assert len(finite) == 1
        assert finite[0].dim == 0
        # The single edge is worth half its length.
        assert finite[0].death == pytest.approx(1.0)
        assert alpha_complex_at(points, 1.0).betti_numbers(0) == [1]
        assert alpha_complex_at(points, 0.5).betti_numbers(0) == [2]

    def test_three_points_form_one_filled_triangle(self):
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        assert len(delaunay_triangulation(points)) == 1
        assert alpha_complex_at(points, 1e9).betti_numbers() == [1, 0, 0]
        pairs = alpha_persistence(points)
        assert all(p.dim == 0 for p in pairs if p.persistence > 1e-9)

    def test_duplicate_points_raise(self):
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
        with pytest.raises(ValueError, match="duplicate"):
            delaunay_triangulation(points)
        with pytest.raises(ValueError, match="duplicate"):
            alpha_filtration(points)
        with pytest.raises(ValueError, match="duplicate"):
            alpha_persistence(points)

    def test_collinear_points_have_no_triangles_and_h0_only(self):
        points = np.array(
            [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [4.0, 0.0], [6.0, 0.0]]
        )
        assert delaunay_triangulation(points) == []
        pairs = alpha_persistence(points)
        # Persistence is H0 only: consecutive points merge at half
        # their gaps (0.5, 1.0, 0.5, 1.0), one component survives.
        assert all(p.dim == 0 for p in pairs)
        deaths = sorted(p.death for p in pairs if not p.is_essential)
        assert deaths == pytest.approx([0.5, 0.5, 1.0, 1.0])
        assert sum(1 for p in pairs if p.is_essential) == 1
        # At a large value the complex is a path: contractible.
        complex_ = alpha_complex_at(points, 1e9)
        assert complex_.betti_numbers(2)[:2] == [1, 0]
        assert complex_.f_vector() == (5, 4)

    def test_collinear_diagonal_points(self):
        points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        assert delaunay_triangulation(points) == []
        pairs = alpha_persistence(points)
        assert all(p.dim == 0 for p in pairs)
        deaths = sorted(p.death for p in pairs if not p.is_essential)
        assert deaths == pytest.approx([math.sqrt(2) / 2] * 2)

    def test_wrong_shape_raises(self):
        with pytest.raises(ValueError):
            delaunay_triangulation(np.zeros((5, 3)))
        with pytest.raises(ValueError):
            alpha_filtration(np.zeros(4))
        with pytest.raises(ValueError):
            alpha_filtration(np.array([[0.0, 0.0], [np.inf, 1.0]]))
