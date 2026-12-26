import numpy as np
import pytest

from homologylab import (
    SimplicialComplex,
    cycle_graph,
    disjoint_union,
    filled_triangle,
    hollow_triangle,
    octahedron_boundary,
    solid_tetrahedron,
    tetrahedron_boundary,
    torus_grid,
)
from homologylab.gf2 import matmul_gf2


def test_closure_under_faces():
    k = SimplicialComplex.from_facets([(0, 1, 2)])
    assert (0,) in k and (0, 1) in k and (1, 2) in k and (0, 1, 2) in k
    assert k.f_vector() == (3, 3, 1)
    assert k.dimension == 2
    assert len(k) == 7


def test_empty_complex():
    k = SimplicialComplex()
    assert k.dimension == -1
    assert k.f_vector() == ()
    assert k.euler_characteristic() == 0
    assert k.betti_numbers() == [0]


def test_boundary_matrix_entries():
    k = filled_triangle()
    # Rows: edges (0,1),(0,2),(1,2); one column: the triangle.
    assert k.boundary_matrix(2).tolist() == [[1], [1], [1]]
    # d1: each edge has two endpoint vertices.
    d1 = k.boundary_matrix(1)
    assert d1.shape == (3, 3)
    assert d1.sum(axis=0).tolist() == [2, 2, 2]
    assert k.boundary_matrix(0).shape == (0, 3)


@pytest.mark.parametrize(
    "complex_factory",
    [hollow_triangle, filled_triangle, tetrahedron_boundary,
     solid_tetrahedron, octahedron_boundary, torus_grid,
     lambda: cycle_graph(7),
     lambda: disjoint_union(cycle_graph(5), torus_grid())],
)
def test_boundary_of_boundary_is_zero(complex_factory):
    k = complex_factory()
    for dim in range(2, k.dimension + 1):
        product = matmul_gf2(k.boundary_matrix(dim - 1), k.boundary_matrix(dim))
        assert not product.any(), f"d_{dim-1} o d_{dim} != 0"


@pytest.mark.parametrize(
    "complex_factory,expected_betti,expected_chi",
    [
        (hollow_triangle, [1, 1], 0),          # circle
        (filled_triangle, [1, 0, 0], 1),       # disk / contractible
        (lambda: cycle_graph(9), [1, 1], 0),   # circle
        (tetrahedron_boundary, [1, 0, 1], 2),  # 2-sphere
        (octahedron_boundary, [1, 0, 1], 2),   # 2-sphere
        (solid_tetrahedron, [1, 0, 0, 0], 1),  # 3-ball
        (torus_grid, [1, 2, 1], 0),            # torus
        (lambda: torus_grid(3, 5), [1, 2, 1], 0),
        (lambda: disjoint_union(cycle_graph(5), cycle_graph(6)), [2, 2], 0),
        (lambda: disjoint_union(hollow_triangle(), tetrahedron_boundary()),
         [2, 1, 1], 2),
    ],
)
def test_known_betti_numbers(complex_factory, expected_betti, expected_chi):
    k = complex_factory()
    assert k.betti_numbers() == expected_betti
    assert k.euler_characteristic() == expected_chi


@pytest.mark.parametrize(
    "complex_factory",
    [hollow_triangle, filled_triangle, tetrahedron_boundary,
     octahedron_boundary, torus_grid, solid_tetrahedron],
)
def test_euler_characteristic_equals_alternating_betti(complex_factory):
    k = complex_factory()
    alternating = sum(((-1) ** i) * b for i, b in enumerate(k.betti_numbers()))
    assert k.euler_characteristic() == alternating


def test_torus_f_vector():
    # 4x4 grid: 16 vertices, 48 edges (h/v/diag), 32 triangles.
    assert torus_grid(4, 4).f_vector() == (16, 48, 32)


def test_isolated_vertices():
    k = SimplicialComplex.from_facets([(0,), (1,), (2, 3)])
    assert k.betti_numbers() == [3, 0]
    assert not k.is_connected()
    assert cycle_graph(4).is_connected()
