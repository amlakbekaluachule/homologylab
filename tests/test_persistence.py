import math

import numpy as np
import pytest

from homologylab import Filtration, longest_lived, persistence_pairs, pointclouds
from homologylab.filtration import rips_filtration


def pairs_by_dim(pairs, dim):
    return sorted(
        [(p.birth, p.death) for p in pairs if p.dim == dim],
        key=lambda bd: (bd[0], bd[1]),
    )


def test_hand_computed_filtration():
    """Triangle boundary appearing edge by edge, then filled in.

    Vertices at 0; edges (0,1)@1, (1,2)@2, (0,2)@3 close a loop;
    the 2-simplex @5 fills it.  By hand:
      H0: (0,1), (0,2), (0,inf)   H1: (3,5)
    """
    filtration = Filtration([
        ((0,), 0.0), ((1,), 0.0), ((2,), 0.0),
        ((0, 1), 1.0), ((1, 2), 2.0), ((0, 2), 3.0),
        ((0, 1, 2), 5.0),
    ])
    pairs = filtration.persistence()
    assert pairs_by_dim(pairs, 0) == [(0.0, 1.0), (0.0, 2.0), (0.0, math.inf)]
    assert pairs_by_dim(pairs, 1) == [(3.0, 5.0)]
    loop = longest_lived(pairs, dim=1)[0]
    assert loop.creator == (0, 2)
    assert loop.destroyer == (0, 1, 2)


def test_hand_computed_two_components_merge():
    """Two edges, then a bridge: H0 deaths at 1, 1, and the merge at 4."""
    filtration = Filtration([
        ((0,), 0.0), ((1,), 0.0), ((2,), 0.0), ((3,), 0.0),
        ((0, 1), 1.0), ((2, 3), 1.0), ((1, 2), 4.0),
    ])
    pairs = filtration.persistence()
    assert pairs_by_dim(pairs, 0) == [
        (0.0, 1.0), (0.0, 1.0), (0.0, 4.0), (0.0, math.inf),
    ]
    assert pairs_by_dim(pairs, 1) == []


def test_filtration_closes_under_faces_and_orders_them_first():
    filtration = Filtration([((0, 1, 2), 2.0)])
    entries = filtration.entries
    assert len(entries) == 7
    # Faces enter no later than the triangle, and before it in the order.
    assert all(v <= 2.0 for _, v in entries)
    assert entries[-1][0] == (0, 1, 2)
    assert filtration.complex_at(2.0).betti_numbers() == [1, 0, 0]
    assert filtration.complex_at(1.0).betti_numbers() == [0]


def test_betti_numbers_along_filtration_match_pairs():
    """At any threshold, beta_k = #{pairs in dim k alive at threshold}."""
    points = pointclouds.noisy_circle(30, seed=1)
    filtration = rips_filtration(points, max_dim=2, threshold=1.2)
    pairs = [p for p in filtration.persistence() if p.dim <= 2]
    for threshold in [0.05, 0.15, 0.3, 0.6, 1.2]:
        betti = filtration.complex_at(threshold).betti_numbers(2)
        alive = [
            sum(1 for p in pairs if p.dim == k and p.birth <= threshold < p.death)
            for k in range(3)
        ]
        assert betti == alive, f"threshold {threshold}"


def test_rips_circle_long_lived_loop():
    pairs = persistence_pairs(pointclouds.circle(20), max_dim=1)
    loop = longest_lived(pairs, dim=1)[0]
    # Born when neighbouring points connect: chord 2 sin(pi/20) = 0.313.
    assert loop.birth == pytest.approx(2 * math.sin(math.pi / 20), abs=1e-9)
    assert loop.death == pytest.approx(1.782, abs=0.01)
    # Every other H1 class is born and dies at the same scale (noise).
    others = [p for p in pairs if p.dim == 1 and p is not loop]
    assert all(p.persistence < 1e-9 for p in others)
    # One essential component.
    assert sum(p.is_essential for p in pairs if p.dim == 0) == 1


def test_rips_two_clusters():
    pairs = persistence_pairs(pointclouds.two_clusters(), max_dim=1)
    h0 = sorted(pairs_by_dim(pairs, 0), key=lambda bd: bd[1], reverse=True)
    # The two clusters merge at ~2.38, far above within-cluster scales.
    assert h0[0] == (0.0, math.inf)
    assert h0[1][1] == pytest.approx(2.376, abs=0.01)
    assert h0[2][1] < 0.9
    # At threshold 1.5 the complex has exactly two components.
    filtration = rips_filtration(pointclouds.two_clusters(), max_dim=1, threshold=1.5)
    assert filtration.complex_at(1.5).betti_numbers(0) == [2]


def test_rips_figure_eight_two_loops():
    pairs = persistence_pairs(pointclouds.figure_eight(40), max_dim=1, threshold=1.0)
    loops = longest_lived(pairs, dim=1, count=2)
    assert len(loops) == 2
    assert all(p.persistence > 0.4 for p in loops)
    third = longest_lived(pairs, dim=1, count=3)[2]
    assert third.persistence < 0.05


def test_rips_sphere_void():
    pairs = persistence_pairs(pointclouds.sphere(60), max_dim=2, threshold=1.2)
    void = longest_lived(pairs, dim=2)[0]
    assert void.birth == pytest.approx(1.124, abs=0.02)
    assert void.is_essential  # death lies beyond the threshold


def test_rips_torus_two_loops_and_void():
    pairs = persistence_pairs(pointclouds.torus(120), max_dim=2, threshold=1.6)
    loops = longest_lived(pairs, dim=1, count=2)
    assert all(p.birth < 1.1 and p.is_essential for p in loops)
    void = longest_lived(pairs, dim=2)[0]
    assert void.birth == pytest.approx(1.417, abs=0.02)
    assert void.death == pytest.approx(1.579, abs=0.02)


def test_noisy_circle_loop_dominates():
    pairs = persistence_pairs(pointclouds.noisy_circle(), max_dim=1, threshold=2.0)
    loop = longest_lived(pairs, dim=1)[0]
    assert loop.birth == pytest.approx(0.702, abs=0.02)
    assert loop.death == pytest.approx(1.644, abs=0.02)
    assert loop.persistence > 0.8
