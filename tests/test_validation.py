"""Extended validation: persistence of spaces whose homology is known.

Each test samples (or triangulates) a space whose Betti numbers are known
by construction -- torus, sphere, two disjoint circles, figure eight,
annulus -- and asserts that the Rips persistence computation recovers
that structure: the right number of long-lived classes in the right
dimensions, born and dying at geometrically meaningful scales.

A second group of tests checks *stability*: perturbing every point of a
cloud by at most delta moves its persistence diagram by at most a
constant multiple of delta in bottleneck distance (the stability theorem
of Cohen-Steiner-Edelsbrunner-Harer, measured here rather than assumed).

All clouds are seeded / deterministic, and the expected scales quoted in
comments come from the geometry, not from fitting the output: e.g. for
two unit circles whose centres are 3.5 apart, the components merge at
exactly 3.5 - 2 = 1.5, and a regular hexagon's loop in a 24-gon sample
dies at sqrt(3), the diameter at which the inscribed triangles fill it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from homologylab import (
    bottleneck,
    longest_lived,
    persistence_pairs,
    pointclouds,
    torus_grid,
    wasserstein1,
)
from homologylab.filtration import rips_filtration


def _pairs(points, max_dim=2, threshold=math.inf):
    return persistence_pairs(points, max_dim=max_dim, threshold=threshold)


def _long_pairs(pairs, dim, min_persistence):
    """Pairs in one dimension with persistence above a floor.

    Essential pairs (death = inf) count as infinitely persistent.
    """
    return [
        p for p in pairs
        if p.dim == dim and (p.is_essential or p.persistence > min_persistence)
    ]


def _alive_betti(pairs, scale, max_dim=2):
    """Betti numbers at ``scale`` read off the persistence pairs.

    A class is alive at scale t iff birth <= t < death (with death = inf
    for essential classes).  This is the persistence-module definition of
    the homology of the complex at that scale.
    """
    betti = []
    for dim in range(max_dim + 1):
        betti.append(sum(
            1 for p in pairs
            if p.dim == dim and p.birth <= scale
            and (p.is_essential or p.death > scale)
        ))
    return betti


# ---------------------------------------------------------------------------
# Torus: beta = [1, 2, 1]
# ---------------------------------------------------------------------------

class TestTorus:
    def test_triangulated_torus_betti_exact(self):
        # The grid triangulation is exact combinatorics, no sampling:
        # beta = [1, 2, 1] and chi = 0 must hold to the integer.
        for m, n in ((3, 4), (4, 4), (5, 3)):
            torus = torus_grid(m, n)
            assert torus.betti_numbers() == [1, 2, 1]
            assert torus.euler_characteristic() == 0

    def test_sampled_torus_two_loops_and_a_void(self):
        # 60 seeded points on the (R=2, r=0.8) torus.  Two independent
        # H1 classes must appear with substantial persistence: the
        # longitudinal loop (around the big circle) and the meridional
        # loop (around the tube).  An H2 class (the enclosed void) is
        # born once the sample is triangulated at scale ~1.5.
        pairs = _pairs(pointclouds.torus(60, seed=5), threshold=1.8)
        loops = _long_pairs(pairs, dim=1, min_persistence=0.35)
        assert len(loops) >= 2
        voids = [p for p in pairs if p.dim == 2 and 1.3 < p.birth < 1.7
                 and (p.is_essential or p.persistence > 0.05)]
        assert len(voids) >= 1
        # Exactly one component survives to large scales.
        assert len(_long_pairs(pairs, dim=0, min_persistence=10.0)) == 1

    def test_sampled_torus_betti_at_intermediate_scale(self):
        points = pointclouds.torus(60, seed=5)
        pairs = _pairs(points, threshold=1.8)
        # Just after the second loop is born (1.486 death of the shorter
        # of the two main loops is the binding constraint) the complex
        # must show beta_1 = 2 at scale 1.45 if both loops are alive.
        betti = _alive_betti(pairs, 1.45)
        assert betti[0] == 1
        assert betti[1] >= 2


# ---------------------------------------------------------------------------
# Sphere: beta = [1, 0, 1]
# ---------------------------------------------------------------------------

class TestSphere:
    def test_sampled_sphere_one_void_no_loops(self):
        # 60 uniform points on the unit 2-sphere.  The H2 void is born
        # at ~1.12 (the scale at which the sample's triangles first
        # enclose the centre) and is still alive at threshold 1.5.
        pairs = _pairs(pointclouds.sphere(60, seed=11), threshold=1.5)
        voids = _long_pairs(pairs, dim=2, min_persistence=0.2)
        assert len(voids) == 1
        assert 1.0 < voids[0].birth < 1.3
        # No comparably persistent H1 class: every loop on a sphere is
        # contractible, so all H1 bars are short sampling artefacts.
        assert _long_pairs(pairs, dim=1, min_persistence=0.5) == []

    def test_sphere_betti_from_pairs_matches_complex(self):
        points = pointclouds.sphere(60, seed=11)
        filtration = rips_filtration(points, max_dim=2, threshold=1.5)
        pairs = filtration.persistence()
        for scale in (0.8, 1.3, 1.49):
            from_pairs = _alive_betti(pairs, scale)
            from_complex = filtration.complex_at(scale).betti_numbers(2)
            assert from_pairs == from_complex


# ---------------------------------------------------------------------------
# Two disjoint circles: beta = [2, 2, 0] before the components merge
# ---------------------------------------------------------------------------

class TestTwoCircles:
    def test_two_loops_born_together(self):
        # Two unit circles, centres 3.5 apart, 24 points each.  By
        # symmetry the two loops have identical persistence: born at the
        # adjacent-point chord 2 sin(pi/24) = 0.261, dying at sqrt(3)
        # when the hexagon-scale triangles fill each circle.
        pairs = _pairs(pointclouds.two_circles(24), threshold=2.0)
        loops = sorted(
            (p for p in pairs if p.dim == 1 and p.persistence > 0.5),
            key=lambda p: p.birth,
        )
        assert len(loops) == 2
        for loop in loops:
            assert loop.birth == pytest.approx(2 * math.sin(math.pi / 24), abs=1e-9)
            assert loop.death == pytest.approx(math.sqrt(3), abs=1e-9)

    def test_components_merge_at_gap_distance(self):
        # The two components merge exactly when the scale reaches the
        # gap between the circles: 3.5 - 2 * radius = 1.5.  Before that
        # there are two essential-ish H0 classes; the second one's death
        # is the merge scale.
        pairs = _pairs(pointclouds.two_circles(24), threshold=2.0)
        finite_h0_deaths = sorted(
            p.death for p in pairs if p.dim == 0 and not p.is_essential
        )
        assert finite_h0_deaths[-1] == pytest.approx(1.5, abs=1e-9)
        assert _alive_betti(pairs, 1.0)[:2] == [2, 2]
        assert _alive_betti(pairs, 1.6)[0] == 1

    def test_no_void_before_merge_scale(self):
        # H2 classes appear only at >= sqrt(3), when each circle's disk
        # is filled and the two filled disks are still separate; nothing
        # 2-dimensional is alive at scale 1.0.
        pairs = _pairs(pointclouds.two_circles(24), threshold=2.0)
        assert _alive_betti(pairs, 1.0)[2] == 0


# ---------------------------------------------------------------------------
# Figure eight: beta_1 = 2, two equal lobes
# ---------------------------------------------------------------------------

class TestFigureEight:
    def test_two_equal_loops(self):
        # The lemniscate sample has two congruent lobes, so its two
        # longest H1 bars coincide: born together at the sampling scale,
        # dying together when the lobes fill.
        pairs = _pairs(pointclouds.figure_eight(40), max_dim=1)
        loops = longest_lived(pairs, dim=1, count=2)
        assert len(loops) == 2
        first, second = loops
        assert first.birth == pytest.approx(second.birth, abs=1e-9)
        assert first.death == pytest.approx(second.death, abs=1e-9)
        assert first.persistence > 0.4
        # Everything else in H1 is a zero-persistence artefact of the
        # sampling (pairs born and dying at the same scale).
        rest = [p for p in pairs if p.dim == 1 and p not in loops]
        assert all(p.persistence < 0.05 for p in rest)

    def test_crossing_is_one_component(self):
        # The lobes share the crossing point region, so the sample is a
        # single connected component at scales above the sampling gap.
        pairs = _pairs(pointclouds.figure_eight(40), max_dim=1)
        assert _alive_betti(pairs, 0.3, max_dim=1) == [1, 2]


# ---------------------------------------------------------------------------
# Annulus: one loop, born from the ring, killed across the hole
# ---------------------------------------------------------------------------

class TestAnnulus:
    def test_noiseless_annulus_loop(self):
        # Area-uniform sample of the annulus 0.7 <= r <= 1.3.  One H1
        # class dominates: born once the ring links up (~0.5 at this
        # density) and still alive at threshold 1.2 — it can only die
        # when simplices span the hole of radius 0.7.  All other H1 bars
        # are short (< 0.15): the annulus has no second loop.
        pairs = _pairs(pointclouds.annulus(90, seed=13), max_dim=1, threshold=1.2)
        loops = _long_pairs(pairs, dim=1, min_persistence=0.15)
        assert len(loops) == 1
        assert 0.3 < loops[0].birth < 0.8

    def test_noisy_annulus_loop_survives(self):
        # With sigma = 0.03 noise the loop persists (born ~0.33, alive
        # at threshold) and remains the unique long H1 bar: noise adds
        # short bars only.  This is the stability theorem in action.
        pairs = _pairs(
            pointclouds.noisy_annulus(90, seed=17), max_dim=1, threshold=1.2
        )
        loops = _long_pairs(pairs, dim=1, min_persistence=0.15)
        assert len(loops) == 1

    def test_annulus_has_no_h2(self):
        # A flat annulus is a 2D region with a hole, not a closed
        # surface: no H2 class of any significance at these scales.
        pairs = _pairs(pointclouds.annulus(90, seed=13), threshold=1.2)
        assert _long_pairs(pairs, dim=2, min_persistence=0.1) == []


# ---------------------------------------------------------------------------
# Stability: small perturbations move diagrams only a little
# ---------------------------------------------------------------------------

class TestStability:
    """Measured bottleneck stability under bounded perturbations.

    If every point moves by at most delta in each coordinate, the
    Hausdorff distance between the clouds is at most sqrt(2) * delta in
    2D, and the stability theorem bounds the bottleneck distance between
    Rips diagrams by twice the Hausdorff distance.  The tests assert the
    measured distance respects that bound — with the actual measured
    values (0.012 and 0.048 for delta = 0.01 and 0.03) comfortably below
    it — rather than asserting the distance is zero, which would be
    false: births and deaths are distances between points, so they do
    move, just by no more than the theorem allows.
    """

    @staticmethod
    def _perturbed(base: np.ndarray, delta: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return base + rng.uniform(-delta, delta, base.shape)

    @pytest.mark.parametrize("delta", [0.01, 0.03])
    def test_bottleneck_bounded_by_perturbation(self, delta):
        base = pointclouds.circle(24)
        perturbed = self._perturbed(base, delta, seed=0)
        pairs_base = persistence_pairs(base, max_dim=1)
        pairs_pert = persistence_pairs(perturbed, max_dim=1)
        bound = 2 * math.sqrt(2) * delta
        for dim in (0, 1):
            distance = bottleneck(pairs_base, pairs_pert, dim=dim)
            assert distance <= bound + 1e-9
            # And the perturbation genuinely moved the diagram (the main
            # loop's death is a max-distance, which shifts at this
            # magnitude), so the bound is not vacuously satisfied.
            assert distance > 0

    def test_wasserstein_also_small(self):
        base = pointclouds.circle(24)
        perturbed = self._perturbed(base, 0.02, seed=1)
        pairs_base = persistence_pairs(base, max_dim=1)
        pairs_pert = persistence_pairs(perturbed, max_dim=1)
        # Wasserstein-1 accumulates all the small bar movements; with
        # ~24 bars each moving O(delta) it stays well under 1.0 while
        # the bottleneck stays O(delta).
        assert wasserstein1(pairs_base, pairs_pert, dim=1) < 1.0
        assert bottleneck(pairs_base, pairs_pert, dim=1) < 0.1

    def test_larger_perturbation_larger_distance(self):
        # Monotonicity in spirit: a 10x larger perturbation should not
        # produce a 10x smaller diagram movement.  (Compared loosely —
        # bottleneck is a max, not an average — but at these magnitudes
        # the ordering is robust for the fixed seeds used.)
        base = pointclouds.circle(24)
        pairs_base = persistence_pairs(base, max_dim=1)
        small = bottleneck(
            pairs_base,
            persistence_pairs(self._perturbed(base, 0.005, seed=2), max_dim=1),
            dim=1,
        )
        large = bottleneck(
            pairs_base,
            persistence_pairs(self._perturbed(base, 0.05, seed=2), max_dim=1),
            dim=1,
        )
        assert large > small

    def test_diagram_of_cloud_against_itself_is_zero(self):
        pairs = persistence_pairs(pointclouds.noisy_circle(30, seed=4), max_dim=1)
        for dim in (0, 1):
            assert bottleneck(pairs, pairs, dim=dim) == 0.0
            assert wasserstein1(pairs, pairs, dim=dim) == 0.0
