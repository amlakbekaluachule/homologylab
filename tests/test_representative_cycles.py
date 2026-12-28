"""Representative cycle extraction.

Algebraic checks: the returned chain is a genuine cycle (boundary 0
over GF(2)), contains the pair's creator simplex, and is NOT a
boundary in the complex just before the destroyer enters (for finite
pairs) or in the whole filtration (for essential pairs) -- so it
really represents the paired class.  Geometric checks: on a circle
and on an annulus the H1 representative is a single loop of edges.
"""

import math
from collections import Counter

import numpy as np
import pytest

from homologylab import Filtration, SimplicialComplex, longest_lived, pointclouds
from homologylab.complex import boundary_faces
from homologylab.filtration import representative_cycle, rips_filtration
from homologylab.gf2 import columns_to_bitsets, rank_gf2


def boundary_of(chain):
    """GF(2) boundary of a chain, as a set of simplices."""
    out = set()
    for simplex in chain:
        for face in boundary_faces(simplex):
            out ^= {face}
    return out


def is_boundary(chain, complex_: SimplicialComplex, dim: int) -> bool:
    """True iff ``chain`` (a dim-chain) is a boundary in ``complex_``,
    decided by GF(2) rank: chain in column space of d_{dim+1} iff
    rank does not grow when the chain is appended as a column."""
    assert dim >= 1
    rows = complex_.simplices(dim)
    row_index = {s: i for i, s in enumerate(rows)}
    columns = columns_to_bitsets(complex_.boundary_matrix(dim + 1))
    chain_bits = 0
    for simplex in chain:
        if simplex not in row_index:
            return False  # not even a chain of this complex
        chain_bits |= 1 << row_index[simplex]
    return rank_gf2(columns + [chain_bits]) == rank_gf2(columns)


def complex_before(filtration: Filtration, simplex) -> SimplicialComplex:
    """Subcomplex of simplices entering strictly before ``simplex``."""
    entries = filtration.entries
    stop = next(i for i, (s, _) in enumerate(entries) if s == simplex)
    return SimplicialComplex([s for s, _ in entries[:stop]])


def check_pair(filtration, pair, cycle):
    assert pair.creator in cycle
    assert all(len(s) == pair.dim + 1 for s in cycle)
    if pair.dim == 0:
        assert cycle == (pair.creator,)
        return
    assert boundary_of(cycle) == set(), "representative must be a cycle"
    if pair.is_essential:
        whole = SimplicialComplex(filtration.simplices)
        assert not is_boundary(cycle, whole, pair.dim), (
            "essential representative must not be a boundary")
    else:
        before = complex_before(filtration, pair.destroyer)
        assert not is_boundary(cycle, before, pair.dim), (
            "representative must not already be a boundary before death")
        at_death = filtration.complex_at(pair.death)
        assert is_boundary(cycle, at_death, pair.dim), (
            "representative must become a boundary once the destroyer enters")


def test_hand_computed_triangle_cycle():
    filtration = Filtration([
        ((0,), 0.0), ((1,), 0.0), ((2,), 0.0),
        ((0, 1), 1.0), ((1, 2), 2.0), ((0, 2), 3.0),
        ((0, 1, 2), 5.0),
    ])
    pair = [p for p in filtration.persistence() if p.dim == 1][0]
    cycle = representative_cycle(filtration, pair)
    assert set(cycle) == {(0, 1), (1, 2), (0, 2)}
    check_pair(filtration, pair, cycle)


def test_cycles_on_random_small_filtrations():
    rng = np.random.default_rng(7)
    for _ in range(8):
        n = int(rng.integers(5, 9))
        pts = rng.normal(0, 1, (n, 2))
        filtration = rips_filtration(pts, max_dim=2, threshold=1.4)
        with_cycles = filtration.persistence_with_representatives()
        # Same pairs as the (clearing-optimised) plain computation.
        assert [p for p, _ in with_cycles] == filtration.persistence()
        for pair, cycle in with_cycles:
            check_pair(filtration, pair, cycle)


def test_unknown_pair_raises():
    filtration = rips_filtration(pointclouds.circle(8), max_dim=1)
    pair = filtration.persistence()[0]
    bogus = type(pair)(pair.dim, pair.birth, pair.death, (999,), pair.destroyer)
    with pytest.raises(ValueError):
        representative_cycle(filtration, bogus)


def _assert_single_loop(cycle):
    degrees = Counter()
    for edge in cycle:
        assert len(edge) == 2
        for v in edge:
            degrees[v] += 1
    assert set(degrees.values()) == {2}, "every vertex has degree 2"
    assert len(cycle) == len(degrees), "edges == vertices: one loop"
    # Connected: walk the loop.
    adjacency = {}
    for a, b in cycle:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    seen, stack = set(), [cycle[0][0]]
    while stack:
        v = stack.pop()
        if v not in seen:
            seen.add(v)
            stack.extend(adjacency[v])
    assert seen == set(degrees), "the loop is a single connected cycle"


def test_circle_h1_representative_is_the_ring():
    filtration = rips_filtration(pointclouds.circle(20), max_dim=1)
    loop = longest_lived(filtration.persistence(), dim=1)[0]
    cycle = representative_cycle(filtration, loop)
    _assert_single_loop(cycle)
    assert len(cycle) == 20  # the full ring of neighbouring edges


def test_annulus_h1_representative_is_a_single_loop():
    filtration = rips_filtration(
        pointclouds.annulus(40, seed=13), max_dim=1, threshold=1.0)
    loop = longest_lived(filtration.persistence(), dim=1)[0]
    cycle = representative_cycle(filtration, loop)
    _assert_single_loop(cycle)
    check_pair(filtration, loop, cycle)
