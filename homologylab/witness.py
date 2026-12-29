"""Witness complexes: landmark subsampling for large point clouds.

The Vietoris-Rips filtration of an n-point cloud grows cliques over all
n points, which is hopeless for large n.  The *witness complex*
(de Silva & Carlsson, *Topological estimation using the witness
complex*, 2004) instead picks a small subset L of *landmarks* and lets
every point of the cloud act as a *witness*: a simplex of landmarks is
only allowed into the complex if some actual data point sits close to
all of its vertices.  The complex lives on |L| vertices, so it stays
small, while the witnesses keep it honest about the geometry of the
full cloud.

Construction used here
----------------------
For a simplex ``sigma`` of two or more landmarks, its filtration value
is

    value(sigma) = min over witnesses w of max_{v in sigma} d(w, v),

and vertices enter at 0.  In words: ``sigma`` enters at the smallest
radius at which some data point is simultaneously within that radius
of every vertex of ``sigma``.  This is a valid filtration (the value
is monotone under taking faces, since a minimum of a pointwise-smaller
quantity is smaller) and it is *interleaved* with the Rips filtration
on the landmarks: because every landmark is itself a witness,

    diam(sigma) / 2 <= value(sigma) <= diam(sigma),

(the upper bound by taking ``w`` to be a vertex of ``sigma``, the
lower bound from the diameter pair and the triangle inequality), so

    Rips_L(t) subset Witness(t) subset Rips_L(2t)

for every t.  The witness diagram is therefore an *approximation* of
the landmark Rips diagram, not a copy of it.  How good the
approximation is on concrete seeded clouds is measured, not asserted:
the test suite checks the bottleneck distance against the full Rips
diagram of the whole cloud and states the tolerances it verifies
(H0 agrees exactly on the all-landmark circle configurations tested;
H1 agrees to bottleneck <= 0.45 there, with the loop's death
systematically *early* -- a witness sitting inside the loop sees four
landmarks around it sooner than Rips fills the loop across).  Treat
those numbers as empirical tolerances for the tested configurations,
not as a theorem about arbitrary clouds.

Landmark selection is greedy *maxmin* (farthest-point) sampling,
which spreads landmarks over the cloud with a covering radius that
decreases as landmarks are added.

Scope: filtration values are computed by growing cliques over the
landmark threshold graph, exactly as in :mod:`homologylab.filtration`,
so the landmark count -- not the cloud size -- drives the cost.  The
witness-by-landmark distance matrix is dense (n x |L|), which is the
honest price of the construction.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from .filtration import Filtration, PersistencePair, pairwise_distances

__all__ = [
    "maxmin_landmarks",
    "witness_filtration",
    "witness_persistence",
]


def maxmin_landmarks(
    points: np.ndarray,
    n_landmarks: int,
    seed: int = 0,
) -> list[int]:
    """Greedy farthest-point (maxmin) landmark indices.

    Starts from a seeded random point, then repeatedly adds the point
    whose distance to the nearest already-chosen landmark is largest
    (ties broken by lowest index).  The result is deterministic given
    ``seed``.  ``n_landmarks`` must satisfy ``1 <= n_landmarks <= n``.
    """
    points = np.asarray(points, dtype=float)
    distances = pairwise_distances(points)  # also validates finiteness
    n = distances.shape[0]
    if isinstance(n_landmarks, bool) or int(n_landmarks) != n_landmarks:
        raise ValueError(f"n_landmarks must be an integer, got {n_landmarks!r}")
    n_landmarks = int(n_landmarks)
    if not 1 <= n_landmarks <= n:
        raise ValueError(
            f"n_landmarks must satisfy 1 <= n_landmarks <= {n}, "
            f"got {n_landmarks}")
    rng = np.random.default_rng(seed)
    first = int(rng.integers(n))
    chosen = [first]
    nearest = distances[:, first].copy()
    nearest[first] = -math.inf  # never re-pick the start
    for _ in range(n_landmarks - 1):
        nxt = int(np.argmax(nearest))
        chosen.append(nxt)
        nearest = np.minimum(nearest, distances[:, nxt])
        nearest[nxt] = -math.inf
    return chosen


def _validate_landmarks(landmarks, n: int) -> list[int]:
    cleaned: list[int] = []
    seen: set[int] = set()
    for raw in landmarks:
        if isinstance(raw, bool) or int(raw) != raw:
            raise ValueError(f"landmark indices must be integers, got {raw!r}")
        idx = int(raw)
        if not 0 <= idx < n:
            raise ValueError(f"landmark index {idx} out of range for {n} points")
        if idx in seen:
            raise ValueError(f"duplicate landmark index {idx}")
        seen.add(idx)
        cleaned.append(idx)
    if not cleaned:
        raise ValueError("at least one landmark is required")
    return cleaned


def witness_filtration(
    points: np.ndarray,
    landmarks,
    max_dim: int = 1,
    threshold: float = math.inf,
) -> Filtration:
    """Witness filtration on ``landmarks`` of a point cloud.

    ``landmarks`` is a sequence of distinct indices into ``points``;
    every point of the cloud (landmarks included) acts as a witness.
    Simplices in the returned filtration are indexed by *landmark
    position* (0..len(landmarks)-1), not by point index.  A simplex of
    size >= 2 enters at ``min_w max_{v in sigma} d(w, v)`` (see the
    module docstring); vertices enter at 0.  Simplices up to dimension
    ``max_dim + 1`` with value at most ``threshold`` are included, as
    in :func:`homologylab.filtration.rips_filtration`.
    """
    if max_dim < 0:
        raise ValueError(f"max_dim must be >= 0, got {max_dim!r}")
    threshold = float(threshold)
    if math.isnan(threshold) or threshold < 0:
        raise ValueError(f"threshold must be >= 0 or inf, got {threshold!r}")
    points = np.asarray(points, dtype=float)
    distances = pairwise_distances(points)  # validates shape/finiteness
    n = distances.shape[0]
    landmark_idx = _validate_landmarks(landmarks, n)
    m = len(landmark_idx)
    # Witness-by-landmark distances: rows are cloud points, columns are
    # landmarks in the order given.
    witness_dist = distances[:, landmark_idx]

    def simplex_value(sigma: tuple[int, ...]) -> float:
        return float(witness_dist[:, list(sigma)].max(axis=1).min())

    entries: list[tuple[tuple[int, ...], float]] = [
        ((i,), 0.0) for i in range(m)
    ]
    simplex_dim_limit = max_dim + 1
    if simplex_dim_limit < 1 or m < 2:
        return Filtration(entries)

    # Threshold graph on landmarks: an edge can only appear if its
    # witness value is within threshold; higher cliques are grown from
    # it, and their values are computed directly (a clique's value is
    # >= the max of its edge values, so the graph bound is safe).
    adjacency: list[set[int]] = [set() for _ in range(m)]
    for i, j in combinations(range(m), 2):
        value = simplex_value((i, j))
        if value <= threshold:
            adjacency[i].add(j)
            adjacency[j].add(i)
            entries.append(((i, j), value))

    def grow(clique: tuple[int, ...], candidates: set[int]) -> None:
        if len(clique) - 1 >= simplex_dim_limit:
            return
        for v in sorted(candidates):
            if v <= clique[-1]:
                continue
            new_clique = clique + (v,)
            value = simplex_value(new_clique)
            if value > threshold:
                # Values grow under inclusion, so no super-clique of
                # this clique can come back under the threshold.
                continue
            entries.append((new_clique, value))
            grow(new_clique, candidates & adjacency[v])

    if simplex_dim_limit >= 2:
        for i in range(m):
            grow((i,), {j for j in adjacency[i] if j > i})
    return Filtration(entries)


def witness_persistence(
    points: np.ndarray,
    landmarks=None,
    n_landmarks: int | None = None,
    max_dim: int = 1,
    threshold: float = math.inf,
    seed: int = 0,
) -> list[PersistencePair]:
    """Witness-complex persistence pairs of a point cloud.

    Landmarks are either given explicitly (``landmarks``, a sequence
    of point indices) or chosen by :func:`maxmin_landmarks` with
    ``n_landmarks`` (and ``seed``).  Exactly one of the two must be
    supplied.  Returns pairs in dimensions <= ``max_dim``, mirroring
    :func:`homologylab.filtration.persistence_pairs`.
    """
    if (landmarks is None) == (n_landmarks is None):
        raise ValueError(
            "supply exactly one of landmarks= or n_landmarks=")
    if landmarks is None:
        landmarks = maxmin_landmarks(points, n_landmarks, seed=seed)
    filtration = witness_filtration(
        points, landmarks, max_dim=max_dim, threshold=threshold)
    return [p for p in filtration.persistence() if p.dim <= max_dim]
