"""Vineyards: tracking persistence points along a path of clouds.

A *vineyard* (Cohen-Steiner, Edelsbrunner & Morozov, 2006) is what
happens to a persistence diagram when the underlying point cloud
moves continuously: each diagram point traces a curve (a *vine*),
and the stability theorem says the vines move at most as fast as the
points do.  This module is a deliberately small version -- *vineyard
-lite*:

* the input is a finite list of clouds (the steps of the path), all
  with the same number of points in the same ambient dimension;
* each step's Rips diagram is computed independently;
* consecutive diagrams are matched optimally, per dimension, by the
  Hungarian algorithm on the same diagonal-augmented L-infinity cost
  matrix used by :mod:`homologylab.diagram` (points may match to the
  diagonal, which ends a trajectory, or from it, which starts one);
* chaining the matchings gives trajectories, and every start or end
  of a trajectory after step 0 is reported as a birth / death event.

Essential (infinite-death) points are matched separately, in birth
order, since they cannot enter a finite cost matrix; an excess
essential point on either side is a death / birth event.  Points
with persistence at most ``min_persistence`` can be excluded from
tracking (they are diagonal noise; the full unfiltered diagrams are
kept on the result regardless).

What this is not: a true vineyard updates the *filtration* under
transpositions of the moving points and can follow a point through
events where the optimal matching is ambiguous.  Here trajectories
are defined by greedy chaining of independent optimal matchings,
which can swap identities when two points cross.  On the seeded
test configuration (one point of a 16-gon moved radially outward in
steps of 0.04) the loop's trajectory is alive at every step and its
largest single-step move is 0.027 -- below the 0.04 the point itself
moved, as stability promises.  That is a measurement on that path,
not a guarantee for arbitrary ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from collections.abc import Sequence

import numpy as np

from .diagram import _augmented_cost_matrix
from .filtration import PersistencePair, persistence_pairs

__all__ = [
    "Trajectory",
    "Vineyard",
    "VineyardEvent",
    "vineyard",
]

Point = tuple[float, float]


@dataclass
class Trajectory:
    """One tracked diagram point along the path.

    ``steps`` are consecutive step indices and ``points`` the
    (birth, death) values at those steps; deaths may be ``math.inf``
    for essential trajectories.
    """

    dim: int
    steps: list[int]
    points: list[Point]

    @property
    def first_step(self) -> int:
        return self.steps[0]

    @property
    def last_step(self) -> int:
        return self.steps[-1]

    def point_at(self, step: int) -> Point | None:
        """The point at ``step``, or None if not alive then."""
        if self.first_step <= step <= self.last_step:
            return self.points[step - self.first_step]
        return None

    def max_step_change(self) -> float:
        """Largest L-infinity move between consecutive steps.

        For essential points (infinite death on both sides) only the
        birth movement counts.  A single-step trajectory has change
        0.  This is the trajectory-level continuity report: stability
        bounds it by the largest movement of any cloud point between
        the same two steps.
        """
        worst = 0.0
        for (b0, d0), (b1, d1) in zip(self.points, self.points[1:]):
            if math.isinf(d0) and math.isinf(d1):
                change = abs(b1 - b0)
            else:
                change = max(abs(b1 - b0), abs(d1 - d0))
            worst = max(worst, change)
        return worst


@dataclass(frozen=True)
class VineyardEvent:
    """A trajectory birth or death.

    ``step`` is the first step at which the trajectory is alive
    (birth) or absent (death); ``point`` is the point born, or the
    last point of the trajectory that died.
    """

    step: int
    kind: str  # "birth" or "death"
    dim: int
    point: Point


@dataclass
class Vineyard:
    """The result of tracking diagrams along a path of clouds."""

    diagrams: list[list[PersistencePair]]
    trajectories: list[Trajectory]
    events: list[VineyardEvent]
    n_steps: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_steps = len(self.diagrams)

    def trajectories_in_dim(self, dim: int) -> list[Trajectory]:
        return [t for t in self.trajectories if t.dim == dim]

    def longest_trajectory(self, dim: int) -> Trajectory | None:
        """The dominant trajectory in a dimension: longest step
        span, ties broken by largest persistence seen along it."""
        candidates = self.trajectories_in_dim(dim)
        if not candidates:
            return None

        def key(traj: Trajectory) -> tuple[int, float]:
            span = traj.last_step - traj.first_step
            persistence = max(
                (d - b) if not math.isinf(d) else math.inf
                for b, d in traj.points)
            return (span, persistence)

        return max(candidates, key=key)

    def max_step_change(self, dim: int | None = None) -> float:
        """Largest single-step move over all trajectories (or one
        dimension's).  The vineyard-level continuity report."""
        worst = 0.0
        for traj in self.trajectories:
            if dim is None or traj.dim == dim:
                worst = max(worst, traj.max_step_change())
        return worst


def _hungarian_assignment(cost: list[list[float]]) -> list[int]:
    """Optimal assignment for a square cost matrix: row -> column.

    The potentials form of the Hungarian algorithm, as in
    :func:`homologylab.diagram._hungarian`, but returning the
    assignment itself instead of its cost.
    """
    n = len(cost)
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = -1
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    assignment = [-1] * n
    for j in range(1, n + 1):
        if p[j]:
            assignment[p[j] - 1] = j - 1
    return assignment


def _match_step(
    prev: list[Point], next_: list[Point]
) -> tuple[dict[int, int], set[int], set[int]]:
    """Optimal matching between two steps' points in one dimension.

    Returns ``(matched, died, born)``: ``matched`` maps a prev index
    to a next index, ``died`` holds prev indices matched to the
    diagonal, ``born`` holds next indices matched from the diagonal.
    Essential points are paired in birth order separately from the
    Hungarian matching of the finite points.
    """
    matched: dict[int, int] = {}
    died: set[int] = set()
    born: set[int] = set()

    prev_essential = sorted(
        (i for i, pt in enumerate(prev) if math.isinf(pt[1])),
        key=lambda i: prev[i][0])
    next_essential = sorted(
        (j for j, pt in enumerate(next_) if math.isinf(pt[1])),
        key=lambda j: next_[j][0])
    for i, j in zip(prev_essential, next_essential):
        matched[i] = j
    died.update(prev_essential[len(next_essential):])
    born.update(next_essential[len(prev_essential):])

    prev_finite = [i for i, pt in enumerate(prev) if not math.isinf(pt[1])]
    next_finite = [j for j, pt in enumerate(next_) if not math.isinf(pt[1])]
    if prev_finite or next_finite:
        a = [prev[i] for i in prev_finite]
        b = [next_[j] for j in next_finite]
        assignment = _hungarian_assignment(_augmented_cost_matrix(a, b))
        for row, col in enumerate(assignment):
            if row < len(a):
                if col < len(b):
                    matched[prev_finite[row]] = next_finite[col]
                else:
                    died.add(prev_finite[row])
            elif col < len(b):
                born.add(next_finite[col])
    return matched, died, born


def vineyard(
    clouds: Sequence[np.ndarray],
    max_dim: int = 1,
    threshold: float = math.inf,
    min_persistence: float = 0.0,
) -> Vineyard:
    """Track Rips persistence along a path of point clouds.

    ``clouds`` is a sequence of (n, d) arrays, all of the same shape
    (points correspond by index across steps -- that correspondence
    is the path).  Each step's persistence is computed with
    :func:`homologylab.filtration.persistence_pairs`; consecutive
    diagrams are then matched per dimension as described in the
    module docstring.  Only points with persistence strictly greater
    than ``min_persistence`` are tracked (essential points always
    are), so with the default ``min_persistence=0`` the diagonal
    points -- zero-persistence pairs, which carry no feature -- are
    not tracked.  The returned ``diagrams`` are the full, unfiltered
    pair lists regardless.
    """
    if max_dim < 0:
        raise ValueError(f"max_dim must be >= 0, got {max_dim!r}")
    min_persistence = float(min_persistence)
    if math.isnan(min_persistence) or min_persistence < 0:
        raise ValueError(
            f"min_persistence must be >= 0, got {min_persistence!r}")
    arrays = [np.asarray(c, dtype=float) for c in clouds]
    if not arrays:
        raise ValueError("at least one cloud is required")
    shape = arrays[0].shape
    if len(shape) != 2:
        raise ValueError("each cloud must be an (n, d) array")
    for arr in arrays:
        if arr.shape != shape:
            raise ValueError(
                "all clouds must have the same shape; the path moves "
                "points, it does not add or remove them")

    diagrams = [
        persistence_pairs(arr, max_dim=max_dim, threshold=threshold)
        for arr in arrays
    ]

    def tracked_points(pairs: list[PersistencePair],
                       dim: int) -> list[Point]:
        return [
            (p.birth, p.death)
            for p in pairs
            if p.dim == dim
            and (p.is_essential or p.persistence > min_persistence)
        ]

    trajectories: list[Trajectory] = []
    events: list[VineyardEvent] = []
    dims = range(max_dim + 1)
    # Per dimension: for the current step, the tracked points and the
    # trajectory index each belongs to.
    current: dict[int, tuple[list[Point], list[int]]] = {}
    for dim in dims:
        points = tracked_points(diagrams[0], dim)
        owners = []
        for point in points:
            trajectories.append(Trajectory(dim, [0], [point]))
            owners.append(len(trajectories) - 1)
        current[dim] = (points, owners)

    for step in range(1, len(arrays)):
        for dim in dims:
            prev_points, prev_owners = current[dim]
            next_points = tracked_points(diagrams[step], dim)
            matched, died, born = _match_step(prev_points, next_points)
            next_owners = [-1] * len(next_points)
            for prev_idx, next_idx in matched.items():
                owner = prev_owners[prev_idx]
                trajectories[owner].steps.append(step)
                trajectories[owner].points.append(next_points[next_idx])
                next_owners[next_idx] = owner
            for prev_idx in sorted(died):
                # The trajectory simply stops growing; the event
                # records its last point and the first absent step.
                events.append(VineyardEvent(
                    step=step, kind="death", dim=dim,
                    point=prev_points[prev_idx]))
            for next_idx in sorted(born):
                trajectories.append(
                    Trajectory(dim, [step], [next_points[next_idx]]))
                next_owners[next_idx] = len(trajectories) - 1
                events.append(VineyardEvent(
                    step=step, kind="birth", dim=dim,
                    point=next_points[next_idx]))
            current[dim] = (next_points, next_owners)

    events.sort(key=lambda e: (e.step, e.dim, e.kind))
    return Vineyard(diagrams=diagrams, trajectories=trajectories,
                    events=events)
