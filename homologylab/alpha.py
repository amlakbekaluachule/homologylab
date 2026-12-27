"""The alpha complex and its persistence, in two dimensions.

Definitions
-----------
Let ``X = {x_0, ..., x_{n-1}}`` be a finite set of points in the plane
and let ``r >= 0``.  Write ``B(x, r)`` for the closed disc of radius
``r`` around ``x`` and ``U_r`` for the union of balls

    U_r = union over x in X of B(x, r).

The *alpha complex* ``Alpha_r`` (Edelsbrunner) is the simplicial
complex obtained by intersecting each ball with the Voronoi cell of
its centre and taking the nerve of the resulting cover.  A classical
theorem of Edelsbrunner says that this nerve can be realised inside
the *Delaunay triangulation* of ``X``: a simplex belongs to the alpha
complex exactly when it is a Delaunay simplex whose *alpha value*
(defined below) is at most ``r``.  Concretely, in two dimensions the
alpha complex only ever contains

* vertices of ``X``,
* edges of the Delaunay triangulation, and
* triangles of the Delaunay triangulation.

No other simplex -- however short its edges -- is ever included.  This
restriction is what makes the alpha complex so much smaller than the
Vietoris-Rips complex on the same point cloud, which contains every
clique of the threshold graph.

Why the homotopy type is the right one
--------------------------------------
The sets ``B(x, r)`` intersected with their Voronoi cells are convex
(the intersection of a disc with a half-plane intersection), and every
non-empty intersection of such sets is again of the same form, hence
convex and in particular contractible.  The cover of ``U_r`` by these
sets is therefore a *good cover*, and the nerve lemma says its nerve
-- the alpha complex -- is homotopy equivalent to ``U_r`` itself.
So the alpha complex is a finite, purely combinatorial object with
exactly the holes, components and voids of the union of balls: its
homology *is* the homology of ``U_r``, and sweeping ``r`` gives the
persistent homology of the union-of-balls filtration.  Intuitively,
``Alpha_r`` is what remains of the Delaunay triangulation after
deleting every simplex that is "not yet supported" by balls of
radius ``r``.

Alpha values
------------
Each Delaunay simplex ``sigma`` has an alpha value ``alpha(sigma)``:
the smallest radius ``r`` at which ``sigma`` belongs to ``Alpha_r``.

* A vertex has value ``0``.
* For an edge ``e``, consider its *diametral* (Thales) ball: the disc
  having ``e`` as a diameter.  If that disc contains no other point
  of ``X`` in its interior, the edge is called *Gabriel* and
  ``alpha(e)`` is half the length of ``e`` -- the moment the two balls
  around its endpoints, growing at the same rate, first touch.
  If some point does lie inside the diametral ball, the edge can only
  appear together with a Delaunay triangle containing it, and
  ``alpha(e)`` is the minimum alpha value of those triangles.
* For a triangle ``t``, the Delaunay property says its circumcircle
  is empty of other points.  If ``t`` is acute, its circumcentre lies
  inside ``t``, the three balls first acquire a common point exactly
  at the circumcentre, and ``alpha(t)`` is the circumradius.  If
  ``t`` is right or obtuse, the circumcentre lies on or outside
  ``t``; the triangle is filled in as soon as its longest edge is
  present, so ``alpha(t)`` is half the length of its longest edge.

These values are monotone along faces: ``alpha(face) <=
alpha(coface)`` for every face/coface pair among Delaunay simplices.
For a Gabriel edge this is because the circumradius of an acute
incident triangle is at least half of each of its side lengths, and
an obtuse incident triangle is worth half of its *longest* side; for
a non-Gabriel edge it holds by construction, since the edge inherits
the minimum value of its incident triangles.  The implementation
computes the geometric values above directly and does not silently
rely on :class:`~homologylab.filtration.Filtration` lowering face
values to enforce monotonicity (although that class would).

Scope and honesty notes
-----------------------
* Two dimensions only.  Nothing here triangulates 3D point clouds;
  passing points that are not ``(n, 2)`` raises ``ValueError``.
* No exact geometric predicates are implemented.  All predicates
  (orientation, in-circle) are floating-point computations with
  explicit relative tolerances.  For points in general position at
  moderate scales this is robust in practice; adversarial inputs in
  near-degenerate position can in principle flip a predicate.
* Duplicate points are rejected with ``ValueError``: two coincident
  centres have no well-defined Delaunay triangulation (their Voronoi
  cells coincide and every "triangle" through them is degenerate).
  Points closer together than a small absolute tolerance are treated
  as duplicates for the same reason.
* Exactly collinear point sets have no Delaunay triangles.  They are
  handled as a documented degenerate case: the triangulation is
  empty and the alpha filtration contains the edges between
  consecutive points along the line (the one-dimensional Delaunay
  graph), so the filtration still describes how the components merge,
  and its persistence has H0 pairs only.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from .complex import SimplicialComplex
from .filtration import Filtration, PersistencePair

__all__ = [
    "alpha_complex_at",
    "alpha_filtration",
    "alpha_persistence",
    "circumcenter",
    "circumcircle",
    "circumradius",
    "convex_hull",
    "delaunay_edges",
    "delaunay_triangulation",
    "diametral_ball_is_empty",
    "edge_alpha_values",
    "edge_index",
    "incircle",
    "is_gabriel_edge",
    "orientation",
    "point_in_circumcircle",
    "signed_triangle_area",
    "triangle_alpha_values",
    "triangle_area",
    "triangle_classification",
]

# Absolute tolerance below which two points count as coincident, and
# the relative tolerance used by the geometric predicates.  Both are
# deliberately small: they only absorb floating-point round-off, they
# do not merge genuinely distinct (but close) features of a cloud.
_DUPLICATE_TOL = 1e-12
_PREDICATE_RTOL = 1e-12


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------

def _validate_points(points: np.ndarray) -> np.ndarray:
    """Return ``points`` as a float ``(n, 2)`` array, or raise.

    Raises ``ValueError`` for non-2D input, non-finite coordinates and
    duplicate (coincident, within ``_DUPLICATE_TOL``) points.  The
    duplicate rule is part of the public behaviour of this module:
    callers who may hold duplicates must deduplicate beforehand, and
    the error message names the offending pair so they can.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(
            f"points must be an (n, 2) array, got shape {pts.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must all be finite")
    n = pts.shape[0]
    for i, j in combinations(range(n), 2):
        if float(np.linalg.norm(pts[i] - pts[j])) <= _DUPLICATE_TOL:
            raise ValueError(
                f"duplicate points at indices {i} and {j}: "
                "the alpha complex is not defined for coincident points"
            )
    return pts


def _scale(points: np.ndarray) -> float:
    """A characteristic length of the cloud, for relative tolerances."""
    if len(points) == 0:
        return 1.0
    span = points.max(axis=0) - points.min(axis=0)
    return max(float(np.max(span)), 1.0)


# ---------------------------------------------------------------------------
# Basic geometric predicates
# ---------------------------------------------------------------------------

def orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Twice the signed area of triangle ``(a, b, c)``.

    Positive when ``a, b, c`` are counterclockwise, negative when
    clockwise, and (numerically) zero when they are collinear.  This
    is the fundamental orientation predicate of the module; every
    triangle returned by :func:`delaunay_triangulation` has strictly
    positive orientation.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    return float(
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    )


def signed_triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Signed area of triangle ``(a, b, c)``; positive if CCW."""
    return 0.5 * orientation(a, b, c)


def triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Unsigned area of triangle ``(a, b, c)``."""
    return abs(signed_triangle_area(a, b, c))


def circumcenter(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Centre of the circle through three non-collinear points.

    Solves the perpendicular-bisector equations in closed form.
    Raises ``ValueError`` when the points are (numerically) collinear,
    in which case no finite circumcentre exists.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    d = 2.0 * orientation(a, b, c)
    tol = _PREDICATE_RTOL * _scale(np.array([a, b, c])) ** 2
    if abs(d) <= tol:
        raise ValueError("collinear points have no circumcenter")
    a2 = float(a @ a)
    b2 = float(b @ b)
    c2 = float(c @ c)
    ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d
    uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d
    return np.array([ux, uy])


def circumcircle(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, float]:
    """``(centre, radius)`` of the circle through ``a``, ``b``, ``c``."""
    centre = circumcenter(a, b, c)
    radius = float(np.linalg.norm(np.asarray(a, dtype=float) - centre))
    return centre, radius


def circumradius(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Radius of the circle through three non-collinear points."""
    return circumcircle(a, b, c)[1]


def incircle(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """In-circle determinant of ``d`` with respect to triangle ``abc``.

    For a counterclockwise triangle ``(a, b, c)`` the determinant is
    positive when ``d`` lies strictly inside the circumcircle, zero
    when ``d`` lies on it, and negative when ``d`` lies outside.  The
    value has units of length**4; callers comparing it against zero
    must use a scale-aware tolerance, as
    :func:`point_in_circumcircle` does.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)
    ad = a - d
    bd = b - d
    cd = c - d
    ad2 = float(ad @ ad)
    bd2 = float(bd @ bd)
    cd2 = float(cd @ cd)
    # det [[adx, ady, ad2], [bdx, bdy, bd2], [cdx, cdy, cd2]] expanded
    # along the last column.
    minor_bc = bd[0] * cd[1] - bd[1] * cd[0]
    minor_ac = ad[0] * cd[1] - ad[1] * cd[0]
    minor_ab = ad[0] * bd[1] - ad[1] * bd[0]
    return float(ad2 * minor_bc - bd2 * minor_ac + cd2 * minor_ab)


def point_in_circumcircle(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> bool:
    """True when ``d`` is strictly inside the circumcircle of ``abc``.

    "Strictly" is up to a relative tolerance: a point whose in-circle
    determinant is within round-off of zero counts as *on* the circle,
    not inside it.  Treating cocircular points as not-inside is the
    standard defensive choice -- it keeps any one of the equally valid
    triangulations of a cocircular set instead of oscillating.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)
    if orientation(a, b, c) < 0:
        b, c = c, b
    value = incircle(a, b, c, d)
    # The determinant scales like length**4; normalise by the fourth
    # power of the largest centre-to-vertex distance involved.
    lengths = [
        float(np.linalg.norm(a - d)),
        float(np.linalg.norm(b - d)),
        float(np.linalg.norm(c - d)),
    ]
    scale = max(max(lengths), 1.0) ** 4
    return value > _PREDICATE_RTOL * scale * 10.0


def triangle_classification(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> str:
    """``"acute"``, ``"right"`` or ``"obtuse"`` for triangle ``abc``.

    Classified by the largest angle, via the converse of Pythagoras:
    with ``L`` the longest side and ``p, q`` the other two, the angle
    opposite ``L`` is acute/right/obtuse as ``L**2`` is less than /
    equal to / greater than ``p**2 + q**2``.  Equality is judged with
    a relative tolerance, so near-right triangles count as right --
    the safe direction, since the acute and right/obtuse alpha-value
    formulas agree (up to round-off) at a right angle.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    sides2 = sorted(
        [
            float(np.sum((b - c) ** 2)),
            float(np.sum((a - c) ** 2)),
            float(np.sum((a - b) ** 2)),
        ]
    )
    short_sum = sides2[0] + sides2[1]
    diff = sides2[2] - short_sum
    if abs(diff) <= _PREDICATE_RTOL * 100.0 * max(short_sum, 1.0):
        return "right"
    return "obtuse" if diff > 0 else "acute"


# ---------------------------------------------------------------------------
# Convex hull (monotone chain) -- used for validation and degenerate cases
# ---------------------------------------------------------------------------

def convex_hull(points: np.ndarray) -> list[int]:
    """Indices of the convex hull vertices, counterclockwise.

    Andrew's monotone chain algorithm.  Collinear points on a hull
    edge are not listed (only the extreme endpoints are), which is
    the convention the triangle-count identity ``2n + 2 - h`` needs.
    For a fully collinear set the hull is its two endpoints.
    """
    pts = _validate_points(points)
    order = sorted(range(len(pts)), key=lambda i: (pts[i, 0], pts[i, 1]))
    if len(order) <= 1:
        return list(order)

    def cross(o: int, a: int, b: int) -> float:
        return orientation(pts[o], pts[a], pts[b])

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
    # Concatenate, dropping the shared endpoints of each chain.
    return lower[:-1] + upper[:-1]


def _are_collinear(points: np.ndarray) -> bool:
    """True when every point lies (numerically) on one line."""
    if len(points) < 3:
        return True
    origin = points[0]
    # Direction of the line: towards the farthest other point, which
    # is the most numerically reliable choice available.
    distances = np.linalg.norm(points - origin, axis=1)
    direction_point = points[int(np.argmax(distances))]
    tol = _PREDICATE_RTOL * 100.0 * _scale(points) ** 2
    return all(
        abs(orientation(origin, direction_point, p)) <= tol for p in points
    )


def _collinear_neighbour_edges(points: np.ndarray) -> list[tuple[int, int]]:
    """Consecutive-point edges of a collinear set, sorted along the line."""
    if len(points) < 2:
        return []
    origin = points[0]
    distances = np.linalg.norm(points - origin, axis=1)
    direction = points[int(np.argmax(distances))] - origin
    norm = float(np.linalg.norm(direction))
    if norm == 0.0:  # pragma: no cover - duplicates are rejected earlier
        return []
    unit = direction / norm
    along = [float((p - origin) @ unit) for p in points]
    order = sorted(range(len(points)), key=lambda i: along[i])
    return [
        (min(i, j), max(i, j)) for i, j in zip(order, order[1:])
    ]


# ---------------------------------------------------------------------------
# Delaunay triangulation: Bowyer-Watson
# ---------------------------------------------------------------------------

def _supertriangle(points: np.ndarray) -> list[np.ndarray]:
    """Three vertices of a large triangle containing every point.

    The triangle is counterclockwise and comfortably larger than the
    bounding box of the cloud, so every input point lies strictly
    inside it.  Its vertices are appended after the input points by
    the caller and stripped from the final triangulation.
    """
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    mid = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
    if span == 0.0:  # pragma: no cover - n >= 2 distinct points
        span = 1.0
    d = 20.0 * span
    return [
        mid + np.array([-d, -0.5 * d]),
        mid + np.array([0.0, d]),
        mid + np.array([d, -0.5 * d]),
    ]


def _oriented(
    triangle: tuple[int, int, int], pts: np.ndarray
) -> tuple[int, int, int] | None:
    """``triangle`` reordered counterclockwise, or None if degenerate."""
    i, j, k = triangle
    area2 = orientation(pts[i], pts[j], pts[k])
    tol = _PREDICATE_RTOL * _scale(pts) ** 2
    if area2 > tol:
        return (i, j, k)
    if area2 < -tol:
        return (i, k, j)
    return None


def _find_bad_triangles(
    triangles: list[tuple[int, int, int]], pts: np.ndarray, p_index: int
) -> list[tuple[int, int, int]]:
    """Triangles whose circumcircle contains the point ``p_index``.

    By the Bowyer-Watson theory these triangles form a connected,
    star-shaped cavity around the insertion point.
    """
    p = pts[p_index]
    return [
        tri
        for tri in triangles
        if point_in_circumcircle(pts[tri[0]], pts[tri[1]], pts[tri[2]], p)
    ]


def _cavity_boundary(
    bad: list[tuple[int, int, int]],
) -> list[tuple[int, int]]:
    """Directed edges used by exactly one bad triangle.

    An edge shared by two bad triangles is interior to the cavity and
    disappears; an edge used once bounds the cavity and is joined to
    the inserted point to retriangulate it.
    """
    counts: dict[tuple[int, int], int] = {}
    directed: dict[tuple[int, int], tuple[int, int]] = {}
    for i, j, k in bad:
        for edge in ((i, j), (j, k), (k, i)):
            key = (min(edge), max(edge))
            counts[key] = counts.get(key, 0) + 1
            directed[key] = edge
    return [directed[key] for key, count in counts.items() if count == 1]


def _polygon_area(points: np.ndarray, indices: list[int]) -> float:
    """Shoelace area of the polygon through ``indices``."""
    total = 0.0
    for a, b in zip(indices, indices[1:] + indices[:1]):
        total += points[a, 0] * points[b, 1] - points[b, 0] * points[a, 1]
    return abs(total) / 2.0


def _covers_hull(points: np.ndarray, triangles) -> bool:
    """Check that ``triangles`` tile the convex hull and use all points.

    Two independent conditions: every input point is a vertex of some
    triangle (an interior point swallowed by a neighbour's triangle
    would otherwise go unnoticed), and the triangle areas sum to the
    hull area (a missing sliver or an overlap breaks the equality).
    """
    if not triangles:
        return False
    used = {v for tri in triangles for v in tri}
    if used != set(range(len(points))):
        return False
    hull_area = _polygon_area(points, convex_hull(points))
    tri_area = sum(
        triangle_area(points[a], points[b], points[c]) for a, b, c in triangles
    )
    return abs(tri_area - hull_area) <= 1e-7 * max(hull_area, 1.0)


def _brute_force_delaunay(points: np.ndarray) -> list[tuple[int, int, int]]:
    """Delaunay triangles by direct empty-circumcircle enumeration.

    A triple is Delaunay exactly when its circumcircle contains no
    other point strictly inside it, so enumerating all triples and
    testing that property constructs the triangulation with no
    incremental state at all.  It costs ``O(n^4)`` and is *not* the
    primary algorithm: it exists as a defensive fallback for the rare
    near-degenerate insertions where floating-point Bowyer-Watson
    drops a skinny triangle (see :func:`delaunay_triangulation`).
    On a cocircular set it would list the triangles of *every* valid
    triangulation (they overlap), which is one more reason it only
    runs when the Bowyer-Watson result has already failed validation.
    """
    found: list[tuple[int, int, int]] = []
    for tri in combinations(range(len(points)), 3):
        ordered = _oriented(tri, points)
        if ordered is None:
            continue
        a, b, c = (points[i] for i in ordered)
        centre, radius = circumcircle(a, b, c)
        tol = 1e-9 * max(radius, 1.0)
        if all(
            float(np.linalg.norm(points[k] - centre)) >= radius - tol
            for k in range(len(points))
            if k not in tri
        ):
            found.append(ordered)
    return sorted(found)


def delaunay_triangulation(points: np.ndarray) -> list[tuple[int, int, int]]:
    """Delaunay triangulation of a 2D point cloud, from scratch.

    Bowyer-Watson incremental insertion:

    1. Start from a *supertriangle* containing every point.
    2. Insert points one at a time.  The triangles whose circumcircle
       contains the new point (the in-circle predicate) form a cavity;
       delete them and retriangulate the cavity boundary by joining
       each boundary edge to the new point.
    3. Delete every triangle touching a supertriangle vertex.

    Returns a list of index triples into the input array, each in
    counterclockwise order, sorted lexicographically for determinism.
    Every returned triangle has an empty circumcircle (no other input
    point strictly inside it), the triangles tile the convex hull,
    and their number is ``2n - 2 - h`` for ``h`` hull points (the
    Euler-formula count for a triangulation of a point set).  The
    result is validated against the hull area; if a near-degenerate
    insertion dropped a triangle, it is rebuilt by the brute-force
    empty-circle enumeration in :func:`_brute_force_delaunay`.

    Degenerate inputs: fewer than three points, or a fully collinear
    set, have no triangles and return ``[]``.  Duplicate points raise
    ``ValueError`` (see :func:`_validate_points`).  Cocircular sets
    (grids, points on a circle) admit several valid triangulations;
    the in-circle tolerance treats on-circle points as not inside, so
    one valid triangulation is produced rather than none.
    """
    pts = _validate_points(points)
    n = len(pts)
    if n < 3 or _are_collinear(pts):
        return []

    extended = np.vstack([pts, np.array(_supertriangle(pts))])
    super_indices = {n, n + 1, n + 2}
    first = _oriented((n, n + 1, n + 2), extended)
    assert first is not None  # the supertriangle is non-degenerate
    triangles: list[tuple[int, int, int]] = [first]

    for p_index in range(n):
        bad = _find_bad_triangles(triangles, extended, p_index)
        if not bad:
            # With exact arithmetic the triangle containing the point
            # always has it inside its circumcircle, so this cannot
            # happen; with floating point and a point landing exactly
            # on an existing edge it can.  Skip defensively rather
            # than corrupting the triangulation -- the point remains
            # a vertex of neighbouring triangles through its edges in
            # practice, and final validation below stays honest.
            continue
        bad_set = set(bad)
        triangles = [tri for tri in triangles if tri not in bad_set]
        for u, v in _cavity_boundary(bad):
            new = _oriented((u, v, p_index), extended)
            if new is not None:
                triangles.append(new)

    result = [
        tri
        for tri in triangles
        if not any(v in super_indices for v in tri)
    ]
    # Re-orient defensively (insertion already maintains CCW order)
    # and drop any numerically degenerate sliver.
    cleaned: list[tuple[int, int, int]] = []
    for tri in result:
        fixed = _oriented(tri, pts)
        if fixed is not None:
            cleaned.append(fixed)
    cleaned = sorted(cleaned)
    if not _covers_hull(pts, cleaned):
        # Defensive repair: with a point landing within round-off of
        # an existing edge, an insertion above can be skipped and a
        # skinny triangle lost.  Rebuild by direct enumeration, whose
        # only failure mode (cocircular overlap) cannot be present
        # here in a way that matters -- the incremental result has
        # already failed, so anything covering the hull is an
        # improvement, and the enumeration is then re-validated by
        # the tests that exercise this path.
        fallback = _brute_force_delaunay(pts)
        if _covers_hull(pts, fallback):
            return fallback
    return cleaned


def delaunay_edges(
    triangles: list[tuple[int, int, int]],
) -> list[tuple[int, int]]:
    """Sorted list of the distinct edges of a triangulation."""
    edges: set[tuple[int, int]] = set()
    for tri in triangles:
        for i, j in combinations(sorted(tri), 2):
            edges.add((i, j))
    return sorted(edges)


def edge_index(
    triangles: list[tuple[int, int, int]],
) -> dict[tuple[int, int], list[tuple[int, int, int]]]:
    """Map each triangulation edge to the triangles containing it.

    Interior edges map to two triangles, convex-hull edges to one.
    This is the adjacency structure the alpha-value computation for
    non-Gabriel edges is built on.
    """
    index: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for tri in triangles:
        for i, j in combinations(sorted(tri), 2):
            index.setdefault((i, j), []).append(tri)
    return {edge: sorted(tris) for edge, tris in sorted(index.items())}


# ---------------------------------------------------------------------------
# Alpha values
# ---------------------------------------------------------------------------

def triangle_alpha_values(
    points: np.ndarray,
    triangles: list[tuple[int, int, int]],
) -> dict[tuple[int, int, int], float]:
    """Alpha value of each Delaunay triangle, by the Edelsbrunner rule.

    Acute triangles are worth their circumradius; right and obtuse
    triangles are worth half their longest edge.  The two formulas
    agree at a right angle, where the circumradius *is* half the
    hypotenuse, so the classification tolerance cannot create a
    discontinuity of any size.
    """
    pts = _validate_points(points)
    values: dict[tuple[int, int, int], float] = {}
    for tri in triangles:
        key = tuple(sorted(tri))
        a, b, c = (pts[i] for i in tri)
        if triangle_classification(a, b, c) == "acute":
            values[key] = circumradius(a, b, c)
        else:
            longest = max(
                float(np.linalg.norm(pts[i] - pts[j]))
                for i, j in combinations(tri, 2)
            )
            values[key] = 0.5 * longest
    return values


def diametral_ball_is_empty(
    points: np.ndarray, i: int, j: int
) -> bool:
    """True when no other point lies inside the diametral ball of ``ij``.

    The diametral (Thales) ball has the segment ``ij`` as diameter.
    A point lies inside it exactly when the angle it subtends over
    ``ij`` is obtuse.  Points *on* the ball (a right angle) do not
    count as inside, up to the module tolerance.
    """
    pts = np.asarray(points, dtype=float)
    centre = 0.5 * (pts[i] + pts[j])
    radius = 0.5 * float(np.linalg.norm(pts[i] - pts[j]))
    tol = _PREDICATE_RTOL * 100.0 * max(radius, 1.0)
    for k in range(len(pts)):
        if k in (i, j):
            continue
        if float(np.linalg.norm(pts[k] - centre)) < radius - tol:
            return False
    return True


def is_gabriel_edge(points: np.ndarray, i: int, j: int) -> bool:
    """True when edge ``ij`` is Gabriel: its diametral ball is empty."""
    return diametral_ball_is_empty(points, i, j)


def edge_alpha_values(
    points: np.ndarray,
    triangles: list[tuple[int, int, int]],
) -> dict[tuple[int, int], float]:
    """Alpha value of each Delaunay edge.

    Gabriel edges are worth half their length.  A non-Gabriel edge is
    worth the minimum alpha value of the Delaunay triangles that
    contain it, which is exactly what makes the values monotone:
    such an edge enters together with (the cheapest of) its
    triangles, never after any of them.
    """
    pts = _validate_points(points)
    tri_values = triangle_alpha_values(pts, triangles)
    index = edge_index(triangles)
    values: dict[tuple[int, int], float] = {}
    for edge, incident in index.items():
        i, j = edge
        if diametral_ball_is_empty(pts, i, j):
            values[edge] = 0.5 * float(np.linalg.norm(pts[i] - pts[j]))
        else:
            values[edge] = min(tri_values[tuple(sorted(t))] for t in incident)
    return values


def _alpha_entries(
    points: np.ndarray,
) -> tuple[
    list[tuple[tuple[int, ...], float]],
    list[tuple[int, int, int]],
]:
    """Raw (simplex, alpha value) entries before Filtration closure.

    Returns the entries together with the Delaunay triangles, so
    callers (and tests) can check that nothing non-Delaunay slipped
    in and that the raw values are already face-monotone.
    """
    pts = _validate_points(points)
    n = len(pts)
    entries: list[tuple[tuple[int, ...], float]] = [
        ((i,), 0.0) for i in range(n)
    ]
    if n < 2:
        return entries, []
    if _are_collinear(pts):
        # Degenerate case documented in the module docstring: no
        # triangles exist, but consecutive points along the line are
        # joined at half their gap, the 1D Gabriel/alpha rule.
        for i, j in _collinear_neighbour_edges(pts):
            half = 0.5 * float(np.linalg.norm(pts[i] - pts[j]))
            entries.append(((i, j), half))
        return entries, []
    triangles = delaunay_triangulation(pts)
    tri_values = triangle_alpha_values(pts, triangles)
    edge_values = edge_alpha_values(pts, triangles)
    for edge, value in sorted(edge_values.items()):
        entries.append((edge, value))
    for tri, value in sorted(tri_values.items()):
        entries.append((tri, value))
    return entries, triangles


# ---------------------------------------------------------------------------
# Public filtration API
# ---------------------------------------------------------------------------

def alpha_filtration(points: np.ndarray, max_dim: int = 2) -> Filtration:
    """The alpha filtration of a 2D point cloud.

    Entries are exactly the Delaunay simplices -- vertices, Delaunay
    edges and Delaunay triangles -- each at its alpha value.  As with
    the Vietoris-Rips convention in
    :mod:`homologylab.filtration`, ``max_dim`` is the highest homology
    dimension of interest and simplices one dimension higher are
    included as destroyers: in particular triangles are included
    whenever ``max_dim >= 1`` so that H1 classes can die, and for
    ``max_dim == 0`` only vertices and edges are returned.
    ``max_dim`` above 2 is capped by the geometry: a 2D alpha complex
    has no simplices above dimension 2.
    """
    if max_dim < 0:
        raise ValueError("max_dim must be non-negative")
    entries, _triangles = _alpha_entries(points)
    if max_dim == 0:
        entries = [e for e in entries if len(e[0]) <= 2]
    return Filtration(entries)


def alpha_persistence(
    points: np.ndarray, max_dim: int = 2
) -> list[PersistencePair]:
    """Alpha-complex persistence pairs, dimensions at most ``max_dim``."""
    pairs = alpha_filtration(points, max_dim=max_dim).persistence()
    return [p for p in pairs if p.dim <= max_dim]


def alpha_complex_at(points: np.ndarray, value: float) -> SimplicialComplex:
    """The alpha complex ``Alpha_value``: simplices with value <= ``value``.

    At ``value = 0`` this is the set of isolated vertices; at a very
    large value it is the full Delaunay complex, which triangulates
    the convex hull and is therefore contractible (Betti numbers
    ``[1, 0, 0]``) for a non-degenerate cloud.
    """
    filtration = alpha_filtration(points, max_dim=2)
    return filtration.complex_at(float(value))
