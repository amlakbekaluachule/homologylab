"""The Mapper algorithm: a graph summary of a point cloud.

Mapper (Singh, Memoli and Carlsson, 2007) turns a point cloud into a
graph that sketches the cloud's shape -- its connected components,
branches and loops -- at a resolution chosen by the user.  It is
deliberately simpler than persistent homology: instead of tracking
homology through every scale of a filtration, Mapper fixes one
*filter function* and one cover and returns a single combinatorial
object that can be drawn, inspected and counted.

The construction
----------------
Let ``X`` be the point cloud and ``f : X -> R`` a real-valued *filter*
(also called a *lens*).  Cover the range of ``f`` by overlapping
intervals ``U_1, ..., U_m``.  Pull that cover back to the cloud: the
*preimage* ``f^{-1}(U_i)`` is the set of points whose filter value
falls in ``U_i``.  Cluster each preimage separately.  Every cluster
becomes a vertex of the Mapper graph, and two vertices are joined by
an edge when the corresponding clusters share at least one point of
``X``.

In the language of topology this graph is (the 1-skeleton of) the
*nerve* of the pullback cover: the cover of ``X`` by the clusters of
the preimages.  The nerve theorem says that, under good conditions
(a good cover, clusters that approximate connected components of the
preimages), the nerve has the homotopy type of the space covered.
Mapper is a finite, computable shadow of that statement: if the
preimages are clustered well, the graph inherits the large-scale
topology of the underlying shape.  A circle sampled densely and run
through a height filter, for example, produces a graph that is itself
a cycle -- one component, one independent loop -- because consecutive
intervals overlap.

Why the intervals must overlap
-------------------------------
Edges can only come from overlap.  A point whose filter value lies in
two consecutive intervals belongs to a cluster in each preimage, and
that shared point is exactly what joins the two clusters with an
edge.  With disjoint intervals no point is ever shared, the graph has
no edges at all, and all the gluing information -- which piece sits
next to which -- is thrown away.  The overlap fraction therefore
controls how strongly successive slices are glued together: too
little overlap fragments the graph, too much blurs distinct features
into one another.

Honest scope notes
------------------
* Mapper is not a topological invariant.  The output depends, often
  sensitively, on the filter, the number and overlap of intervals and
  the clustering scale ``eps``.  Different reasonable choices can give
  graphs with different numbers of components or loops.  Treat a
  Mapper graph as an exploratory summary, not as a proof about the
  shape the points were sampled from.
* Clustering here is single-linkage at a fixed scale: two points in
  the same preimage are in the same cluster when they are joined by a
  chain of steps each at most ``eps`` long.  Single-linkage is simple
  and parameter-light, but it *chains*: a sparse bridge of points
  between two dense groups merges them into one cluster, and a
  gradually thinning region may stay connected long after intuition
  says it should split.  Density-based clustering (for example a
  DBSCAN-style core-point rule) is a common alternative and is not
  implemented here.
* The automatic ``eps`` choice in :func:`mapper_graph` is a heuristic
  based on nearest-neighbour distances inside the preimages.  It is a
  reasonable default for getting a first picture, not a principled
  scale selection.  Pass ``eps`` explicitly when the scale matters.
* Everything is exact, small-scale, pure NumPy code: pairwise
  distance matrices are formed, so clouds of a few thousand points
  are comfortable and much larger ones are not the target.

Only NumPy is used.  No graph library is required: the graph is a
plain dictionary of node records plus a set of edges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .filtration import pairwise_distances

__all__ = [
    "MapperGraph",
    "MapperNode",
    "cluster_preimage",
    "density_filter",
    "eccentricity_filter",
    "height_filter",
    "interval_cover",
    "mapper_graph",
    "pca_filter",
    "radial_filter",
    "single_linkage_clusters",
]


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------

def _as_points(points: np.ndarray, name: str = "points") -> np.ndarray:
    """Return ``points`` as a finite float ``(n, d)`` array, or raise.

    A one-dimensional array is rejected rather than silently reshaped:
    a filter or clustering routine that guessed wrong about the shape
    of its input would produce a plausible-looking wrong answer, which
    is worse than an exception.  An empty cloud (``n == 0``) is also
    rejected by the routines that need at least one point; the check
    lives in the callers because the right minimum depends on context.
    """
    array = np.asarray(points, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be an (n, d) array, got shape {array.shape}")
    if array.shape[1] == 0:
        raise ValueError(f"{name} must have at least one coordinate per point")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_filter_values(values: np.ndarray, n: int) -> np.ndarray:
    """Return ``values`` as a finite float ``(n,)`` array, or raise."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(
            f"filter values must be a one-dimensional array, got shape {array.shape}"
        )
    if array.shape[0] != n:
        raise ValueError(
            f"filter values have length {array.shape[0]}, expected {n}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("filter values must contain only finite values")
    return array


def _validate_eps(eps: float) -> float:
    """Return ``eps`` as a non-negative finite float, or raise."""
    eps = float(eps)
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError(f"eps must be a non-negative finite number, got {eps}")
    return eps


# ---------------------------------------------------------------------------
# Filter (lens) functions
#
# A filter maps every point of the cloud to one real number.  Mapper
# only ever sees the cloud through this one-dimensional summary, so
# the choice of filter decides which features the graph can express:
# a height filter sees vertical extent, a density filter sees how
# crowded each point's neighbourhood is, and so on.
# ---------------------------------------------------------------------------

def height_filter(points: np.ndarray, axis: int = 0) -> np.ndarray:
    """Filter by one coordinate: ``f(x) = x[axis]``.

    The oldest and most interpretable lens.  Slicing a shape by the
    intervals of a height cover cuts it into horizontal (for
    ``axis=1`` in the plane) slabs, and Mapper reassembles the slabs
    in vertical order.  For a circle this is the filter that recovers
    the loop: the bottom and top slabs each contain one arc, the
    middle slabs contain two (left and right), and the overlaps glue
    them into a cycle.

    Parameters
    ----------
    points:
        An ``(n, d)`` point cloud.
    axis:
        Which coordinate to use.  Must satisfy ``0 <= axis < d``;
        negative axes are rejected rather than interpreted Python-style
        so that a typo cannot silently select the wrong coordinate.

    Returns
    -------
    np.ndarray
        A fresh ``(n,)`` float array (a copy, so mutating the result
        cannot mutate the caller's cloud).
    """
    points = _as_points(points)
    if points.shape[0] == 0:
        raise ValueError("height_filter needs at least one point")
    if not isinstance(axis, (int, np.integer)) or isinstance(axis, bool):
        raise ValueError(f"axis must be an integer, got {axis!r}")
    if not 0 <= int(axis) < points.shape[1]:
        raise ValueError(
            f"axis {axis} is out of range for points with {points.shape[1]} coordinates"
        )
    return np.array(points[:, int(axis)], dtype=float, copy=True)


def pca_filter(points: np.ndarray, component: int = 0) -> np.ndarray:
    """Filter by projection onto a principal component.

    The cloud is centred (its centroid subtracted) and decomposed by
    the singular value decomposition of the centred matrix.  The
    filter value of a point is its coordinate along the chosen
    right-singular vector: for ``component=0`` this is the direction
    of greatest variance in the data, so the filter orders points
    along the cloud's dominant axis of spread.  Unlike a height
    filter, the direction is learned from the data rather than fixed
    in advance, which makes this a useful default lens for a cloud
    whose orientation is unknown.

    Sign convention: singular vectors are only defined up to sign, so
    the sign is fixed deterministically by requiring the entry of the
    component vector with the largest absolute value to be positive.
    Reversing a filter's sign mirrors the cover but does not change
    the Mapper graph's structure; the convention exists so repeated
    calls return identical values.

    Parameters
    ----------
    points:
        An ``(n, d)`` point cloud with at least one point.
    component:
        Index of the principal component, ``0 <= component < d``.
    """
    points = _as_points(points)
    if points.shape[0] == 0:
        raise ValueError("pca_filter needs at least one point")
    if not isinstance(component, (int, np.integer)) or isinstance(component, bool):
        raise ValueError(f"component must be an integer, got {component!r}")
    if not 0 <= int(component) < points.shape[1]:
        raise ValueError(
            f"component {component} is out of range for points with "
            f"{points.shape[1]} coordinates"
        )
    centred = points - points.mean(axis=0)
    if points.shape[0] == 1:
        return np.zeros(1, dtype=float)
    # full_matrices=False gives Vt of shape (min(n, d), d); a component
    # index below d but above min(n, d) - 1 cannot occur for n >= d,
    # and for n < d the centred cloud has rank at most n - 1, so any
    # remaining components carry no variance and project to zero.
    _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
    component = int(component)
    if component >= vt.shape[0]:
        return np.zeros(points.shape[0], dtype=float)
    direction = np.array(vt[component], dtype=float, copy=True)
    pivot = int(np.argmax(np.abs(direction)))
    if direction[pivot] < 0.0:
        direction = -direction
    return centred @ direction


def eccentricity_filter(points: np.ndarray, exponent: float = 1.0) -> np.ndarray:
    """Filter by eccentricity: how far a point sits from the bulk.

    For each point ``x`` the filter value is

        f(x) = ( (1 / (n - 1)) * sum_{y != x} ||x - y|| ) ** exponent,

    the mean distance from ``x`` to all *other* points, raised to
    ``exponent``.  Points near the centre of the cloud have many near
    neighbours and a small mean distance; points on the periphery --
    tips of branches, ends of a filament, isolated outliers -- have a
    large one.  Used as a Mapper lens, eccentricity tends to pull a
    shape apart by its extremities: the centre lands in the first
    intervals and the tips in the last.

    ``exponent`` reshapes the contrast without changing the ordering:
    values above 1 emphasise the most eccentric points, values
    between 0 and 1 compress the differences.  ``exponent`` must be
    non-negative; a negative exponent would invert the meaning and
    divide by zero at coincident points.

    A single-point cloud has no other points; its eccentricity is
    defined as 0.
    """
    points = _as_points(points)
    exponent = float(exponent)
    if not np.isfinite(exponent) or exponent < 0.0:
        raise ValueError(f"exponent must be a non-negative finite number, got {exponent}")
    n = points.shape[0]
    if n == 0:
        raise ValueError("eccentricity_filter needs at least one point")
    if n == 1:
        return np.zeros(1, dtype=float)
    distances = pairwise_distances(points)
    # The diagonal is zero, so summing a whole row and dividing by
    # n - 1 is exactly the mean over the other points.
    mean_distance = distances.sum(axis=1) / (n - 1)
    return np.power(mean_distance, exponent)


def density_filter(points: np.ndarray, k: int = 10) -> np.ndarray:
    """Filter by local sparsity: distance to the ``k``-th nearest neighbour.

    For each point, sort the distances to the other points and take
    the ``k``-th smallest (``k`` counts neighbours, so ``k=1`` is the
    nearest neighbour).  A point inside a dense cluster reaches its
    ``k``-th neighbour quickly and gets a small value; a point in a
    sparse region, or an outlier, must reach far and gets a large
    one.  Despite the name this is a *sparsity* score -- large values
    mean *low* density -- which is the convention that makes it
    directly usable as a lens: intervals at the low end slice out the
    dense core, intervals at the high end isolate the fringe.

    ``k`` must satisfy ``1 <= k <= n - 1``: a point has only ``n - 1``
    neighbours to count.  For a single-point cloud the value is 0 by
    convention (and any ``k`` other than... the ``k`` check is applied
    first for ``n >= 2``; for ``n == 1`` only ``k >= 1`` is accepted
    and the result is zero).
    """
    points = _as_points(points)
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
        raise ValueError(f"k must be an integer, got {k!r}")
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    n = points.shape[0]
    if n == 0:
        raise ValueError("density_filter needs at least one point")
    if n == 1:
        return np.zeros(1, dtype=float)
    if k > n - 1:
        raise ValueError(f"k={k} needs at least {k + 1} points, got {n}")
    distances = pairwise_distances(points)
    # Exclude the point itself: set the diagonal aside by sorting each
    # row and dropping the first entry, which is the zero self-distance.
    sorted_distances = np.sort(distances, axis=1)
    return np.array(sorted_distances[:, k], dtype=float, copy=True)


def radial_filter(points: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    """Filter by distance to a centre point: ``f(x) = ||x - center||``.

    With ``center=None`` the centre is the centroid (coordinate-wise
    mean) of the cloud, and the filter measures how far each point
    lies from the middle of the data: intervals are then concentric
    shells around the centroid.  An explicit ``center`` -- a point of
    interest, a landmark, the origin -- anchors the shells there
    instead.

    Parameters
    ----------
    points:
        An ``(n, d)`` point cloud.
    center:
        A ``(d,)`` array, or ``None`` for the centroid.
    """
    points = _as_points(points)
    if points.shape[0] == 0:
        raise ValueError("radial_filter needs at least one point")
    if center is None:
        centre = points.mean(axis=0)
    else:
        centre = np.asarray(center, dtype=float)
        if centre.shape != (points.shape[1],):
            raise ValueError(
                f"center must have shape ({points.shape[1]},), got {centre.shape}"
            )
        if not np.all(np.isfinite(centre)):
            raise ValueError("center must contain only finite values")
    diff = points - centre
    return np.sqrt(np.sum(diff * diff, axis=1))


# ---------------------------------------------------------------------------
# Cover of the filter range
# ---------------------------------------------------------------------------

def interval_cover(
    values: np.ndarray, n_intervals: int, overlap: float
) -> list[tuple[float, float]]:
    """Cover the range of ``values`` by overlapping closed intervals.

    Returns ``n_intervals`` intervals ``(lo, hi)`` covering
    ``[min(values), max(values)]`` such that consecutive intervals
    overlap in a fraction ``overlap`` of their common length.

    Derivation of the interval length.  Let the range be
    ``R = max - min``, the interval length ``L`` and the step between
    consecutive left endpoints ``S``.  An overlap fraction ``f`` means
    the shared part of two consecutive intervals has length ``f * L``,
    so ``S = L - f * L = (1 - f) * L``.  The union of ``m`` intervals
    then has total length

        L + (m - 1) * S = L * (m - f * (m - 1)),

    and requiring the union to be exactly ``[min, max]`` gives

        L = R / (m - f * (m - 1)),        S = (1 - f) * L.

    The first interval starts exactly at ``min`` and, by the same
    arithmetic, the last ends exactly at ``max`` (it is set to ``max``
    explicitly to absorb floating-point rounding).  Intervals are
    treated as closed everywhere in this module: a value equal to an
    endpoint belongs to the interval.  That convention matters at the
    global maximum and minimum, which would fall out of a half-open
    cover, and it means a value sitting exactly on a shared endpoint
    belongs to both neighbours -- which is harmless, since belonging
    to two preimages is precisely what creates Mapper edges.

    Degenerate cases: if all values are equal (``R == 0``) every
    interval is the single point ``(v, v)``, which still covers the
    range; if ``n_intervals == 1`` the one interval is ``(min, max)``
    regardless of ``overlap``.

    Parameters
    ----------
    values:
        One-dimensional array of filter values, at least one entry.
    n_intervals:
        Number of intervals, at least 1.
    overlap:
        Fractional overlap, ``0 <= overlap < 1``.  ``overlap == 1``
        would make the step zero and the cover never advance.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError(
            f"values must be a one-dimensional array, got shape {values.shape}"
        )
    if values.shape[0] == 0:
        raise ValueError("interval_cover needs at least one value")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must contain only finite values")
    if not isinstance(n_intervals, (int, np.integer)) or isinstance(
        n_intervals, bool
    ):
        raise ValueError(f"n_intervals must be an integer, got {n_intervals!r}")
    n_intervals = int(n_intervals)
    if n_intervals < 1:
        raise ValueError(f"n_intervals must be at least 1, got {n_intervals}")
    overlap = float(overlap)
    if not np.isfinite(overlap) or not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must satisfy 0 <= overlap < 1, got {overlap}")

    lo = float(values.min())
    hi = float(values.max())
    if n_intervals == 1 or hi == lo:
        if hi == lo and n_intervals > 1:
            return [(lo, hi) for _ in range(n_intervals)]
        return [(lo, hi)]

    total_range = hi - lo
    length = total_range / (n_intervals - overlap * (n_intervals - 1))
    step = (1.0 - overlap) * length
    cover: list[tuple[float, float]] = []
    for i in range(n_intervals):
        start = lo + i * step
        end = hi if i == n_intervals - 1 else start + length
        cover.append((float(start), float(end)))
    return cover


# ---------------------------------------------------------------------------
# Single-linkage clustering (union-find)
# ---------------------------------------------------------------------------

class _UnionFind:
    """Disjoint-set union with path compression and union by size.

    Used to compute connected components of the ``eps``-graph: vertices
    are point positions, and two vertices are united when their
    distance is at most ``eps``.  ``find`` returns a canonical root per
    component; vertices sharing a root are in the same cluster.
    """

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        """Root of ``x``, compressing the path walked to reach it."""
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        """Merge the components of ``a`` and ``b`` (smaller into larger)."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self.size[root_a] < self.size[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        self.size[root_a] += self.size[root_b]

    def components(self) -> list[list[int]]:
        """All components, each sorted, ordered by their smallest member."""
        groups: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            groups.setdefault(self.find(i), []).append(i)
        return sorted((sorted(m) for m in groups.values()), key=lambda m: m[0])


def single_linkage_clusters(
    points: np.ndarray, eps: float
) -> list[np.ndarray]:
    """Cluster ``points`` by single linkage at scale ``eps``.

    Build the graph on the points with an edge between every pair at
    distance at most ``eps`` -- the boundary convention is *inclusive*:
    two points at distance exactly ``eps`` are linked.  The clusters
    are the connected components of that graph, computed with a
    union-find over all pairs.  Single linkage means a cluster can be
    a long chain of short steps: the diameter of a cluster may be far
    larger than ``eps`` (the chaining effect noted in the module
    docstring).

    Returns a list of index arrays into ``points`` (positions
    ``0 .. n-1``), each sorted ascending, with the clusters ordered by
    their smallest member so the output is deterministic.  An empty
    cloud returns an empty list; a single point returns one cluster.
    """
    points = _as_points(points)
    eps = _validate_eps(eps)
    n = points.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [np.array([0], dtype=int)]
    distances = pairwise_distances(points)
    union_find = _UnionFind(n)
    for i, j in combinations(range(n), 2):
        if distances[i, j] <= eps:
            union_find.union(i, j)
    return [np.array(members, dtype=int) for members in union_find.components()]


def cluster_preimage(
    points: np.ndarray, indices: np.ndarray, eps: float
) -> list[np.ndarray]:
    """Cluster the subcloud ``points[indices]`` by single linkage.

    This is the clustering step Mapper applies inside one preimage:
    ``indices`` selects the points whose filter values fell in one
    cover interval, and the selected points are clustered at scale
    ``eps`` with :func:`single_linkage_clusters`.

    The returned clusters contain *original* indices into ``points``
    (not positions within the subcloud), so they can be used directly
    as node membership in the Mapper graph.  Each cluster is sorted
    ascending and the clusters are ordered by their smallest original
    index.  An empty ``indices`` returns an empty list.
    """
    points = _as_points(points)
    eps = _validate_eps(eps)
    indices = np.asarray(indices, dtype=int)
    if indices.ndim != 1:
        raise ValueError(f"indices must be one-dimensional, got shape {indices.shape}")
    if indices.size:
        if indices.min() < 0 or indices.max() >= points.shape[0]:
            raise ValueError("indices contain an index outside the point cloud")
        if len(np.unique(indices)) != indices.size:
            raise ValueError("indices must not contain duplicates")
    if indices.size == 0:
        return []
    subcloud = points[indices]
    local_clusters = single_linkage_clusters(subcloud, eps)
    clusters = [np.array(indices[cluster], dtype=int) for cluster in local_clusters]
    # single_linkage_clusters orders by position within the subcloud;
    # re-order by smallest *original* index, as documented above.
    clusters.sort(key=lambda cluster: int(cluster[0]))
    return clusters


# ---------------------------------------------------------------------------
# The Mapper graph
# ---------------------------------------------------------------------------

@dataclass
class MapperNode:
    """One vertex of a Mapper graph: a cluster inside one preimage.

    Attributes
    ----------
    id:
        Integer identifier, unique within its graph; nodes are numbered
        in the order they are created (interval by interval).
    members:
        Sorted array of indices (into the original point cloud) of the
        points in this cluster.
    interval_index:
        Index of the cover interval whose preimage was clustered to
        produce this node.
    mean_filter_value:
        Mean of the filter values of the member points; a convenient
        one-number summary of where the node sits along the filter.
    interval:
        The ``(lo, hi)`` cover interval itself, when known.
    """

    id: int
    members: np.ndarray
    interval_index: int
    mean_filter_value: float
    interval: tuple[float, float] | None = None

    @property
    def size(self) -> int:
        """Number of points in this cluster."""
        return int(len(self.members))

    @property
    def indices(self) -> np.ndarray:
        """Alias for ``members``: the original indices of the points."""
        return self.members


@dataclass
class MapperGraph:
    """The graph returned by :func:`mapper_graph`.

    ``nodes`` maps integer node ids to :class:`MapperNode` records and
    ``edges`` is a set of ``(i, j)`` pairs with ``i < j``.  An edge
    means, by construction, that the two clusters share at least one
    point of the original cloud.  ``points`` and ``filter_values``
    retain the cloud the graph was built from so that node subclouds
    can be recovered; both may be ``None`` for a graph assembled by
    hand, in which case subcloud lookups raise ``ValueError``.
    """

    nodes: dict[int, MapperNode] = field(default_factory=dict)
    edges: set[tuple[int, int]] = field(default_factory=set)
    points: np.ndarray | None = None
    filter_values: np.ndarray | None = None
    cover: list[tuple[float, float]] = field(default_factory=list)
    eps: float | None = None

    @property
    def n_nodes(self) -> int:
        """Number of vertices."""
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        return len(self.edges)

    def __len__(self) -> int:
        return self.n_nodes

    def __contains__(self, node_id: int) -> bool:
        return node_id in self.nodes

    def adjacency(self) -> dict[int, set[int]]:
        """Adjacency lists: every node id mapped to its neighbour ids.

        Isolated nodes appear with an empty neighbour set, so the keys
        of the result are exactly the node ids.
        """
        adjacency: dict[int, set[int]] = {node_id: set() for node_id in self.nodes}
        for i, j in self.edges:
            adjacency[i].add(j)
            adjacency[j].add(i)
        return adjacency

    def neighbors(self, node_id: int) -> set[int]:
        """The ids of the nodes adjacent to ``node_id``."""
        if node_id not in self.nodes:
            raise KeyError(f"no node with id {node_id}")
        result: set[int] = set()
        for i, j in self.edges:
            if i == node_id:
                result.add(j)
            elif j == node_id:
                result.add(i)
        return result

    # ``neighbours`` is provided as a spelling alias for convenience.
    neighbours = neighbors

    def degree(self, node_id: int) -> int:
        """Number of edges incident to ``node_id``."""
        return len(self.neighbors(node_id))

    def connected_components(self) -> list[list[int]]:
        """Connected components of the graph, as lists of node ids.

        Computed by breadth-first search over the adjacency lists.
        Each component is sorted, and components are ordered by their
        smallest node id, so the result is deterministic.  An empty
        graph returns an empty list.
        """
        adjacency = self.adjacency()
        seen: set[int] = set()
        components: list[list[int]] = []
        for start in sorted(adjacency):
            if start in seen:
                continue
            component: list[int] = []
            queue = [start]
            seen.add(start)
            while queue:
                current = queue.pop()
                component.append(current)
                for neighbour in adjacency[current]:
                    if neighbour not in seen:
                        seen.add(neighbour)
                        queue.append(neighbour)
            components.append(sorted(component))
        components.sort(key=lambda comp: comp[0] if comp else -1)
        return components

    def n_components(self) -> int:
        """Number of connected components."""
        return len(self.connected_components())

    def is_connected(self) -> bool:
        """True when the graph has at most one connected component."""
        return self.n_components() <= 1

    def cycle_rank(self) -> int:
        """The cyclomatic number ``E - V + (#components)``.

        For a graph this counts independent cycles: 0 for a forest
        (every component a tree or an isolated vertex), 1 for a graph
        whose single component contains exactly one independent loop,
        and so on.  It is the first Betti number of the graph viewed
        as a 1-dimensional complex.  The empty graph has rank 0.
        """
        if self.n_nodes == 0:
            return 0
        return self.n_edges - self.n_nodes + self.n_components()

    def node_sizes(self) -> dict[int, int]:
        """Map of node id to the number of points in that node."""
        return {node_id: node.size for node_id, node in self.nodes.items()}

    def node_members(self, node_id: int) -> np.ndarray:
        """The original point indices belonging to ``node_id``."""
        if node_id not in self.nodes:
            raise KeyError(f"no node with id {node_id}")
        return self.nodes[node_id].members

    def node_subcloud(self, node_id: int) -> np.ndarray:
        """The subcloud of points belonging to ``node_id``.

        Returns ``points[members]`` for the node's member indices,
        using the point cloud the graph was built from.
        """
        if self.points is None:
            raise ValueError("this graph does not retain its point cloud")
        return self.points[self.node_members(node_id)]

    # Shorter alias, convenient in exploratory code.
    subcloud = node_subcloud


# ---------------------------------------------------------------------------
# Automatic scale selection (heuristic)
# ---------------------------------------------------------------------------

def _heuristic_eps(
    points: np.ndarray,
    filter_values: np.ndarray,
    cover: list[tuple[float, float]],
) -> float:
    """Choose a clustering scale from within-preimage neighbour distances.

    Heuristic -- not a principled scale estimate.  For every cover
    interval, look at its preimage and record, for each point in the
    preimage, the distance to its nearest neighbour *inside the same
    preimage*.  Pool those distances over all intervals and return
    twice their median.

    The reasoning is modest: the median nearest-neighbour distance is
    a typical spacing between nearby points that Mapper is being asked
    to treat as belonging together, and a factor of two leaves room
    for uneven sampling while staying well below the spacing between
    genuinely separate groups in typical example clouds.  Clouds with
    strongly varying density violate exactly the assumption this makes
    (one global spacing), which is one more reason to pass ``eps``
    explicitly when the answer matters.

    Fallbacks: if no preimage has two or more points there is nothing
    to measure and 0.0 is returned (only coincident points would ever
    cluster, and with at most one point per preimage nothing clusters
    anyway); if all measured distances are zero the points coincide
    and 0.0 is again the honest scale.
    """
    nearest: list[float] = []
    for lo, hi in cover:
        indices = np.where((filter_values >= lo) & (filter_values <= hi))[0]
        if indices.size < 2:
            continue
        distances = pairwise_distances(points[indices])
        # Mask the zero self-distance before taking the row minimum.
        np.fill_diagonal(distances, np.inf)
        nearest.extend(float(v) for v in distances.min(axis=1))
    if not nearest:
        return 0.0
    median = float(np.median(np.asarray(nearest, dtype=float)))
    if median <= 0.0:
        return 0.0
    return 2.0 * median


# ---------------------------------------------------------------------------
# The Mapper construction itself
# ---------------------------------------------------------------------------

def mapper_graph(
    points: np.ndarray,
    filter_values: np.ndarray,
    n_intervals: int = 10,
    overlap: float = 0.3,
    eps: float | None = None,
    metric: str = "euclidean",
) -> MapperGraph:
    """Build the Mapper graph of a point cloud under a filter.

    Steps, following the module docstring:

    1. Cover the range of ``filter_values`` with ``n_intervals``
       overlapping intervals (:func:`interval_cover`).
    2. For each interval, take its preimage -- the points whose filter
       value lies in the interval, endpoints included -- and cluster
       it by single linkage at scale ``eps``
       (:func:`cluster_preimage`).  Each cluster becomes a node.
    3. Join two nodes by an edge whenever they share at least one
       point.  Sharing can only happen across consecutive intervals
       (a point lies in at most ... in general in several intervals
       when the overlap is large, but never in two disjoint ones), and
       it is detected exactly, by intersecting membership through a
       point-to-nodes index rather than by interval bookkeeping.

    Parameters
    ----------
    points:
        An ``(n, d)`` point cloud.
    filter_values:
        An ``(n,)`` array, typically the output of one of the filter
        functions in this module applied to ``points``.
    n_intervals:
        Number of cover intervals (the resolution along the filter).
    overlap:
        Fractional overlap between consecutive intervals.
    eps:
        Single-linkage clustering scale.  If ``None``, a heuristic
        scale is chosen from within-preimage nearest-neighbour
        distances; see :func:`_heuristic_eps`.  The heuristic is a
        convenience default, not a principled choice.
    metric:
        Only ``"euclidean"`` is supported (that is the metric of
        :func:`homologylab.filtration.pairwise_distances`); any other
        value raises ``ValueError`` rather than being ignored.

    Returns
    -------
    MapperGraph
        The graph, retaining the point cloud, filter values, cover
        and the ``eps`` actually used (``graph.eps``), so a result
        built with the heuristic can still be reported honestly.
    """
    points = _as_points(points)
    if points.shape[0] == 0:
        raise ValueError("mapper_graph needs at least one point")
    filter_values = _as_filter_values(filter_values, points.shape[0])
    if metric != "euclidean":
        raise ValueError(f"only metric='euclidean' is supported, got {metric!r}")
    cover = interval_cover(filter_values, n_intervals, overlap)
    eps_used = _heuristic_eps(points, filter_values, cover) if eps is None else _validate_eps(eps)

    nodes: dict[int, MapperNode] = {}
    point_to_nodes: dict[int, list[int]] = {}
    next_id = 0
    for interval_index, (lo, hi) in enumerate(cover):
        indices = np.where((filter_values >= lo) & (filter_values <= hi))[0]
        if indices.size == 0:
            continue
        for cluster in cluster_preimage(points, indices, eps_used):
            node = MapperNode(
                id=next_id,
                members=np.array(cluster, dtype=int, copy=True),
                interval_index=int(interval_index),
                mean_filter_value=float(filter_values[cluster].mean()),
                interval=(float(lo), float(hi)),
            )
            nodes[next_id] = node
            for point_index in cluster:
                point_to_nodes.setdefault(int(point_index), []).append(next_id)
            next_id += 1

    edges: set[tuple[int, int]] = set()
    for node_ids in point_to_nodes.values():
        for a, b in combinations(sorted(node_ids), 2):
            if a != b:
                edges.add((int(a), int(b)))

    return MapperGraph(
        nodes=nodes,
        edges=edges,
        points=np.array(points, dtype=float, copy=True),
        filter_values=np.array(filter_values, dtype=float, copy=True),
        cover=list(cover),
        eps=float(eps_used),
    )
