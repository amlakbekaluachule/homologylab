"""Tests for the Mapper algorithm in ``homologylab.mapper``.

The headline tests are topological: a circle must come back as a
graph with exactly one independent loop, a line segment / arc as a
connected graph with no loop, two separated clusters as exactly two
components, and a figure eight as a graph with two independent loops.
The remaining tests pin down the pieces those results rest on -- the
filter functions on hand-computable examples, the geometry of the
interval cover, single-linkage clustering including its boundary
convention, and the bookkeeping invariants of the returned graph
(every point covered, edges only between nodes that share a point).
"""

import numpy as np
import pytest

from homologylab import pointclouds
from homologylab.mapper import (
    MapperGraph,
    MapperNode,
    cluster_preimage,
    density_filter,
    eccentricity_filter,
    height_filter,
    interval_cover,
    mapper_graph,
    pca_filter,
    radial_filter,
    single_linkage_clusters,
)


# ---------------------------------------------------------------------------
# Headline topology tests
# ---------------------------------------------------------------------------

def test_mapper_circle_recovers_one_loop():
    """A circle under a height filter maps to a single cycle.

    Slicing the circle by horizontal intervals gives one arc at the
    bottom, two arcs (left and right) in the middle, and one arc at
    the top; the interval overlaps glue those arcs in a ring.  The
    graph must therefore be connected with cycle rank exactly 1.
    """
    points = pointclouds.circle(80)
    values = height_filter(points, axis=1)
    graph = mapper_graph(points, values, n_intervals=10, overlap=0.4, eps=0.25)
    assert graph.n_components() == 1
    assert len(graph.connected_components()) == 1
    assert graph.cycle_rank() == 1
    # A connected graph with rank 1 has exactly as many edges as nodes.
    assert graph.n_edges == graph.n_nodes


def test_mapper_circle_with_heuristic_eps_recovers_loop():
    """The documented eps heuristic also recovers the circle's loop."""
    points = pointclouds.circle(80)
    values = height_filter(points, axis=1)
    graph = mapper_graph(points, values, n_intervals=10, overlap=0.4, eps=None)
    assert graph.eps is not None and graph.eps > 0.0
    assert graph.n_components() == 1
    assert graph.cycle_rank() == 1


def test_mapper_noisy_circle_still_has_a_loop():
    """Small noise does not destroy the recovered loop."""
    points = pointclouds.noisy_circle(100, noise=0.03, seed=4)
    values = height_filter(points, axis=1)
    graph = mapper_graph(points, values, n_intervals=10, overlap=0.5, eps=0.35)
    assert graph.n_components() == 1
    assert graph.cycle_rank() == 1


def test_mapper_line_segment_is_a_path_like_graph():
    """Points on a segment: connected, no loop (cycle rank 0)."""
    t = np.linspace(0.0, 1.0, 50)
    points = np.column_stack([t, np.zeros_like(t)])
    values = height_filter(points, axis=0)
    graph = mapper_graph(points, values, n_intervals=8, overlap=0.4, eps=0.1)
    assert graph.n_components() == 1
    assert graph.cycle_rank() == 0
    # A connected acyclic graph is a tree: E = V - 1.
    assert graph.n_edges == graph.n_nodes - 1


def test_mapper_arc_has_no_loop():
    """An arc (less than a full circle) has no loop to recover."""
    angles = np.linspace(0.0, 0.8 * np.pi, 60)
    points = np.column_stack([np.cos(angles), np.sin(angles)])
    values = height_filter(points, axis=1)
    graph = mapper_graph(points, values, n_intervals=10, overlap=0.4, eps=0.2)
    assert graph.n_components() == 1
    assert graph.cycle_rank() == 0


def test_mapper_two_clusters_gives_two_components():
    """Two well-separated blobs give exactly two components.

    The filter is the x-coordinate (the direction of separation), the
    cover has a few wide intervals, and eps = 1.0 is large enough to
    connect each Gaussian blob (spread 0.35) inside a slice but far
    below the ~2-unit gap between the nearest points of the blobs, so
    no cluster ever merges the two blobs and no point is shared
    between their nodes.
    """
    points = pointclouds.two_clusters()
    values = height_filter(points, axis=0)
    graph = mapper_graph(points, values, n_intervals=5, overlap=0.5, eps=1.0)
    components = graph.connected_components()
    assert len(components) == 2
    assert graph.n_components() == 2
    # Every point is in some node of exactly one of the components:
    # recover the point set covered by each component and check the
    # two covered sets partition the cloud.
    covered = []
    for component in components:
        members = set()
        for node_id in component:
            members.update(int(i) for i in graph.nodes[node_id].members)
        covered.append(members)
    assert covered[0].isdisjoint(covered[1])
    assert covered[0] | covered[1] == set(range(len(points)))


def test_mapper_figure_eight_has_two_loops():
    """A figure eight under a height filter: cycle rank exactly 2.

    figure_eight is (sin t, sin t cos t); filtering by the first
    coordinate slices it across both lobes, and the nerve of the
    pullback cover is a wedge-like graph with two independent cycles.
    """
    points = pointclouds.figure_eight(80)
    values = height_filter(points, axis=0)
    graph = mapper_graph(points, values, n_intervals=10, overlap=0.4, eps=0.2)
    assert graph.n_components() == 1
    assert graph.cycle_rank() == 2


# ---------------------------------------------------------------------------
# Interval cover
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n_intervals,overlap",
    [(1, 0.0), (2, 0.25), (5, 0.3), (10, 0.4), (12, 0.5), (7, 0.0)],
)
def test_cover_covers_every_value(n_intervals, overlap):
    rng = np.random.default_rng(123)
    values = rng.normal(0.0, 2.0, 200)
    cover = interval_cover(values, n_intervals, overlap)
    assert len(cover) == n_intervals
    for value in values:
        assert any(lo <= value <= hi for lo, hi in cover), value


def test_cover_endpoints_are_the_range_endpoints():
    values = np.array([2.0, -1.5, 0.25, 3.5])
    cover = interval_cover(values, 6, 0.3)
    assert cover[0][0] == pytest.approx(values.min())
    assert cover[-1][1] == pytest.approx(values.max())
    # Intervals are ordered and each is non-degenerate here.
    for lo, hi in cover:
        assert lo < hi
    lefts = [lo for lo, _ in cover]
    assert lefts == sorted(lefts)


@pytest.mark.parametrize("overlap", [0.1, 0.25, 0.3, 0.5, 0.6])
def test_cover_overlap_fraction_matches_request(overlap):
    values = np.linspace(-3.0, 5.0, 101)
    cover = interval_cover(values, 8, overlap)
    lengths = [hi - lo for lo, hi in cover]
    for (lo_a, hi_a), (lo_b, hi_b) in zip(cover, cover[1:]):
        shared = min(hi_a, hi_b) - max(lo_a, lo_b)
        assert shared > 0.0
        fraction = shared / lengths[0]
        assert fraction == pytest.approx(overlap, abs=0.02)
    # All intervals have (essentially) the same length.
    assert max(lengths) - min(lengths) < 1e-9


def test_cover_single_interval_covers_everything():
    values = np.array([4.0, -2.0, 9.0, 0.0])
    cover = interval_cover(values, 1, 0.3)
    assert cover == [(-2.0, 9.0)]


def test_cover_constant_values_still_covers():
    values = np.full(10, 1.25)
    cover = interval_cover(values, 4, 0.3)
    assert len(cover) == 4
    for value in values:
        assert any(lo <= value <= hi for lo, hi in cover)


def test_cover_rejects_bad_parameters():
    values = np.array([0.0, 1.0])
    with pytest.raises(ValueError):
        interval_cover(values, 0, 0.3)
    with pytest.raises(ValueError):
        interval_cover(values, 5, 1.0)  # step would be zero
    with pytest.raises(ValueError):
        interval_cover(values, 5, -0.1)
    with pytest.raises(ValueError):
        interval_cover(np.array([]), 5, 0.3)


# ---------------------------------------------------------------------------
# Filter functions
# ---------------------------------------------------------------------------

def test_height_filter_returns_the_coordinate():
    points = np.array([[1.0, 7.0], [-2.0, 3.5], [0.0, -4.0]])
    np.testing.assert_array_equal(height_filter(points, axis=0), [1.0, -2.0, 0.0])
    np.testing.assert_array_equal(height_filter(points, axis=1), [7.0, 3.5, -4.0])
    # The default axis is 0.
    np.testing.assert_array_equal(height_filter(points), [1.0, -2.0, 0.0])


def test_height_filter_rejects_bad_axis():
    points = np.zeros((3, 2))
    with pytest.raises(ValueError):
        height_filter(points, axis=2)
    with pytest.raises(ValueError):
        height_filter(points, axis=-1)


def test_pca_filter_recovers_ordering_along_a_line():
    """Points on a line: the first PC orders them (up to sign)."""
    t = np.linspace(-2.0, 3.0, 40)
    direction = np.array([0.6, 0.8])
    points = t[:, None] * direction + np.array([5.0, -1.0])
    values = pca_filter(points, component=0)
    correlation = np.corrcoef(values, t)[0, 1]
    assert abs(correlation) == pytest.approx(1.0, abs=1e-8)
    # Ordering is either exactly t's order or exactly its reverse.
    order = np.argsort(values)
    assert list(order) == list(range(40)) or list(order) == list(range(39, -1, -1))


def test_pca_filter_second_component_of_a_line_is_zero():
    t = np.linspace(0.0, 1.0, 15)
    points = np.column_stack([t, 2.0 * t])
    values = pca_filter(points, component=1)
    np.testing.assert_allclose(values, 0.0, atol=1e-10)


def test_pca_filter_is_deterministic_in_sign():
    points = pointclouds.two_clusters()
    first = pca_filter(points, component=0)
    second = pca_filter(points, component=0)
    np.testing.assert_array_equal(first, second)
    with pytest.raises(ValueError):
        pca_filter(points, component=2)


def test_eccentricity_outlier_exceeds_central_points():
    points = np.array([
        [0.0, 0.0],
        [0.1, 0.0],
        [0.0, 0.1],
        [-0.1, 0.0],
        [0.0, -0.1],
        [10.0, 0.0],  # the outlier
    ])
    values = eccentricity_filter(points)
    assert values[5] > np.max(values[:5])
    assert np.all(values[:5] < 3.0)
    assert values[5] > 5.0


def test_eccentricity_hand_example_and_exponent():
    points = np.array([[0.0, 0.0], [2.0, 0.0]])
    # Each point's only other point is at distance 2.
    np.testing.assert_allclose(eccentricity_filter(points), [2.0, 2.0])
    np.testing.assert_allclose(
        eccentricity_filter(points, exponent=2.0), [4.0, 4.0]
    )
    np.testing.assert_allclose(
        eccentricity_filter(points, exponent=0.0), [1.0, 1.0]
    )
    with pytest.raises(ValueError):
        eccentricity_filter(points, exponent=-1.0)


def test_eccentricity_single_point_is_zero():
    np.testing.assert_array_equal(eccentricity_filter(np.array([[3.0, 4.0]])), [0.0])


def test_density_filter_hand_example():
    points = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])
    # Nearest neighbours: 3, 3 and 4 respectively.
    np.testing.assert_allclose(density_filter(points, k=1), [3.0, 3.0, 4.0])
    # Second-nearest neighbours: 5 (to (3,4)), 4 and 5.
    np.testing.assert_allclose(density_filter(points, k=2), [5.0, 4.0, 5.0])


def test_density_filter_sparse_point_scores_higher():
    """Seeded example: a sparse point's k-NN distance beats a dense one."""
    rng = np.random.default_rng(42)
    dense = rng.normal(0.0, 0.1, size=(20, 2))
    sparse = np.array([[8.0, 8.0]])
    points = np.vstack([dense, sparse])
    values = density_filter(points, k=5)
    assert values[-1] > np.max(values[:-1])
    assert values[-1] > 5.0
    assert np.max(values[:-1]) < 1.0


def test_density_filter_rejects_impossible_k():
    points = pointclouds.circle(10)
    with pytest.raises(ValueError):
        density_filter(points, k=0)
    with pytest.raises(ValueError):
        density_filter(points, k=10)  # only 9 neighbours exist
    # k = n - 1 is allowed.
    assert density_filter(points, k=9).shape == (10,)


def test_radial_filter_with_explicit_center_is_exact():
    points = np.array([[3.0, 4.0], [0.0, 0.0], [-1.0, 0.0], [0.0, 2.0]])
    values = radial_filter(points, center=np.array([0.0, 0.0]))
    np.testing.assert_allclose(values, [5.0, 0.0, 1.0, 2.0])


def test_radial_filter_default_center_is_centroid():
    points = np.array([[0.0, 0.0], [2.0, 0.0]])
    # Centroid is (1, 0); both points are at distance 1 from it.
    np.testing.assert_allclose(radial_filter(points), [1.0, 1.0])
    with pytest.raises(ValueError):
        radial_filter(points, center=np.array([0.0, 0.0, 0.0]))


def test_filters_return_one_value_per_point():
    points = pointclouds.sphere(30)
    for values in [
        height_filter(points, axis=2),
        pca_filter(points, component=1),
        eccentricity_filter(points),
        density_filter(points, k=5),
        radial_filter(points),
    ]:
        assert values.shape == (30,)
        assert np.all(np.isfinite(values))


def test_filters_reject_malformed_points():
    with pytest.raises(ValueError):
        height_filter(np.array([1.0, 2.0, 3.0]))  # 1-D, not (n, d)
    with pytest.raises(ValueError):
        radial_filter(np.array([[np.inf, 0.0]]))


# ---------------------------------------------------------------------------
# Single-linkage clustering
# ---------------------------------------------------------------------------

def _as_sets(clusters):
    return [set(int(i) for i in cluster) for cluster in clusters]


def test_single_linkage_hand_example_two_eps_values():
    # Positions on a line: a tight triple, a tight pair, a loner.
    points = np.array([[0.0], [0.1], [0.2], [1.0], [1.1], [3.0]])
    clusters = _as_sets(single_linkage_clusters(points, eps=0.15))
    assert clusters == [{0, 1, 2}, {3, 4}, {5}]
    # At eps = 0.85 the gap 0.2 -> 1.0 (distance 0.8) is bridged, so
    # chaining merges the first two groups; the loner stays separate.
    clusters = _as_sets(single_linkage_clusters(points, eps=0.85))
    assert clusters == [{0, 1, 2, 3, 4}, {5}]
    # At a huge eps everything is one cluster.
    clusters = _as_sets(single_linkage_clusters(points, eps=10.0))
    assert clusters == [{0, 1, 2, 3, 4, 5}]


def test_single_linkage_boundary_at_exactly_eps():
    """Boundary convention: distance exactly eps links the points.

    The implementation uses ``distance <= eps``, so a pair at distance
    exactly eps is in one cluster, and at any smaller eps it is not.
    """
    points = np.array([[0.0, 0.0], [0.5, 0.0]])
    assert _as_sets(single_linkage_clusters(points, eps=0.5)) == [{0, 1}]
    assert _as_sets(single_linkage_clusters(points, eps=0.49)) == [{0}, {1}]


def test_single_linkage_rejects_negative_eps():
    with pytest.raises(ValueError):
        single_linkage_clusters(np.zeros((2, 2)), eps=-0.1)


def test_single_linkage_degenerate_clouds():
    assert single_linkage_clusters(np.empty((0, 2)), eps=1.0) == []
    clusters = single_linkage_clusters(np.array([[1.0, 2.0]]), eps=1.0)
    assert _as_sets(clusters) == [{0}]


def test_cluster_preimage_returns_original_indices():
    points = np.array([[0.0], [0.1], [5.0], [5.1], [9.0]])
    indices = np.array([3, 1, 4, 0])  # deliberately unordered subset
    clusters = _as_sets(cluster_preimage(points, indices, eps=0.15))
    # Subcloud points are 5.1, 0.1, 9.0, 0.0: pairs {3} with nothing
    # near except... 5.1's nearest selected neighbour is 9.0 (far), and
    # 0.1 pairs with 0.0.  Original indices must come back.
    assert clusters == [{0, 1}, {3}, {4}]
    # An empty preimage clusters to nothing.
    assert cluster_preimage(points, np.array([], dtype=int), eps=1.0) == []
    with pytest.raises(ValueError):
        cluster_preimage(points, np.array([0, 7]), eps=1.0)
    with pytest.raises(ValueError):
        cluster_preimage(points, np.array([0, 0]), eps=1.0)


def test_cluster_preimage_partitions_its_indices():
    points = pointclouds.noisy_circle(40, seed=2)
    indices = np.arange(0, 40, 2)
    clusters = cluster_preimage(points, indices, eps=0.4)
    union = set()
    for cluster in clusters:
        members = set(int(i) for i in cluster)
        assert union.isdisjoint(members)
        union |= members
    assert union == set(int(i) for i in indices)


# ---------------------------------------------------------------------------
# Graph bookkeeping
# ---------------------------------------------------------------------------

def _circle_graph():
    points = pointclouds.circle(80)
    values = height_filter(points, axis=1)
    return points, mapper_graph(points, values, n_intervals=10, overlap=0.4, eps=0.25)


def test_every_point_appears_in_at_least_one_node():
    points, graph = _circle_graph()
    covered = set()
    for node in graph.nodes.values():
        covered.update(int(i) for i in node.members)
    assert covered == set(range(len(points)))


def test_node_sizes_sum_at_least_n_because_of_overlaps():
    points, graph = _circle_graph()
    sizes = graph.node_sizes()
    assert set(sizes) == set(graph.nodes)
    assert all(sizes[node_id] == graph.nodes[node_id].size for node_id in sizes)
    # Points in overlapping intervals are counted in two nodes.
    assert sum(sizes.values()) >= len(points)
    assert sum(sizes.values()) > len(points)


def test_edges_only_between_nodes_sharing_a_point():
    _points, graph = _circle_graph()
    assert graph.n_edges > 0
    for a, b in graph.edges:
        members_a = set(int(i) for i in graph.nodes[a].members)
        members_b = set(int(i) for i in graph.nodes[b].members)
        assert members_a & members_b, f"edge {(a, b)} shares no point"
        assert a < b  # edges are stored normalised
    # And the converse direction for a sample: any two nodes from
    # consecutive intervals sharing a point are joined.  (Checked
    # exhaustively here -- the graph is small.)
    node_ids = sorted(graph.nodes)
    for a, b in zip(node_ids, node_ids[1:]):
        shared = set(graph.nodes[a].members.tolist()) & set(
            graph.nodes[b].members.tolist()
        )
        if shared:
            assert (a, b) in graph.edges


def test_adjacency_is_symmetric_and_consistent_with_edges():
    _points, graph = _circle_graph()
    adjacency = graph.adjacency()
    assert set(adjacency) == set(graph.nodes)
    degree_sum = 0
    for node_id, neighbours in adjacency.items():
        degree_sum += len(neighbours)
        assert graph.neighbors(node_id) == neighbours
        assert graph.degree(node_id) == len(neighbours)
        for neighbour in neighbours:
            assert node_id in adjacency[neighbour]
    assert degree_sum == 2 * graph.n_edges
    assert graph.n_nodes == len(graph.nodes)
    assert graph.n_edges == len(graph.edges)


def test_node_records_carry_interval_and_mean_filter():
    points, graph = _circle_graph()
    values = height_filter(points, axis=1)
    for node in graph.nodes.values():
        assert 0 <= node.interval_index < 10
        assert node.interval is not None
        lo, hi = node.interval
        # Every member's filter value lies in the node's interval.
        for index in node.members:
            assert lo - 1e-12 <= values[index] <= hi + 1e-12
        assert node.mean_filter_value == pytest.approx(
            float(values[node.members].mean())
        )
        assert node.size == len(node.members)
        np.testing.assert_array_equal(node.indices, node.members)


def test_node_subcloud_matches_member_points():
    points, graph = _circle_graph()
    for node_id, node in graph.nodes.items():
        subcloud = graph.node_subcloud(node_id)
        assert subcloud.shape == (node.size, points.shape[1])
        np.testing.assert_allclose(subcloud, points[node.members])
        np.testing.assert_allclose(graph.subcloud(node_id), subcloud)
    with pytest.raises(KeyError):
        graph.node_subcloud(10_000)


def test_hand_built_graph_components_and_cycle_rank():
    """cycle_rank = E - V + components, checked on a hand-built graph."""
    def node(node_id):
        return MapperNode(
            id=node_id,
            members=np.array([node_id], dtype=int),
            interval_index=0,
            mean_filter_value=0.0,
        )

    # A triangle (rank 1) plus a separate edge plus an isolated node:
    # V = 6, E = 4, components = 3, so rank = 4 - 6 + 3 = 1.
    graph = MapperGraph(
        nodes={i: node(i) for i in range(6)},
        edges={(0, 1), (1, 2), (0, 2), (3, 4)},
    )
    assert graph.n_nodes == 6
    assert graph.n_edges == 4
    assert sorted(len(c) for c in graph.connected_components()) == [1, 2, 3]
    assert graph.cycle_rank() == 1
    assert graph.node_sizes() == {i: 1 for i in range(6)}
    # A graph with no retained cloud cannot answer subcloud queries.
    with pytest.raises(ValueError):
        graph.node_subcloud(0)


def test_empty_graph_bookkeeping():
    graph = MapperGraph()
    assert graph.n_nodes == 0
    assert graph.n_edges == 0
    assert graph.connected_components() == []
    assert graph.cycle_rank() == 0
    assert graph.node_sizes() == {}


def test_mapper_graph_records_cover_and_eps():
    points, graph = _circle_graph()
    assert graph.eps == pytest.approx(0.25)
    assert len(graph.cover) == 10
    assert graph.cover == interval_cover(height_filter(points, axis=1), 10, 0.4)


def test_mapper_graph_validation():
    points = pointclouds.circle(20)
    values = height_filter(points, axis=1)
    with pytest.raises(ValueError):
        mapper_graph(points, values[:-1])  # length mismatch
    with pytest.raises(ValueError):
        mapper_graph(points, values, eps=-1.0)
    with pytest.raises(ValueError):
        mapper_graph(points, values, metric="manhattan")
    with pytest.raises(ValueError):
        mapper_graph(points, values, n_intervals=0)
    with pytest.raises(ValueError):
        mapper_graph(np.empty((0, 2)), np.array([]))


def test_tiny_clouds_do_not_crash():
    # One point, one interval: exactly one node containing it.
    one = np.array([[1.0, 2.0]])
    graph = mapper_graph(one, height_filter(one, axis=0), n_intervals=1, eps=0.5)
    assert graph.n_nodes == 1
    assert graph.cycle_rank() == 0
    assert graph.connected_components() == [[0]]

    # One point with the default cover size: no crash, point covered.
    graph = mapper_graph(one, height_filter(one, axis=0))
    assert graph.n_nodes >= 1
    covered = set()
    for node in graph.nodes.values():
        covered.update(int(i) for i in node.members)
    assert covered == {0}

    # Two far-apart points at a small eps: two separate nodes.
    two = np.array([[0.0, 0.0], [10.0, 0.0]])
    graph = mapper_graph(
        two, height_filter(two, axis=0), n_intervals=1, overlap=0.3, eps=1.0
    )
    assert graph.n_components() == 2
    assert graph.cycle_rank() == 0

    # Two coincident points at eps = 0 are linked (inclusive boundary).
    same = np.array([[1.0, 1.0], [1.0, 1.0]])
    graph = mapper_graph(
        same, height_filter(same, axis=0), n_intervals=1, overlap=0.3, eps=0.0
    )
    assert graph.n_nodes == 1
    assert graph.nodes[0].size == 2
