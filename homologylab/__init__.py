"""HomologyLab: simplicial complexes and persistent homology over GF(2).

Quick start
-----------
>>> import numpy as np
>>> from homologylab import pointclouds, persistence_pairs, longest_lived
>>> pairs = persistence_pairs(pointclouds.circle(20), max_dim=2)
>>> loop = longest_lived(pairs, dim=1)[0]
>>> round(loop.birth, 3), round(loop.death, 3)
(0.313, 1.782)
"""

from . import pointclouds
from .alpha import (
    alpha_complex_at,
    alpha_filtration,
    alpha_persistence,
    delaunay_triangulation,
)
from .complex import (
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
from .diagram import (
    bottleneck,
    diagram_points,
    longest_lived,
    persistence_entropy,
    total_persistence,
    wasserstein1,
)
from .filtration import (
    Filtration,
    PersistencePair,
    pairwise_distances,
    persistence_pairs,
    representative_cycle,
    rips_filtration,
    rips_filtration_streaming,
    stream_rips_blocks,
)
from .cubical import (
    CubicalFiltration,
    betti_at,
    cubical_filtration_values,
    cubical_persistence,
)
from .gf2 import matrix_rank_gf2, rank_gf2
from .mapper import (
    MapperGraph,
    density_filter,
    eccentricity_filter,
    height_filter,
    interval_cover,
    mapper_graph,
    pca_filter,
    radial_filter,
)
from .vineyards import (
    Trajectory,
    Vineyard,
    VineyardEvent,
    vineyard,
)
from .dtm import (
    distance_to_measure,
    dtm_filtration,
    dtm_persistence,
)
from .witness import (
    maxmin_landmarks,
    witness_filtration,
    witness_persistence,
)
from .statistics import (
    betti_curve,
    evaluate_landscapes,
    gram_matrix,
    landscape,
    landscape_distance,
    landscape_kernel,
    landscape_norm,
    persistence_image,
    persistence_image_kernel,
    silhouette,
    sliced_wasserstein,
    sliced_wasserstein_kernel,
    wasserstein,
)

__version__ = "1.1.0"

__all__ = [
    "CubicalFiltration",
    "Filtration",
    "MapperGraph",
    "PersistencePair",
    "SimplicialComplex",
    "Trajectory",
    "Vineyard",
    "VineyardEvent",
    "alpha_complex_at",
    "alpha_filtration",
    "alpha_persistence",
    "betti_at",
    "betti_curve",
    "bottleneck",
    "cubical_filtration_values",
    "cubical_persistence",
    "cycle_graph",
    "delaunay_triangulation",
    "density_filter",
    "diagram_points",
    "disjoint_union",
    "distance_to_measure",
    "dtm_filtration",
    "dtm_persistence",
    "eccentricity_filter",
    "evaluate_landscapes",
    "filled_triangle",
    "gram_matrix",
    "height_filter",
    "hollow_triangle",
    "interval_cover",
    "landscape",
    "landscape_distance",
    "landscape_kernel",
    "landscape_norm",
    "longest_lived",
    "mapper_graph",
    "matrix_rank_gf2",
    "maxmin_landmarks",
    "octahedron_boundary",
    "pairwise_distances",
    "pca_filter",
    "persistence_entropy",
    "persistence_image",
    "persistence_image_kernel",
    "persistence_pairs",
    "pointclouds",
    "radial_filter",
    "rank_gf2",
    "representative_cycle",
    "rips_filtration",
    "rips_filtration_streaming",
    "stream_rips_blocks",
    "silhouette",
    "sliced_wasserstein",
    "sliced_wasserstein_kernel",
    "solid_tetrahedron",
    "tetrahedron_boundary",
    "torus_grid",
    "total_persistence",
    "vineyard",
    "wasserstein",
    "wasserstein1",
    "witness_filtration",
    "witness_persistence",
]
