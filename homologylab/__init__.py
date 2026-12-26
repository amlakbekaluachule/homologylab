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
    rips_filtration,
)
from .gf2 import matrix_rank_gf2, rank_gf2

__version__ = "1.0.0"

__all__ = [
    "Filtration",
    "PersistencePair",
    "SimplicialComplex",
    "bottleneck",
    "cycle_graph",
    "diagram_points",
    "disjoint_union",
    "filled_triangle",
    "hollow_triangle",
    "longest_lived",
    "matrix_rank_gf2",
    "octahedron_boundary",
    "pairwise_distances",
    "persistence_entropy",
    "persistence_pairs",
    "pointclouds",
    "rank_gf2",
    "rips_filtration",
    "solid_tetrahedron",
    "tetrahedron_boundary",
    "torus_grid",
    "total_persistence",
    "wasserstein1",
]
