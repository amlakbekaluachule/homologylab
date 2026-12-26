"""Reproduce every number quoted in the README.

Run from the repository root:  python examples/run_examples.py
"""

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from homologylab import (  # noqa: E402
    bottleneck,
    longest_lived,
    persistence_entropy,
    persistence_pairs,
    pointclouds,
    torus_grid,
    wasserstein1,
)


def fmt(pair):
    death = "inf" if pair.is_essential else f"{pair.death:.3f}"
    return f"({pair.birth:.3f}, {death})"


def report(name, points, max_dim, threshold):
    start = time.time()
    pairs = persistence_pairs(points, max_dim=max_dim, threshold=threshold)
    elapsed = time.time() - start
    print(f"\n{name}: {len(points)} points, max_dim={max_dim}, "
          f"threshold={threshold}  [{elapsed:.2f}s]")
    for dim in range(max_dim + 1):
        top = longest_lived(pairs, dim=dim, count=3)
        print(f"  H{dim} longest-lived: " + "  ".join(fmt(p) for p in top))
    return pairs


def main():
    torus = torus_grid(4, 4)
    print(f"Torus grid triangulation: f-vector {torus.f_vector()}, "
          f"chi = {torus.euler_characteristic()}, "
          f"Betti numbers {torus.betti_numbers()}")

    report("Circle", pointclouds.circle(20), max_dim=1, threshold=math.inf)
    report("Noisy circle", pointclouds.noisy_circle(), max_dim=1, threshold=2.0)
    report("Two clusters", pointclouds.two_clusters(), max_dim=1, threshold=math.inf)
    report("Figure eight", pointclouds.figure_eight(40), max_dim=1, threshold=1.0)
    report("Sphere", pointclouds.sphere(60), max_dim=2, threshold=1.2)
    report("Torus sample", pointclouds.torus(120), max_dim=2, threshold=1.6)

    clean = persistence_pairs(pointclouds.circle(20), max_dim=1)
    clusters = persistence_pairs(pointclouds.two_clusters(), max_dim=1)
    print(f"\nH1 diagram distances, circle vs two clusters: "
          f"bottleneck = {bottleneck(clean, clusters, dim=1):.3f}, "
          f"Wasserstein-1 = {wasserstein1(clean, clusters, dim=1):.3f}")
    print(f"H1 persistence entropy, noisy circle: "
          f"{persistence_entropy(persistence_pairs(pointclouds.noisy_circle(), max_dim=1, threshold=2.0), dim=1):.3f}")


if __name__ == "__main__":
    main()
