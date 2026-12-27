"""Benchmark: Vietoris-Rips persistence vs point-cloud size.

Times the full pipeline (filtration construction + GF(2) reduction) on
points sampled from a circle, for max_dim=1 and max_dim=2, and prints a
small table.  Each entry is the median of several runs after one warm-up
run, measured with time.perf_counter on whatever machine executes the
script.  The numbers are whatever they are: Rips filtrations grow
combinatorially (the number of simplices up to dimension d+1 is
O(n^(d+2))), so the table's point is to show where this teaching-scale
engine stops being comfortable, not to compete with Ripser.

Usage:  python benchmarks/benchmark_rips.py [--sizes 10,15,20] [--repeats 5]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from homologylab import persistence_pairs, pointclouds, rips_filtration  # noqa: E402


def time_one(points: np.ndarray, max_dim: int, repeats: int) -> tuple[float, int]:
    """Median wall time of one full persistence computation, in seconds.

    Also returns the number of simplices in the filtration so the growth
    of the input to the reduction is visible next to the time.
    """
    filtration = rips_filtration(points, max_dim=max_dim)
    n_simplices = len(filtration)
    filtration.persistence()  # warm-up: imports, caches, branch predictors
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        persistence_pairs(points, max_dim=max_dim)
        times.append(time.perf_counter() - start)
    return statistics.median(times), n_simplices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="10,15,20,25,30,40,50",
                        help="comma-separated point counts")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]

    print(f"{'n':>5} | {'simplices (d<=2)':>16} | {'max_dim=1':>10} | "
          f"{'simplices (d<=3)':>16} | {'max_dim=2':>10}")
    print("-" * 68)
    for n in sizes:
        points = pointclouds.noisy_circle(n, seed=42)
        t1, s1 = time_one(points, max_dim=1, repeats=args.repeats)
        t2, s2 = time_one(points, max_dim=2, repeats=args.repeats)
        print(f"{n:>5} | {s1:>16,} | {t1:>9.3f}s | {s2:>16,} | {t2:>9.3f}s")
    print()
    print("Median of", args.repeats, "runs after one warm-up run per size,")
    print("time.perf_counter, full pipeline (filtration + reduction).")


if __name__ == "__main__":
    main()
