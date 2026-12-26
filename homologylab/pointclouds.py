"""Seeded example point clouds with known topology."""

from __future__ import annotations

import numpy as np


def circle(n: int = 20, radius: float = 1.0) -> np.ndarray:
    """n equally spaced points on a circle: one H1 loop."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return radius * np.column_stack([np.cos(angles), np.sin(angles)])


def noisy_circle(n: int = 40, radius: float = 1.0, noise: float = 0.08,
                 seed: int = 7) -> np.ndarray:
    """Points near a circle with Gaussian noise: H1 loop plus noise bars."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, n)
    points = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    return points + rng.normal(0, noise, points.shape)


def two_clusters(n_per: int = 15, separation: float = 4.0, spread: float = 0.35,
                 seed: int = 3) -> np.ndarray:
    """Two Gaussian blobs: two H0 components at intermediate scales."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, spread, (n_per, 2))
    b = rng.normal(0, spread, (n_per, 2)) + np.array([separation, 0.0])
    return np.vstack([a, b])


def figure_eight(n: int = 40) -> np.ndarray:
    """A lemniscate: two H1 loops sharing a crossing."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([np.sin(t), np.sin(t) * np.cos(t)])


def sphere(n: int = 60, radius: float = 1.0, seed: int = 11) -> np.ndarray:
    """Uniform points on a 2-sphere: one H2 void (needs max_dim >= 2)."""
    rng = np.random.default_rng(seed)
    points = rng.normal(0, 1, (n, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    return radius * points


def torus(n: int = 80, big_radius: float = 2.0, small_radius: float = 0.8,
          seed: int = 5) -> np.ndarray:
    """Uniform points on a torus: two H1 loops and one H2 void."""
    rng = np.random.default_rng(seed)
    # Rejection-free parametrisation is not area-uniform; sample the tube
    # angle with density proportional to (R + r cos v) by rejection.
    u = rng.uniform(0, 2 * np.pi, n)
    v = np.empty(n)
    filled = 0
    while filled < n:
        cand = rng.uniform(0, 2 * np.pi, 2 * (n - filled))
        accept = rng.uniform(0, big_radius + small_radius, len(cand))
        keep = cand[accept < big_radius + small_radius * np.cos(cand)]
        take = min(len(keep), n - filled)
        v[filled:filled + take] = keep[:take]
        filled += take
    ring = big_radius + small_radius * np.cos(v)
    return np.column_stack([
        ring * np.cos(u),
        ring * np.sin(u),
        small_radius * np.sin(v),
    ])
