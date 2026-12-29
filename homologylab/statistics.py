"""Persistence statistics: landscapes, silhouettes, images, Wasserstein.

This module turns persistence diagrams into functional and vector
summaries that are stable under the bottleneck distance, following

* P. Bubenik, *Statistical topological data analysis using persistence
  landscapes*, JMLR 16 (2015) -- persistence landscapes;
* F. Chazal et al., *Stochastic convergence of persistence landscapes
  and silhouettes*, JMLR 16 (2015) -- persistence silhouettes;
* H. Adams et al., *Persistence images: a stable vector representation
  of persistent homology*, JMLR 18 (2017) -- persistence images;
* M. Carriere, M. Cuturi, S. Oudot, *Sliced Wasserstein kernel for
  persistence diagrams*, ICML 2017 -- the sliced Wasserstein distance
  and kernel.

Conventions
-----------
Functions take sequences of :class:`~homologylab.filtration.PersistencePair`
plus a dimension selector, mirroring :mod:`homologylab.diagram`.  Most
summaries also have a ``*_from_points`` variant taking raw ``(birth,
death)`` pairs, which is convenient in tests and for diagrams produced
outside this package.

Essential (infinite-death) classes are *excluded* from landscapes,
silhouettes and persistence images: a tent function for an interval of
infinite length is not a finite function and cannot be sampled or
integrated.  The Betti curve is the exception -- an essential class is
alive at every ``x >= birth``.  For the Wasserstein distance, essential
classes are handled exactly as in :mod:`homologylab.diagram`: the two
diagrams must contain the same number of them in the chosen dimension,
otherwise the distance is infinite, and they are otherwise ignored.

Numerical scope
---------------
Landscapes and silhouettes are piecewise-linear functions, so
:func:`evaluate_landscapes` and :func:`evaluate_silhouette` evaluate
them *exactly* at arbitrary points.  The grid-based constructors sample
those exact evaluations on a uniform grid.  Landscape norms and
distances are integrals of piecewise-linear functions; they are
computed by the trapezoid rule on a (by default fine) common grid and
are therefore numerical approximations, documented as such at each
function.  Persistence images evaluate a Gaussian kernel at pixel
centres, so the total mass of an image approximates -- but does not
exactly equal -- the sum of the point weights.  The general
``p``-Wasserstein distance, by contrast, is exact for small diagrams:
it is the Hungarian algorithm of :mod:`homologylab.diagram` applied to
the diagonal-augmented cost matrix raised to the power ``p``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

# np.trapz was removed in NumPy 2.0 in favour of np.trapezoid (identical semantics).
_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

from .diagram import _essential_count, _hungarian, bottleneck, diagram_points
from .filtration import PersistencePair

Point = tuple[float, float]

__all__ = [
    "betti_curve",
    "evaluate_landscapes",
    "evaluate_silhouette",
    "gram_matrix",
    "gram_matrix_from_points",
    "landscape",
    "landscape_distance",
    "landscape_distance_from_points",
    "landscape_from_points",
    "landscape_kernel",
    "landscape_kernel_from_points",
    "landscape_norm",
    "landscape_norm_from_points",
    "persistence_image",
    "persistence_image_from_points",
    "persistence_image_kernel",
    "persistence_image_kernel_from_points",
    "pixel_centers",
    "silhouette",
    "sliced_wasserstein",
    "sliced_wasserstein_from_points",
    "sliced_wasserstein_kernel",
    "sliced_wasserstein_kernel_from_points",
    "silhouette_from_points",
    "tent_value",
    "tent_values",
    "wasserstein",
    "weight_arctan",
    "weight_constant",
    "weight_linear",
]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_points(points: Sequence[Point]) -> list[Point]:
    """Coerce raw points to a list of finite ``(birth, death)`` floats.

    Raises ``ValueError`` for malformed points, non-finite coordinates
    (essential classes have no finite tent function, image or
    silhouette), and deaths before births.
    """
    cleaned: list[Point] = []
    for point in points:
        try:
            birth, death = float(point[0]), float(point[1])
        except (TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"not a (birth, death) pair: {point!r}") from exc
        if not (math.isfinite(birth) and math.isfinite(death)):
            raise ValueError(
                "points must be finite; essential (infinite-death) "
                "classes are excluded from these summaries"
            )
        if death < birth:
            raise ValueError(f"death {death} precedes birth {birth}")
        cleaned.append((birth, death))
    return cleaned


def _validate_resolution(resolution: int) -> int:
    """Validate a one-dimensional grid resolution (an int >= 2)."""
    if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)):
        raise ValueError("resolution must be an integer >= 2")
    if int(resolution) < 2:
        raise ValueError("resolution must be >= 2")
    return int(resolution)


def _validate_image_resolution(
    resolution: tuple[int, int],
) -> tuple[int, int]:
    """Validate a ``(nx, ny)`` image resolution, each entry >= 2."""
    try:
        nx, ny = resolution
    except (TypeError, ValueError) as exc:
        raise ValueError("resolution must be a (nx, ny) pair") from exc
    return _validate_resolution(nx), _validate_resolution(ny)


def _validate_k_max(k_max: int) -> int:
    if isinstance(k_max, bool) or not isinstance(k_max, (int, np.integer)):
        raise ValueError("k_max must be an integer >= 1")
    if int(k_max) < 1:
        raise ValueError("k_max must be >= 1")
    return int(k_max)


def _validate_range(
    value: tuple[float, float] | None, name: str
) -> tuple[float, float] | None:
    """Validate an optional ``(lo, hi)`` range with ``lo < hi``."""
    if value is None:
        return None
    try:
        lo, hi = float(value[0]), float(value[1])
    except (TypeError, IndexError, ValueError) as exc:
        raise ValueError(f"{name} must be a (lo, hi) pair") from exc
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{name} bounds must be finite")
    if not lo < hi:
        raise ValueError(f"{name} must satisfy lo < hi, got {value!r}")
    return (lo, hi)


def _validate_power(power: float) -> float:
    power = float(power)
    if not math.isfinite(power) or power < 0:
        raise ValueError("power must be a finite number >= 0")
    return power


def _validate_order(value: float, name: str) -> float:
    """Validate a Wasserstein order: a finite float >= 1, or ``inf``."""
    value = float(value)
    if math.isnan(value) or value < 1:
        raise ValueError(f"{name} must be >= 1 (or math.inf)")
    return value


def _as_ts(ts: Sequence[float] | np.ndarray) -> np.ndarray:
    """Coerce evaluation points to a finite one-dimensional array."""
    arr = np.asarray(ts, dtype=float)
    if arr.ndim != 1:
        raise ValueError("evaluation points must be one-dimensional")
    if not np.all(np.isfinite(arr)):
        raise ValueError("evaluation points must be finite")
    return arr


def _default_range(points: Sequence[Point]) -> tuple[float, float]:
    """Default filtration range: (min birth, max death) of the points.

    An empty diagram gets the unit interval; a degenerate span (all
    points equal) is widened by 0.5 on each side so grids are usable.
    """
    if not points:
        return (0.0, 1.0)
    lo = min(b for b, _ in points)
    hi = max(d for _, d in points)
    if hi <= lo:
        return (lo - 0.5, hi + 0.5)
    return (lo, hi)


def _grid(x_range: tuple[float, float] | None,
          points: Sequence[Point],
          resolution: int) -> np.ndarray:
    """Uniform grid of ``resolution`` points over the resolved range."""
    lo, hi = x_range if x_range is not None else _default_range(points)
    return np.linspace(lo, hi, resolution)


# ---------------------------------------------------------------------------
# Tent functions
# ---------------------------------------------------------------------------

def tent_value(point: Point, t: float | np.ndarray) -> float | np.ndarray:
    """Tent function of one interval, evaluated at ``t``.

    For an interval ``(b, d)`` the tent function is

        Lambda_{(b, d)}(t) = max(0, min(t - b, d - t)),

    a triangle supported on ``[b, d]``, rising with slope 1 from 0 at
    ``b`` to its peak ``(d - b) / 2`` at the midpoint ``(b + d) / 2``
    and falling with slope -1 back to 0 at ``d``.  ``t`` may be a scalar
    or an array; the return type follows.
    """
    birth, death = _validate_points([point])[0]
    arr = np.asarray(t, dtype=float)
    values = np.maximum(0.0, np.minimum(arr - birth, death - arr))
    if np.ndim(t) == 0:
        return float(values)
    return values


def tent_values(points: Sequence[Point], ts: Sequence[float]) -> np.ndarray:
    """Tent functions of many intervals: shape ``(len(points), len(ts))``.

    Row ``i`` is the tent function of ``points[i]`` sampled at ``ts``.
    This is the raw material for landscapes and silhouettes.
    """
    cleaned = _validate_points(points)
    grid = _as_ts(ts)
    if not cleaned:
        return np.zeros((0, len(grid)))
    births = np.array([b for b, _ in cleaned])[:, None]
    deaths = np.array([d for _, d in cleaned])[:, None]
    return np.maximum(0.0, np.minimum(grid[None, :] - births,
                                       deaths - grid[None, :]))


# ---------------------------------------------------------------------------
# Persistence landscapes (Bubenik)
# ---------------------------------------------------------------------------

def evaluate_landscapes(
    points: Sequence[Point],
    ts: Sequence[float],
    k_max: int | None = None,
) -> np.ndarray:
    """Exact persistence landscape of raw points at arbitrary ``ts``.

    The landscape is the sequence of functions

        lambda_k(t) = k-th largest value of {Lambda_{(b, d)}(t)},

    one row per ``k = 1..k_max`` (rows beyond the number of intervals
    are identically zero).  Because tent functions are piecewise linear
    this evaluation is *exact*: each entry is computed directly from the
    tent formula, with no grid interpolation.  Returns an array of
    shape ``(k_max, len(ts))``; ``k_max`` defaults to the number of
    points (at least 1, so an empty diagram yields one zero row).
    """
    cleaned = _validate_points(points)
    grid = _as_ts(ts)
    if k_max is None:
        k = max(1, len(cleaned))
    else:
        k = _validate_k_max(k_max)
    result = np.zeros((k, len(grid)))
    if not cleaned or len(grid) == 0:
        return result
    tents = tent_values(cleaned, grid)
    # Sort each column descending: row k-1 is the k-th largest tent.
    ordered = -np.sort(-tents, axis=0)
    rows = min(k, len(cleaned))
    result[:rows] = ordered[:rows]
    return result


def landscape_from_points(
    points: Sequence[Point],
    k_max: int = 5,
    resolution: int = 100,
    x_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Persistence landscape of raw points, sampled on a uniform grid.

    Returns ``(xs, values)`` with ``values`` of shape
    ``(k_max, len(xs))``; row ``k - 1`` is ``lambda_k`` sampled at
    ``xs``.  The samples are exact evaluations of the landscape (see
    :func:`evaluate_landscapes`) at the grid points.  The default
    ``x_range`` is ``(min birth, max death)`` of the points.
    """
    cleaned = _validate_points(points)
    k = _validate_k_max(k_max)
    res = _validate_resolution(resolution)
    rng = _validate_range(x_range, "x_range")
    xs = _grid(rng, cleaned, res)
    return xs, evaluate_landscapes(cleaned, xs, k_max=k)


def landscape(
    pairs: Sequence[PersistencePair],
    dim: int,
    k_max: int = 5,
    resolution: int = 100,
    x_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Persistence landscape of the pairs in one dimension.

    Essential classes are excluded (see the module docstring).  See
    :func:`landscape_from_points` for the return format.
    """
    points = diagram_points(pairs, dim)
    return landscape_from_points(points, k_max=k_max,
                                 resolution=resolution, x_range=x_range)


def _landscape_on_common_grid(
    points_a: Sequence[Point],
    points_b: Sequence[Point] | None,
    k_max: int,
    resolution: int,
    x_range: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Landscapes of one or two diagrams on a shared grid.

    The shared range is the union of both diagrams' ranges unless the
    caller supplies one, so distances compare the functions on the
    whole region where either is nonzero.
    """
    if x_range is not None:
        lo, hi = x_range
    elif points_b is None:
        lo, hi = _default_range(points_a)
    else:
        lo_a, hi_a = _default_range(points_a)
        lo_b, hi_b = _default_range(points_b)
        lo, hi = min(lo_a, lo_b), max(hi_a, hi_b)
    xs = np.linspace(lo, hi, resolution)
    values_a = evaluate_landscapes(points_a, xs, k_max=k_max)
    values_b = (None if points_b is None
                else evaluate_landscapes(points_b, xs, k_max=k_max))
    return xs, values_a, values_b


def landscape_norm_from_points(
    points: Sequence[Point],
    k_max: int = 5,
    resolution: int = 1001,
    x_range: tuple[float, float] | None = None,
) -> float:
    """L2 norm of the full landscape of raw points.

        ||lambda||_2 = sqrt( sum_k integral lambda_k(t)^2 dt ).

    Numerical scope: the integral is the trapezoid rule applied to
    exact landscape samples on a uniform grid of ``resolution`` points
    (fine by default).  Landscapes are piecewise linear, so the error
    shrinks quadratically as the grid refines; it is not an exact
    closed-form integral.
    """
    cleaned = _validate_points(points)
    k = _validate_k_max(k_max)
    res = _validate_resolution(resolution)
    rng = _validate_range(x_range, "x_range")
    xs, values, _ = _landscape_on_common_grid(cleaned, None, k, res, rng)
    integral = float(np.sum(_trapezoid(values ** 2, xs, axis=1)))
    return math.sqrt(max(integral, 0.0))


def landscape_norm(
    pairs: Sequence[PersistencePair],
    dim: int,
    k_max: int = 5,
    resolution: int = 1001,
    x_range: tuple[float, float] | None = None,
) -> float:
    """L2 norm of the landscape of the pairs in one dimension.

    Essential classes are excluded.  See
    :func:`landscape_norm_from_points` for the numerical scope.
    """
    points = diagram_points(pairs, dim)
    return landscape_norm_from_points(points, k_max=k_max,
                                      resolution=resolution,
                                      x_range=x_range)


def landscape_distance_from_points(
    points_a: Sequence[Point],
    points_b: Sequence[Point],
    k_max: int = 5,
    resolution: int = 1001,
    x_range: tuple[float, float] | None = None,
) -> float:
    """L2 distance between the landscapes of two raw diagrams.

        d(lambda, mu) = sqrt( sum_k integral (lambda_k - mu_k)^2 dt ),

    computed by the trapezoid rule on a common grid spanning both
    diagrams (see :func:`landscape_norm_from_points` for the numerical
    scope).  Identical diagrams give exactly 0.
    """
    cleaned_a = _validate_points(points_a)
    cleaned_b = _validate_points(points_b)
    k = _validate_k_max(k_max)
    res = _validate_resolution(resolution)
    rng = _validate_range(x_range, "x_range")
    xs, values_a, values_b = _landscape_on_common_grid(
        cleaned_a, cleaned_b, k, res, rng)
    assert values_b is not None
    integral = float(np.sum(_trapezoid((values_a - values_b) ** 2, xs, axis=1)))
    return math.sqrt(max(integral, 0.0))


def landscape_distance(
    pairs_a: Sequence[PersistencePair],
    pairs_b: Sequence[PersistencePair],
    dim: int,
    k_max: int = 5,
    resolution: int = 1001,
    x_range: tuple[float, float] | None = None,
) -> float:
    """L2 distance between landscapes of two diagrams in one dimension.

    Essential classes are excluded from both landscapes.  See
    :func:`landscape_distance_from_points`.
    """
    points_a = diagram_points(pairs_a, dim)
    points_b = diagram_points(pairs_b, dim)
    return landscape_distance_from_points(points_a, points_b, k_max=k_max,
                                          resolution=resolution,
                                          x_range=x_range)


# ---------------------------------------------------------------------------
# Diagram kernels (positive-definite, by construction)
# ---------------------------------------------------------------------------

def landscape_kernel_from_points(
    points_a: Sequence[Point],
    points_b: Sequence[Point],
    k_max: int = 5,
    resolution: int = 1001,
    x_range: tuple[float, float] | None = None,
) -> float:
    """Landscape L2 kernel: ``k(A, B) = sum_k int lambda^A_k lambda^B_k``.

    This is a genuine positive-definite kernel: it is the L2 inner
    product of the two diagrams' landscape functions, i.e. an inner
    product under the feature map ``A -> lambda_A`` into L2, and inner
    products are always positive-definite kernels.  In particular
    ``k(A, A) = ||lambda_A||_2^2`` (see :func:`landscape_norm`) and
    Cauchy-Schwarz bounds ``k(A, B)``.  The integral is the trapezoid
    rule on a common grid spanning both diagrams (same numerical
    scope as :func:`landscape_norm_from_points`).
    """
    cleaned_a = _validate_points(points_a)
    cleaned_b = _validate_points(points_b)
    k = _validate_k_max(k_max)
    res = _validate_resolution(resolution)
    rng = _validate_range(x_range, "x_range")
    xs, values_a, values_b = _landscape_on_common_grid(
        cleaned_a, cleaned_b, k, res, rng)
    assert values_b is not None
    return float(np.sum(_trapezoid(values_a * values_b, xs, axis=1)))


def landscape_kernel(
    pairs_a: Sequence[PersistencePair],
    pairs_b: Sequence[PersistencePair],
    dim: int,
    k_max: int = 5,
    resolution: int = 1001,
    x_range: tuple[float, float] | None = None,
) -> float:
    """Landscape L2 kernel between two diagrams in one dimension.

    Essential classes are excluded.  See
    :func:`landscape_kernel_from_points`.
    """
    return landscape_kernel_from_points(
        diagram_points(pairs_a, dim), diagram_points(pairs_b, dim),
        k_max=k_max, resolution=resolution, x_range=x_range)


def _shared_image(
    points: Sequence[Point],
    combined: Sequence[Point],
    resolution: tuple[int, int],
    spread: float | None,
    weight: str,
) -> np.ndarray:
    """Persistence image of ``points`` on the ranges/spread resolved
    from ``combined`` (the union of the diagrams being compared), so
    images that are compared live on identical pixels."""
    resolved_x, resolved_y = _image_ranges(combined, None, None)
    if spread is None:
        sigma = 0.1 * max(resolved_x[1] - resolved_x[0],
                          resolved_y[1] - resolved_y[0])
    else:
        sigma = float(spread)
    return persistence_image_from_points(
        points, resolution=resolution, spread=sigma, weight=weight,
        x_range=resolved_x, y_range=resolved_y)


def persistence_image_kernel_from_points(
    points_a: Sequence[Point],
    points_b: Sequence[Point],
    sigma: float = 1.0,
    resolution: tuple[int, int] = (20, 20),
    spread: float | None = None,
    weight: str = "arctan",
) -> float:
    """Persistence-image Gaussian kernel.

        k(A, B) = exp(-||PI(A) - PI(B)||_F^2 / (2 sigma^2)),

    where both persistence images are computed on a *shared* pixel
    grid and with a shared smoothing ``spread`` (resolved from the
    union of the two diagrams), so the Frobenius difference is
    meaningful.  This is a genuine positive-definite kernel: it is
    the Gaussian (RBF) kernel applied to the finite-dimensional
    vector representation ``A -> PI(A)``, and the Gaussian kernel on
    a vector space is positive-definite.  In particular
    ``k(A, A) = 1`` and ``0 < k(A, B) <= 1``.
    """
    cleaned_a = _validate_points(points_a)
    cleaned_b = _validate_points(points_b)
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a positive finite number")
    combined = cleaned_a + cleaned_b
    image_a = _shared_image(cleaned_a, combined, resolution, spread, weight)
    image_b = _shared_image(cleaned_b, combined, resolution, spread, weight)
    sq_dist = float(np.sum((image_a - image_b) ** 2))
    return math.exp(-sq_dist / (2.0 * sigma ** 2))


def persistence_image_kernel(
    pairs_a: Sequence[PersistencePair],
    pairs_b: Sequence[PersistencePair],
    dim: int,
    sigma: float = 1.0,
    resolution: tuple[int, int] = (20, 20),
    spread: float | None = None,
    weight: str = "arctan",
) -> float:
    """Persistence-image Gaussian kernel between diagrams in one
    dimension.  Essential classes are excluded.  See
    :func:`persistence_image_kernel_from_points`."""
    return persistence_image_kernel_from_points(
        diagram_points(pairs_a, dim), diagram_points(pairs_b, dim),
        sigma=sigma, resolution=resolution, spread=spread, weight=weight)


_KERNEL_NAMES = ("landscape", "image", "sliced")


def gram_matrix_from_points(
    diagrams: Sequence[Sequence[Point]],
    kernel: str = "landscape",
    **kwargs,
) -> np.ndarray:
    """Gram matrix of raw diagrams under a diagram kernel.

    ``kernel`` is ``'landscape'`` (:func:`landscape_kernel_from_points`),
    ``'image'`` (:func:`persistence_image_kernel_from_points`) or
    ``'sliced'`` (:func:`sliced_wasserstein_kernel_from_points`);
    extra keyword arguments are forwarded to the kernel.  The matrix
    is symmetric by construction (only the upper triangle is computed)
    and positive semidefinite up to numerical error, because all three
    kernels are positive-definite.
    """
    if kernel not in _KERNEL_NAMES:
        raise ValueError(f"kernel must be one of {_KERNEL_NAMES}, got {kernel!r}")
    cleaned = [_validate_points(d) for d in diagrams]
    fn = {"landscape": landscape_kernel_from_points,
          "image": persistence_image_kernel_from_points,
          "sliced": sliced_wasserstein_kernel_from_points}[kernel]
    n = len(cleaned)
    gram = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            gram[i, j] = gram[j, i] = fn(cleaned[i], cleaned[j], **kwargs)
    return gram


def gram_matrix(
    diagrams: Sequence[Sequence[PersistencePair]],
    dim: int,
    kernel: str = "landscape",
    **kwargs,
) -> np.ndarray:
    """Gram matrix of persistence diagrams (pair lists) in one
    dimension, under the ``'landscape'``, ``'image'`` or ``'sliced'``
    kernel.  Essential classes are excluded.  See
    :func:`gram_matrix_from_points`.
    """
    points = [diagram_points(d, dim) for d in diagrams]
    return gram_matrix_from_points(points, kernel=kernel, **kwargs)


# ---------------------------------------------------------------------------
# Persistence silhouette (Chazal et al.)
# ---------------------------------------------------------------------------

def _silhouette_weights(points: Sequence[Point], power: float) -> np.ndarray:
    """Silhouette weights ``persistence ** power``.

    With ``power == 0`` every interval weighs 1 (including zero-length
    intervals, whose tent function vanishes anyway), giving the plain
    average of the tent functions.
    """
    persistences = np.array([d - b for b, d in points], dtype=float)
    if power == 0.0:
        return np.ones_like(persistences)
    return persistences ** power


def evaluate_silhouette(
    points: Sequence[Point],
    ts: Sequence[float],
    power: float = 1.0,
) -> np.ndarray:
    """Exact persistence silhouette of raw points at arbitrary ``ts``.

    The silhouette is the weighted average of the tent functions,

        phi(t) = sum_i w_i Lambda_i(t) / sum_i w_i,
        w_i = persistence_i ** power,

    evaluated exactly from the tent formula.  An empty diagram (or one
    whose total weight is zero) gives zeros.
    """
    cleaned = _validate_points(points)
    checked_power = _validate_power(power)
    grid = _as_ts(ts)
    if not cleaned:
        return np.zeros(len(grid))
    weights = _silhouette_weights(cleaned, checked_power)
    total = float(np.sum(weights))
    if total <= 0.0:
        return np.zeros(len(grid))
    tents = tent_values(cleaned, grid)
    return (weights @ tents) / total


def silhouette_from_points(
    points: Sequence[Point],
    power: float = 1.0,
    resolution: int = 100,
    x_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Persistence silhouette of raw points on a uniform grid.

    Returns ``(xs, values)``; the samples are exact evaluations (see
    :func:`evaluate_silhouette`).  The default ``x_range`` is
    ``(min birth, max death)``; an empty diagram gives zeros.
    """
    cleaned = _validate_points(points)
    checked_power = _validate_power(power)
    res = _validate_resolution(resolution)
    rng = _validate_range(x_range, "x_range")
    xs = _grid(rng, cleaned, res)
    return xs, evaluate_silhouette(cleaned, xs, power=checked_power)


def silhouette(
    pairs: Sequence[PersistencePair],
    dim: int,
    power: float = 1.0,
    resolution: int = 100,
    x_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Persistence silhouette of the pairs in one dimension.

    Essential classes are excluded.  See :func:`silhouette_from_points`.
    """
    points = diagram_points(pairs, dim)
    return silhouette_from_points(points, power=power,
                                  resolution=resolution, x_range=x_range)


# ---------------------------------------------------------------------------
# Persistence images (Adams et al.)
# ---------------------------------------------------------------------------

def weight_constant(persistence: float | np.ndarray):
    """Constant image weight: ``w(p) = 1`` for every persistence ``p``."""
    return np.ones_like(np.asarray(persistence, dtype=float)) \
        if np.ndim(persistence) else 1.0


def weight_linear(persistence: float | np.ndarray,
                  max_persistence: float | None = None):
    """Linear image weight: ``w(p) = p / max_persistence``.

    Without ``max_persistence`` the unnormalised weight ``w(p) = p`` is
    returned.  Inside a persistence image the diagram's own maximum
    persistence is used, so the longest-lived point weighs 1.
    """
    values = np.asarray(persistence, dtype=float)
    if max_persistence is not None:
        if float(max_persistence) <= 0:
            raise ValueError("max_persistence must be positive")
        values = values / float(max_persistence)
    if np.ndim(persistence) == 0:
        return float(values)
    return values


def weight_arctan(persistence: float | np.ndarray):
    """Arctan image weight: ``w(p) = arctan(p)``.

    A bounded, increasing weighting in the spirit of Adams et al.
    (who use ``arctan(C * p)``): short-lived points are down-weighted
    smoothly and the weight saturates at ``pi / 2``.
    """
    values = np.arctan(np.asarray(persistence, dtype=float))
    if np.ndim(persistence) == 0:
        return float(values)
    return values


_WEIGHT_NAMES = ("arctan", "linear", "constant")


def _point_weights(points: Sequence[Point], weight: str) -> np.ndarray:
    """Per-point image weights for a named weighting scheme."""
    if weight not in _WEIGHT_NAMES:
        raise ValueError(
            f"weight must be one of {_WEIGHT_NAMES}, got {weight!r}")
    persistences = np.array([d - b for b, d in points], dtype=float)
    if weight == "constant":
        return np.ones(len(points))
    if weight == "linear":
        max_p = float(np.max(persistences)) if len(points) else 0.0
        if max_p <= 0.0:
            return np.zeros(len(points))
        return persistences / max_p
    return np.arctan(persistences)


def pixel_centers(
    value_range: tuple[float, float], count: int
) -> np.ndarray:
    """Centres of ``count`` equal pixels spanning ``value_range``."""
    lo, hi = _validate_range(value_range, "value_range")  # type: ignore[arg-type]
    assert lo is not None and hi is not None
    n = _validate_resolution(count) if count != 1 else 1
    edges = np.linspace(lo, hi, n + 1)
    return 0.5 * (edges[:-1] + edges[1:])


def _image_ranges(
    points: Sequence[Point],
    x_range: tuple[float, float] | None,
    y_range: tuple[float, float] | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Resolve birth / persistence ranges for a persistence image.

    Defaults come from the transformed points ``(birth, persistence)``;
    degenerate spans are widened by 0.5 on each side.
    """
    if points:
        births = [b for b, _ in points]
        persistences = [d - b for b, d in points]
        default_x = (min(births), max(births))
        default_y = (min(persistences), max(persistences))
    else:
        default_x = default_y = (0.0, 1.0)

    def widen(rng: tuple[float, float]) -> tuple[float, float]:
        lo, hi = rng
        return (lo - 0.5, hi + 0.5) if hi <= lo else (lo, hi)

    resolved_x = widen(x_range if x_range is not None else default_x)
    resolved_y = widen(y_range if y_range is not None else default_y)
    return resolved_x, resolved_y


def persistence_image_from_points(
    points: Sequence[Point],
    resolution: tuple[int, int] = (20, 20),
    spread: float | None = None,
    weight: str = "arctan",
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Persistence image of raw points.

    Each point ``(b, d)`` is first transformed to birth-persistence
    coordinates ``(b, d - b)``.  The image is the weighted sum of
    isotropic Gaussian kernels centred at the transformed points,

        I(x, y) = sum_i w_i * N((x, y); (b_i, p_i), spread^2 I),

    where ``N`` is the two-dimensional Gaussian density and ``w_i`` is
    the point's weight under the chosen ``weight`` scheme
    (``'arctan'``, ``'linear'`` or ``'constant'``; see the
    ``weight_*`` functions).

    The result has shape ``(ny, nx)`` for ``resolution = (nx, ny)``:
    columns run over birth, rows over persistence, both ascending, and
    entry ``[i, j]`` is the density at the centre of pixel ``(j, i)``
    (see :func:`pixel_centers`).

    Discretisation: the kernel is *evaluated* at pixel centres, not
    integrated over pixels, so ``image.sum() * dx * dy`` approximates
    the total weight ``sum_i w_i`` up to kernel mass falling outside
    the plotted ranges and the pixel-centre quadrature error.  Both
    errors shrink with a wider range and a finer grid.  ``spread``
    (the Gaussian standard deviation) defaults to one tenth of the
    larger of the two plotted spans.
    """
    cleaned = _validate_points(points)
    nx, ny = _validate_image_resolution(resolution)
    checked_x = _validate_range(x_range, "x_range")
    checked_y = _validate_range(y_range, "y_range")
    weights = _point_weights(cleaned, weight)
    resolved_x, resolved_y = _image_ranges(cleaned, checked_x, checked_y)
    if spread is None:
        sigma = 0.1 * max(resolved_x[1] - resolved_x[0],
                          resolved_y[1] - resolved_y[0])
    else:
        sigma = float(spread)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("spread must be a positive finite number")
    image = np.zeros((ny, nx))
    if not cleaned:
        return image
    xs = pixel_centers(resolved_x, nx)
    ys = pixel_centers(resolved_y, ny)
    grid_x, grid_y = np.meshgrid(xs, ys)
    norm = 1.0 / (2.0 * math.pi * sigma ** 2)
    for (birth, death), w in zip(cleaned, weights):
        if w == 0.0:
            continue
        sq_dist = (grid_x - birth) ** 2 + (grid_y - (death - birth)) ** 2
        image += w * norm * np.exp(-sq_dist / (2.0 * sigma ** 2))
    return image


def persistence_image(
    pairs: Sequence[PersistencePair],
    dim: int,
    resolution: tuple[int, int] = (20, 20),
    spread: float | None = None,
    weight: str = "arctan",
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Persistence image of the pairs in one dimension.

    Essential classes are excluded.  See
    :func:`persistence_image_from_points` for coordinates, orientation
    and the discretisation note.
    """
    points = diagram_points(pairs, dim)
    return persistence_image_from_points(
        points, resolution=resolution, spread=spread, weight=weight,
        x_range=x_range, y_range=y_range)


# ---------------------------------------------------------------------------
# Betti curve
# ---------------------------------------------------------------------------

def betti_curve(
    pairs: Sequence[PersistencePair],
    dim: int,
    xs: Sequence[float],
) -> np.ndarray:
    """Betti curve: number of classes alive at each ``x`` in ``xs``.

    A finite interval ``[birth, death)`` counts as alive for
    ``birth <= x < death``; an essential class counts as alive for
    every ``x >= birth``.  Returns an integer array of ``len(xs)``.
    """
    grid = _as_ts(xs)
    counts = np.zeros(len(grid), dtype=int)
    for pair in pairs:
        if pair.dim != dim:
            continue
        if pair.is_essential:
            counts += (grid >= pair.birth)
        else:
            counts += (grid >= pair.birth) & (grid < pair.death)
    return counts


# ---------------------------------------------------------------------------
# General p-Wasserstein distance
# ---------------------------------------------------------------------------

def _lq_ground_cost(a: Point, b: Point, q: float) -> float:
    """Lq distance between two diagram points (q = inf gives L-inf)."""
    db = abs(a[0] - b[0])
    dd = abs(a[1] - b[1])
    if math.isinf(q):
        return max(db, dd)
    return (db ** q + dd ** q) ** (1.0 / q)


def _lq_diagonal_cost(point: Point, q: float) -> float:
    """Lq distance from a point to the diagonal.

    The closest diagonal point to ``(b, d)`` is the midpoint
    ``((b + d) / 2, (b + d) / 2)``, at Lq distance
    ``(d - b) * 2 ** (1 / q - 1)``; for ``q = inf`` this is the
    familiar ``(d - b) / 2``.
    """
    persistence = point[1] - point[0]
    if math.isinf(q):
        return persistence / 2.0
    return persistence * 2.0 ** (1.0 / q - 1.0)


def _augmented_cost_matrix_lq(
    a: Sequence[Point], b: Sequence[Point], q: float
) -> list[list[float]]:
    """Diagonal-augmented cost matrix under the Lq ground metric.

    Layout mirrors :mod:`homologylab.diagram`: points of ``a`` against
    points of ``b``, each point against its own diagonal slot at the
    diagonal cost (other diagonal slots forbidden), diagonal against
    diagonal at zero cost.
    """
    n, m = len(a), len(b)
    size = n + m
    cost = [[0.0] * size for _ in range(size)]
    for i in range(n):
        for j in range(m):
            cost[i][j] = _lq_ground_cost(a[i], b[j], q)
        for j in range(n):
            cost[i][m + j] = _lq_diagonal_cost(a[i], q) if j == i else math.inf
    for i in range(m):
        for j in range(m):
            cost[n + i][j] = _lq_diagonal_cost(b[j], q) if j == i else math.inf
    return cost


def _has_perfect_matching(cost: list[list[float]], limit: float) -> bool:
    """True iff a perfect matching exists using edges of cost <= limit.

    Kuhn's augmenting-path algorithm; used only for the ``p = inf``
    (bottleneck-style) case of :func:`wasserstein`.
    """
    n = len(cost)
    match_to_row = [-1] * n

    def augment(row: int, seen: list[bool]) -> bool:
        for col in range(n):
            if seen[col] or cost[row][col] > limit:
                continue
            seen[col] = True
            if match_to_row[col] == -1 or augment(match_to_row[col], seen):
                match_to_row[col] = row
                return True
        return False

    return all(augment(row, [False] * n) for row in range(n))


def _bottleneck_lq(a: Sequence[Point], b: Sequence[Point], q: float) -> float:
    """Bottleneck distance under the Lq ground metric, by binary search."""
    if not a and not b:
        return 0.0
    cost = _augmented_cost_matrix_lq(a, b, q)
    candidates = sorted({c for row in cost for c in row if math.isfinite(c)})
    lo, hi = 0, len(candidates) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _has_perfect_matching(cost, candidates[mid]):
            hi = mid
        else:
            lo = mid + 1
    return candidates[lo]


def wasserstein(
    pairs_a: Sequence[PersistencePair],
    pairs_b: Sequence[PersistencePair],
    dim: int,
    p: float = 2,
    q: float = 2,
) -> float:
    """General ``p``-Wasserstein distance between diagrams.

    Points are matched (allowing matches to the diagonal) minimising

        W_p = ( min over matchings of sum of cost ** p ) ** (1 / p),

    where the cost of matching two points is their Lq distance and the
    cost of matching a point ``(b, d)`` to the diagonal is its Lq
    distance to the diagonal, ``(d - b) * 2 ** (1 / q - 1)`` (for
    ``q = inf``, ``(d - b) / 2``).  For finite ``p`` the optimum is
    computed exactly with the Hungarian algorithm (reused from
    :mod:`homologylab.diagram`) on the entrywise ``p``-th power of the
    augmented cost matrix.  Special cases: ``p = 1, q = inf`` is
    :func:`homologylab.diagram.wasserstein1`, and ``p = inf`` is the
    bottleneck distance under the Lq ground metric -- for ``q = inf``
    it delegates to :func:`homologylab.diagram.bottleneck` and agrees
    with it exactly.

    Essential classes must agree in count, otherwise the distance is
    infinite; they are otherwise ignored.  ``p`` and ``q`` must each
    be >= 1 or ``math.inf``.
    """
    checked_p = _validate_order(p, "p")
    checked_q = _validate_order(q, "q")
    if _essential_count(pairs_a, dim) != _essential_count(pairs_b, dim):
        return math.inf
    a = diagram_points(pairs_a, dim)
    b = diagram_points(pairs_b, dim)
    if not a and not b:
        return 0.0
    if math.isinf(checked_p):
        if math.isinf(checked_q):
            return bottleneck(pairs_a, pairs_b, dim)
        return _bottleneck_lq(a, b, checked_q)
    cost = _augmented_cost_matrix_lq(a, b, checked_q)
    powered = [[c ** checked_p for c in row] for row in cost]
    total = _hungarian(powered)
    return total ** (1.0 / checked_p)


# ---------------------------------------------------------------------------
# Sliced Wasserstein distance and kernel (Carriere, Cuturi, Oudot)
# ---------------------------------------------------------------------------

def _validate_n_directions(n_directions: int) -> int:
    if (isinstance(n_directions, bool)
            or not isinstance(n_directions, (int, np.integer))):
        raise ValueError("n_directions must be an integer >= 1")
    if int(n_directions) < 1:
        raise ValueError("n_directions must be >= 1")
    return int(n_directions)


def _projected_augmented(
    points_a: list[Point],
    points_b: list[Point],
    cos_t: float,
    sin_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sorted 1D projections of the diagonally augmented diagrams.

    Diagram A contributes its own points plus the diagonal projections
    of B's points, and vice versa, so both multisets have
    ``len(a) + len(b)`` elements and the 1D Wasserstein distance
    between equal-cardinality multisets applies.  A point ``(b, d)``
    projects to ``b cos + d sin``; its diagonal projection
    ``((b + d) / 2, (b + d) / 2)`` projects to
    ``(b + d) / 2 * (cos + sin)``.
    """
    def proj(points: list[Point]) -> np.ndarray:
        if not points:
            return np.empty(0)
        arr = np.asarray(points, dtype=float)
        return arr[:, 0] * cos_t + arr[:, 1] * sin_t

    def diag_proj(points: list[Point]) -> np.ndarray:
        if not points:
            return np.empty(0)
        arr = np.asarray(points, dtype=float)
        return 0.5 * (arr[:, 0] + arr[:, 1]) * (cos_t + sin_t)

    augmented_a = np.sort(np.concatenate([proj(points_a),
                                          diag_proj(points_b)]))
    augmented_b = np.sort(np.concatenate([proj(points_b),
                                          diag_proj(points_a)]))
    return augmented_a, augmented_b


def sliced_wasserstein_from_points(
    points_a: Sequence[Point],
    points_b: Sequence[Point],
    p: float = 2,
    n_directions: int = 50,
) -> float:
    """Sliced Wasserstein distance between two raw diagrams.

    The diagrams are projected onto ``n_directions`` lines through
    the origin, at angles ``theta_j = pi * j / n_directions`` in
    ``[0, pi)``; on each line the exact 1D ``p``-Wasserstein distance
    between the diagonally augmented projected multisets is computed
    (sorted matching), and the result is

        SW_p = ( (1/M) * sum_j W_p(theta_j) ** p ) ** (1 / p).

    This is a Monte-Carlo-free quadrature of the sliced Wasserstein
    integral of Carriere-Cuturi-Oudot: the value is a discretised
    average over directions, *not* the exact (Hungarian) Wasserstein
    distance of :func:`wasserstein`, and it does not use the
    L-infinity ground metric.  Two checks tie it to the exact
    distance on simple diagrams (both pinned in the test suite):

    * ``SW_p(A, A) = 0``, like any distance;
    * for a single-point diagram ``A = {(b, d)}`` against the empty
      diagram, ``SW_2(A, empty) = (d - b) / 2`` *exactly* (for any
      ``n_directions >= 3``): the squared projection of the
      point-to-diagonal vector averages to ``((d - b) / 2) ** 2``
      over a full half-turn.  This equals the exact Wasserstein
      distance of the point to the empty diagram under the
      L-infinity ground metric used by
      :mod:`homologylab.diagram`.  For general diagrams the sliced
      and exact distances are different quantities and are not
      claimed to agree.

    Essential classes are excluded, as everywhere in this module
    (the raw-points input cannot represent them anyway).
    """
    cleaned_a = _validate_points(points_a)
    cleaned_b = _validate_points(points_b)
    checked_p = _validate_order(p, "p")
    m = _validate_n_directions(n_directions)
    if not cleaned_a and not cleaned_b:
        return 0.0
    total = 0.0
    for j in range(m):
        theta = math.pi * j / m
        sorted_a, sorted_b = _projected_augmented(
            cleaned_a, cleaned_b, math.cos(theta), math.sin(theta))
        diffs = np.abs(sorted_a - sorted_b)
        total += float(np.mean(diffs ** checked_p))
    return (total / m) ** (1.0 / checked_p)


def sliced_wasserstein(
    pairs_a: Sequence[PersistencePair],
    pairs_b: Sequence[PersistencePair],
    dim: int,
    p: float = 2,
    n_directions: int = 50,
) -> float:
    """Sliced Wasserstein distance between diagrams in one dimension.

    Essential classes are excluded.  See
    :func:`sliced_wasserstein_from_points` for the definition and
    its exact relationship to the Hungarian Wasserstein distance.
    """
    return sliced_wasserstein_from_points(
        diagram_points(pairs_a, dim), diagram_points(pairs_b, dim),
        p=p, n_directions=n_directions)


def sliced_wasserstein_kernel_from_points(
    points_a: Sequence[Point],
    points_b: Sequence[Point],
    sigma: float = 1.0,
    p: float = 1,
    n_directions: int = 50,
) -> float:
    """Sliced Wasserstein kernel: ``exp(-SW_p ** p / (2 sigma ** 2))``.

    The default ``p = 1`` is the Laplace form ``exp(-SW_1 / 2s^2)`` --
    the kernel of Carriere, Cuturi & Oudot (2017), who prove the
    sliced 1-Wasserstein distance is conditionally negative definite,
    which makes this kernel positive-definite.  The test suite
    verifies positive-semidefiniteness of Gram matrices over seeded
    random diagram sets numerically (smallest eigenvalue >= -1e-8).

    Honest warning for ``p = 2``: the Gaussian form
    ``exp(-SW_2^2 / 2s^2)`` is *not* positive-definite in general --
    on a seeded random diagram set in the test suite its Gram matrix
    has smallest eigenvalue about -0.013.  It is still a symmetric
    similarity in (0, 1] with ``k(A, A) = 1``, but do not feed it to
    a solver that assumes a PSD kernel.  Use ``p = 1`` (the default)
    when positive-definiteness matters.
    """
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a positive finite number")
    checked_p = _validate_order(p, "p")
    sw = sliced_wasserstein_from_points(
        points_a, points_b, p=checked_p, n_directions=n_directions)
    return math.exp(-(sw ** checked_p) / (2.0 * sigma ** 2))


def sliced_wasserstein_kernel(
    pairs_a: Sequence[PersistencePair],
    pairs_b: Sequence[PersistencePair],
    dim: int,
    sigma: float = 1.0,
    p: float = 1,
    n_directions: int = 50,
) -> float:
    """Sliced Wasserstein kernel between diagrams in one dimension.

    Essential classes are excluded.  See
    :func:`sliced_wasserstein_kernel_from_points`.
    """
    return sliced_wasserstein_kernel_from_points(
        diagram_points(pairs_a, dim), diagram_points(pairs_b, dim),
        sigma=sigma, p=p, n_directions=n_directions)
