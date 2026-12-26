"""Linear algebra over GF(2), the field with two elements.

Homology in HomologyLab is computed with Z/2 coefficients, so signs in the
boundary operator vanish and every matrix entry is 0 or 1.  Columns are
stored as Python integers used as bitsets, which makes Gaussian elimination
fast enough for the complex sizes this package targets.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def columns_to_bitsets(matrix: np.ndarray) -> list[int]:
    """Convert a 0/1 matrix to a list of column bitsets (bit i = row i)."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        raise ValueError("expected a 2-D matrix")
    columns: list[int] = []
    for j in range(matrix.shape[1]):
        bits = 0
        for i in np.flatnonzero(matrix[:, j]):
            bits |= 1 << int(i)
        columns.append(bits)
    return columns


def bitsets_to_matrix(columns: Sequence[int], n_rows: int) -> np.ndarray:
    """Convert column bitsets back to a 0/1 numpy matrix."""
    matrix = np.zeros((n_rows, len(columns)), dtype=np.uint8)
    for j, bits in enumerate(columns):
        while bits:
            low = bits & -bits
            matrix[low.bit_length() - 1, j] = 1
            bits ^= low
    return matrix


def rank_gf2(columns: Iterable[int]) -> int:
    """Rank over GF(2) of a collection of column bitsets.

    Standard elimination keyed on the lowest set bit (the pivot).  Each
    column is reduced by previously stored pivot columns; a column that
    survives reduction is independent and becomes a new pivot.
    """
    pivots: dict[int, int] = {}
    rank = 0
    for column in columns:
        col = int(column)
        while col:
            pivot = (col & -col).bit_length() - 1
            if pivot in pivots:
                col ^= pivots[pivot]
            else:
                pivots[pivot] = col
                rank += 1
                break
    return rank


def matrix_rank_gf2(matrix: np.ndarray) -> int:
    """Rank over GF(2) of a 0/1 numpy matrix."""
    return rank_gf2(columns_to_bitsets(matrix))


def matmul_gf2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix product over GF(2) (used to verify d o d = 0 in tests)."""
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"shape mismatch: {a.shape} @ {b.shape}")
    return ((a.astype(np.int64) @ b.astype(np.int64)) % 2).astype(np.uint8)
