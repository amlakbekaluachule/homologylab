"""Streaming/chunked Rips construction must reproduce the batch path
exactly: identical filtration entries and identical persistence pair
multisets, for chunk sizes down to 1."""

import numpy as np
import pytest

from homologylab import pointclouds
from homologylab.filtration import (
    rips_filtration,
    rips_filtration_streaming,
    stream_rips_blocks,
)


def pair_multiset(pairs):
    return sorted((p.dim, p.birth, p.death) for p in pairs)


CLOUDS = [
    ("circle", pointclouds.circle(14), dict(max_dim=2, threshold=1.6)),
    ("two_circles", pointclouds.two_circles(10), dict(max_dim=1, threshold=1.5)),
    ("gaussian_clusters", pointclouds.two_clusters(8, seed=4),
     dict(max_dim=2, threshold=1.2)),
    ("random_gaussian", np.random.default_rng(3).normal(0, 1, (10, 3)),
     dict(max_dim=2, threshold=2.0)),
]


def duplicates_cloud():
    pts = pointclouds.circle(8)
    return np.vstack([pts, pts[:3]])  # exact duplicate points


@pytest.mark.parametrize("chunk_size", [1, 3, 17, 1024])
def test_streaming_matches_batch(chunk_size):
    for name, pts, kwargs in CLOUDS:
        batch = rips_filtration(pts, **kwargs)
        streamed = rips_filtration_streaming(pts, chunk_size=chunk_size, **kwargs)
        assert streamed.entries == batch.entries, f"{name} chunk={chunk_size}"
        assert pair_multiset(streamed.persistence()) == pair_multiset(
            batch.persistence()), f"{name} chunk={chunk_size}"


def test_streaming_with_duplicates_and_tiny_chunks():
    pts = duplicates_cloud()
    batch = rips_filtration(pts, max_dim=1, threshold=1.5)
    streamed = rips_filtration_streaming(pts, max_dim=1, threshold=1.5, chunk_size=1)
    assert streamed.entries == batch.entries
    assert pair_multiset(streamed.persistence()) == pair_multiset(batch.persistence())


def test_blocks_respect_chunk_size():
    pts = pointclouds.circle(12)
    blocks = list(stream_rips_blocks(pts, max_dim=1, chunk_size=5))
    assert len(blocks) > 1
    assert all(1 <= len(b) <= 5 for b in blocks[:-1])
    entries = [e for block in blocks for e in block]
    assert entries == rips_filtration(pts, max_dim=1).entries or \
        sorted(entries) == sorted(rips_filtration(pts, max_dim=1).entries)


def test_streaming_validation():
    pts = pointclouds.circle(6)
    with pytest.raises(ValueError):
        rips_filtration_streaming(pts, chunk_size=0)
    with pytest.raises(ValueError):
        list(stream_rips_blocks(pts, max_dim=-1))
    with pytest.raises(ValueError):
        rips_filtration_streaming(np.array([[0.0, np.nan]]))
