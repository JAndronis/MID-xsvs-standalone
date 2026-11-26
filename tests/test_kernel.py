"""The per-frame histogram kernel against a dense count."""

import numpy as np
import pytest

from xsvs import frame_stats, ring_counts
from xsvs.agipd import NPIX


def dense(counts, bad, labels, n_rings, k_max):
    """The same statistics by brute force, ring by ring."""
    out = {name: [] for name in ("n_valid", "hist", "s1", "s2", "max_k")}
    for r in range(n_rings):
        v = counts[(labels == r) & ~bad].astype(np.int64)
        out["n_valid"].append(v.size)
        out["hist"].append(np.bincount(np.minimum(v, k_max + 1), minlength=k_max + 2))
        out["s1"].append(v.sum())
        out["s2"].append((v * (v - 1)).sum())
        out["max_k"].append(v.max(initial=0))
    return {k: np.array(v) for k, v in out.items()}


def test_frame_stats_equal_a_dense_count():
    rng = np.random.default_rng(1)
    n_rings, k_max = 5, 3
    counts = np.zeros(NPIX, np.int16)
    hits = rng.choice(NPIX, 20_000, replace=False)
    counts[hits] = rng.integers(1, 9, hits.size)  # above k_max too: the overflow bin
    labels = rng.integers(-1, n_rings, NPIX).astype(np.int16)
    bad = rng.random(NPIX) < 0.05
    ring_n, in_ring = ring_counts(labels, n_rings)
    got = frame_stats(counts, bad, labels, ring_n, in_ring, k_max)
    want = dense(counts, bad, labels, n_rings, k_max)
    for name, value in zip(("n_valid", "hist", "s1", "s2", "max_k"), got, strict=True):
        np.testing.assert_array_equal(value, want[name], name)
    assert (want["hist"][:, k_max + 1] > 0).all()  # the overflow bin was exercised
    assert got[1].shape == (n_rings, k_max + 2)


def test_ring_counts_follow_the_ring_count_not_the_highest_label():
    labels = np.array([0, 0, 1, -1, 1, 1], np.int16)
    ring_n, in_ring = ring_counts(labels, 4)  # rings 2 and 3 hold no pixel
    np.testing.assert_array_equal(ring_n, [2, 3, 0, 0])
    np.testing.assert_array_equal(in_ring, [1, 1, 1, 0, 1, 1])


def test_ring_counts_refuse_a_label_beyond_the_rings():
    with pytest.raises(ValueError, match="label"):
        ring_counts(np.array([0, 3], np.int16), 3)
