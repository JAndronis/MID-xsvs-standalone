"""The per-frame photon histogram kernel."""

import numpy as np


def ring_counts(labels: np.ndarray, n_rings: int) -> tuple[np.ndarray, np.ndarray]:
    """``(ring_n, in_ring)``: each ring's pixel count and the mask ``labels >= 0``.

    The result has ``n_rings`` entries even when the highest rings hold no pixel.

    :raises ValueError: a label at or above ``n_rings``.
    """
    in_ring = labels >= 0
    ring_n = np.bincount(labels[in_ring], minlength=n_rings)
    if ring_n.size > n_rings:
        raise ValueError(f"label {ring_n.size - 1} is not a ring of {n_rings}")
    return ring_n, in_ring


def frame_stats(
    counts: np.ndarray,
    bad: np.ndarray,
    labels: np.ndarray,
    ring_n: np.ndarray,
    in_ring: np.ndarray,
    k_max: int,
) -> tuple[np.ndarray, ...]:
    """``(n_valid, hist, s1, s2, max_k)`` of one frame, from its nonzero pixels only.

    ``ring_n`` is each ring's pixel count and ``in_ring`` ``labels >= 0``, both
    from :func:`ring_counts`. The zero bin is what is left of the valid pixels, so a
    frame costs a pass over its nonzero pixels and over its bad pixels in rings.
    ``hist`` has ``k_max + 2`` bins and counts more than ``k_max`` photons in the
    last; ``s1`` = sum k and ``s2`` = sum k(k - 1) are exact whatever ``k_max`` is.
    """
    n_rings = ring_n.size
    nz = np.flatnonzero(counts)
    keep = nz[in_ring[nz] & ~bad[nz]]
    lab = labels[keep].astype(np.intp)
    val = counts[keep].astype(np.int64)
    hist = np.bincount(
        lab * (k_max + 2) + np.minimum(val, k_max + 1), minlength=n_rings * (k_max + 2)
    ).reshape(n_rings, k_max + 2)
    s1 = np.bincount(lab, weights=val, minlength=n_rings)
    s2 = np.bincount(lab, weights=val * (val - 1), minlength=n_rings)
    max_k = np.zeros(n_rings, dtype=np.int64)
    np.maximum.at(max_k, lab, val)
    gone = np.flatnonzero(bad & in_ring)
    n_valid = ring_n - np.bincount(labels[gone].astype(np.intp), minlength=n_rings)
    hist[:, 0] = n_valid - hist[:, 1:].sum(axis=1)
    return n_valid, hist, s1, s2, max_k
