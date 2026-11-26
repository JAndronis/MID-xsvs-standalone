"""Single-frame speckle contrast from the per-frame ring sums, and shape checks.

beta = sum S2 / sum S2_0 - 1 over frames and rings, where S2_0 = (S1^2 - S1) *
shape / n_valid is the S2 expected at beta = 0 and ``shape`` is the ring's 1 + cv^2.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import xarray as xr

#: Jackknife blocks of trains.
N_BLOCKS = 50


def shape_factor(
    labels: np.ndarray,
    n_rings: int,
    counts: np.ndarray,
    valid_frames: np.ndarray,
) -> np.ndarray:
    """Per ring, the frame-weighted 1 + cv^2 of its mean-intensity pattern.

    ``counts`` is each pixel's photon total over its ``valid_frames``. Each pixel's
    own Poisson noise is subtracted. A ring with no photon reads NaN.

    :raises ValueError: an array whose shape is not that of ``labels``.
    """
    counts = np.asarray(counts, dtype=np.float64)
    valid = np.asarray(valid_frames, dtype=np.float64)
    for name, array in (("counts", counts), ("valid_frames", valid)):
        if array.shape != labels.shape:
            raise ValueError(
                f"{name} has shape {array.shape}; labels have shape {labels.shape}"
            )
    use = (labels >= 0) & (valid > 0)
    lab = labels[use].astype(np.intp)
    c, v = counts[use], valid[use]
    spread = np.bincount(lab, weights=(c * c - c) / v, minlength=n_rings)
    frames = np.bincount(lab, weights=v, minlength=n_rings)
    total = np.bincount(lab, weights=c, minlength=n_rings)
    with np.errstate(invalid="ignore", divide="ignore"):
        return spread * frames / total**2


def block_jackknife(
    statistic: Callable[..., np.ndarray],
    *terms: np.ndarray,
    blocks: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """``statistic`` of the summed ``terms`` and its jackknife error over ``blocks``.

    ``blocks`` hold row indices. The error is NaN with fewer than two blocks or where
    the value is not finite.
    """
    totals = [term.sum(0) for term in terms]
    value = statistic(*totals)
    count = len(blocks)
    if count < 2:
        return value, np.full_like(value, np.nan)
    parts = [np.stack([term[b].sum(0) for b in blocks]) for term in terms]
    loo = statistic(*(total - part for total, part in zip(totals, parts, strict=True)))
    with np.errstate(invalid="ignore"):
        sigma = np.sqrt(
            (count - 1) / count * np.nansum((loo - np.nanmean(loo, 0)) ** 2, 0)
        )
    sigma[~np.isfinite(value)] = np.nan
    return value, sigma


def _expected(ds: xr.Dataset, weighted: bool) -> np.ndarray:
    """S2_0 per frame and ring."""
    s1 = ds.s1.values
    n = ds.n_valid.values.astype(np.float64)
    shape = 1.0
    if weighted:
        if "shape" not in ds:
            raise ValueError("the weighted contrast needs a per-ring 'shape' variable")
        shape = ds["shape"].values
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (s1 * s1 - s1) * shape / n, 0.0)


def contrast(
    ds: xr.Dataset,
    *,
    weighted: bool = True,
    groups: dict | None = None,
    n_blocks: int = N_BLOCKS,
) -> xr.Dataset:
    """Contrast beta over the frames in ``ds``.

    :param weighted: use the ring's ``shape``; unweighted beta reads about cv^2 high.
    :param groups: label to the ring indices it pools; None for one group per ring.
    :param n_blocks: jackknife blocks of consecutive trains, at most one per train.
    :returns: ``beta``, ``sigma``, ``kbar`` and ``n_frames`` over ``group``.
    :raises ValueError: ``weighted`` without a ``shape`` variable in ``ds``.
    """
    expected = _expected(ds, weighted)
    if groups is None:
        groups = {int(r): [int(r)] for r in ds.ring.values}
    labels = list(groups)

    def pooled(values: np.ndarray) -> np.ndarray:
        return np.stack([values[:, groups[g]].sum(axis=1) for g in labels], axis=1)

    num, den = pooled(ds.s2.values), pooled(expected)
    k1, nv = pooled(ds.s1.values), pooled(ds.n_valid.values)

    trains = ds.trainId.values
    uniq = np.unique(trains)
    blocks = np.array_split(np.arange(uniq.size), min(n_blocks, max(uniq.size, 1)))
    train_block = np.zeros(uniq.size, dtype=np.intp)
    for i, members in enumerate(blocks):
        train_block[members] = i
    block_id = train_block[np.searchsorted(uniq, trains)]
    frames_of = [np.flatnonzero(block_id == i) for i in range(len(blocks))]
    with np.errstate(invalid="ignore", divide="ignore"):
        beta, sigma = block_jackknife(
            lambda s2_sum, expected_sum: s2_sum / expected_sum - 1.0,
            num,
            den,
            blocks=frames_of,
        )
        kbar = k1.sum(axis=0) / nv.sum(axis=0)
    return xr.Dataset(
        {
            "beta": ("group", beta),
            "sigma": ("group", sigma),
            "kbar": ("group", kbar),
            "n_frames": ("group", np.full(len(labels), trains.size)),
        },
        coords={"group": labels},
        attrs={"weighted": weighted, "n_blocks": len(blocks)},
    )


def nb_checks(ds: xr.Dataset, beta=None) -> xr.Dataset:
    """Per-ring negative-binomial ratios ``r2``, ``r3``, Poisson sigmas and ``max_k``.

    At one k̄, r2 = 1 + beta and r3 = (1 + 2 beta) / (1 + beta). Pooling different k̄
    raises both, so they test the shape alone. Hot pixels inflate beta through S2, so
    the ratios read below expectation.

    :param beta: per-ring contrast for ``r2_expected``, ``r3_expected`` and ``r3_z``.
    """
    h = ds.hist.sum("frame").values.astype(np.float64)
    p0, p1, p2, p3 = h[:, 0], h[:, 1], h[:, 2], h[:, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 2 * p0 * p2 / p1**2
        r3 = 3 * p1 * p3 / (2 * p2**2)
        r2_sigma = r2 * np.sqrt(4 / p1 + 1 / p2)
        r3_sigma = r3 * np.sqrt(1 / p1 + 1 / p3 + 4 / p2)
    out = xr.Dataset(
        {
            "r2": ("ring", r2),
            "r2_sigma": ("ring", r2_sigma),
            "r3": ("ring", r3),
            "r3_sigma": ("ring", r3_sigma),
            "max_k": (
                "ring",
                ds.max_k.max("frame").values
                if ds.sizes["frame"]
                else np.zeros(h.shape[0], int),
            ),
        },
        coords={"ring": ds.ring.values},
    )
    if beta is not None:
        b = np.asarray(beta, dtype=np.float64)
        r3_expected = (1 + 2 * b) / (1 + b)
        out["r2_expected"] = ("ring", 1 + b)
        out["r3_expected"] = ("ring", r3_expected)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["r3_z"] = ("ring", (r3 - r3_expected) / r3_sigma)
    return out
