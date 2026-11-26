"""The per-frame record: what one extracted frame contributes per ring."""

from __future__ import annotations

from enum import IntEnum

import numpy as np
import xarray as xr


class FrameStatus(IntEnum):
    """Why a frame has, or has not, a record. Only ``OK`` frames carry statistics."""

    OK = 0
    #: The train's frame count or any module's own ``image.trainId`` rows disagree
    #: with the plan; none of the train's frames are used.
    LABEL_MISMATCH = 1
    #: The frame holds a negative count.
    DATA_CHECK_FAILED = 2


def _check(name: str, got: tuple[int, ...], want: tuple[int, ...]) -> None:
    if got != want:
        raise ValueError(f"{name} has shape {got}; expected {want}")


def frames_dataset(
    *,
    trainId,
    n_valid,
    hist,
    s1,
    s2,
    max_k,
    edges_nm,
    shape=None,
    pulseId=None,
    cellId=None,
) -> xr.Dataset:
    """Frame records as a Dataset over (frame, ring[, k]).

    ``n_valid`` and ``max_k`` are (frame, ring), ``hist`` (frame, ring, k) with the
    last bin holding the counts beyond it, ``s1`` and ``s2`` the exact sums
    sum k and sum k(k - 1), ``edges_nm`` (ring, 2) in nm^-1. ``shape`` (ring) is the
    ring's pattern factor from :func:`xsvs.shape_factor`, needed for the weighted
    contrast. ``trainId``, ``pulseId`` and ``cellId`` label the frames.

    :raises ValueError: arrays whose lengths disagree.
    """
    n_valid = np.asarray(n_valid, dtype=np.int64)
    hist = np.asarray(hist, dtype=np.int64)
    edges = np.asarray(edges_nm, dtype=np.float64)
    trainId = np.asarray(trainId)
    n_frames, n_rings = n_valid.shape
    _check("edges_nm", edges.shape, (n_rings, 2))
    _check("trainId", trainId.shape, (n_frames,))
    if hist.ndim != 3:
        raise ValueError(f"hist has shape {hist.shape}; expected (frame, ring, k)")
    _check("hist", hist.shape[:2], (n_frames, n_rings))
    data = {
        "n_valid": (("frame", "ring"), n_valid),
        "hist": (("frame", "ring", "k"), hist),
    }
    for name, values, dtype in (("s1", s1, np.float64), ("s2", s2, np.float64),
                                ("max_k", max_k, np.int64)):  # fmt: skip
        values = np.asarray(values, dtype=dtype)
        _check(name, values.shape, (n_frames, n_rings))
        data[name] = (("frame", "ring"), values)
    coords = {
        "trainId": ("frame", trainId),
        "ring": np.arange(n_rings),
        "ring_lo": ("ring", edges[:, 0]),
        "ring_hi": ("ring", edges[:, 1]),
        "k": np.arange(hist.shape[-1]),
    }
    for name, values in (("pulseId", pulseId), ("cellId", cellId)):
        if values is not None:
            values = np.asarray(values)
            _check(name, values.shape, (n_frames,))
            coords[name] = ("frame", values)
    if shape is not None:
        shape = np.asarray(shape, dtype=np.float64)
        _check("shape", shape.shape, (n_rings,))
        data["shape"] = ("ring", shape)
    return xr.Dataset(data, coords=coords)
