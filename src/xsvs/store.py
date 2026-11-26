"""Reading an extraction file back into a frame Dataset."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

from xsvs.contrast import shape_factor
from xsvs.frames import FrameStatus, frames_dataset


def _rows(dataset: h5py.Dataset, index: np.ndarray) -> np.ndarray:
    """``dataset[index]`` for ascending row indices, reading one contiguous span."""
    if index.size == 0:
        return dataset[0:0]
    lo = int(index[0])
    return dataset[lo : int(index[-1]) + 1][index - lo]


def read(path: str | Path, trains: Sequence[int] | None = None) -> xr.Dataset:
    """The ``OK`` frames of an extraction file, optionally only those of ``trains``.

    ``shape`` is the ring pattern factor from the file's per-pixel totals, which
    always cover every ``OK`` frame of the file, whatever ``trains`` selects. The
    attributes are ``file``, ``proposal``, ``run``, ``k_max`` and ``labels_sha256``.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        frames = f["frames"]
        keep = frames["status"][:] == FrameStatus.OK
        if trains is not None:
            keep &= np.isin(frames["trainId"][:], np.asarray(trains, dtype=np.uint64))
        index = np.flatnonzero(keep)
        edges = f["rings/edges_nm"][:]
        shape = shape_factor(
            f["rings/labels"][:],
            len(edges),
            f["pixels/counts"][:],
            f["pixels/valid_frames"][:],
        )
        ds = frames_dataset(
            **{
                name: _rows(frames[name], index)
                for name in (
                    "trainId",
                    "pulseId",
                    "cellId",
                    "n_valid",
                    "hist",
                    "s1",
                    "s2",
                    "max_k",
                )  # fmt: skip
            },
            edges_nm=edges,
            shape=shape,
        )
        ds.attrs.update(
            file=str(path),
            proposal=f.attrs["proposal"],
            run=int(f.attrs["run"]),
            k_max=int(f["rings"].attrs["k_max"]),
            labels_sha256=f["rings"].attrs["labels_sha256"],
        )
    return ds
