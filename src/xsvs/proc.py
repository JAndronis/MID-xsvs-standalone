"""The EXtra-data boundary: AGIPD-1M proc data in, plain arrays out.

Nothing outside this module knows EXtra-data's layout, in which the module axis comes
first. A reader holds only what names the run, so it pickles to spawned workers and
opens the run on first use in each process.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from extra_data import by_id, open_run
from extra_data.components import AGIPD1M

from xsvs.agipd import NPIX

#: Trains with fewer AGIPD modules are not part of the detector's data.
MIN_MODULES = 16


def pin_threads() -> None:
    """Make EXtra-data and OpenMP single-threaded in this process and its children.

    EXtra-data's threaded decompression is slower than one thread per process on
    these files. Call it before a process pool exists: spawned workers inherit the
    environment of the parent.
    """
    os.environ["EXTRA_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"


@dataclass(frozen=True, eq=False)
class ProcPlan:
    """The trains to read: ascending ids, their frame counts, and the request size.

    ``n_requested`` counts the distinct trains asked for, so the number that the
    detector had no frames for, or too few modules for, is ``n_requested -
    len(train_ids)`` when every id in ``train_ids`` was requested.
    """

    train_ids: np.ndarray
    n_frames: np.ndarray
    n_requested: int


@dataclass(frozen=True, eq=False)
class TrainRead:
    """One train as read: frame-major arrays plus every identity the files carry.

    ``data`` and ``mask`` are (n_frames, NPIX) over the flat pixel index.
    ``row_train_ids`` holds every module's own ``image.trainId`` rows, (modules,
    n_frames), which are what says whether the rows belong to this train.
    ``pulse_ids`` and ``cell_ids`` are (n_frames,).
    """

    data: np.ndarray
    mask: np.ndarray
    row_train_ids: np.ndarray
    pulse_ids: np.ndarray
    cell_ids: np.ndarray


@lru_cache(maxsize=4)
def _open(proposal, run, detector_name):
    dc = open_run(proposal, run, data="proc")
    return dc, AGIPD1M(dc, detector_name=detector_name, min_modules=MIN_MODULES)


def _frame_major(array: np.ndarray) -> np.ndarray:
    """(module, frame, ss, fs) as a contiguous (frame, NPIX)."""
    n_frames = array.shape[1]
    out = np.ascontiguousarray(np.moveaxis(array, 0, 1)).reshape(n_frames, -1)
    if out.shape[1] != NPIX:
        raise ValueError(f"a frame has {out.shape[1]} pixels; expected {NPIX}")
    return out


@dataclass(frozen=True)
class ProcReader:
    """Reads corrected AGIPD-1M frames of one run, train by train."""

    proposal: int | str
    run: int
    detector_name: str | None

    def plan(self, trains=None) -> ProcPlan:
        """The trains (default: the whole run) the detector has frames for.

        The detector component drops trains with no frames or too few modules.
        """
        dc, det = _open(self.proposal, self.run, self.detector_name)
        requested = np.unique(
            np.asarray(dc.train_ids if trains is None else trains, dtype=np.int64)
        )
        counts = det.frame_counts
        ids = counts.index.to_numpy(dtype=np.int64)
        keep = np.isin(ids, requested)
        return ProcPlan(
            train_ids=ids[keep],
            n_frames=counts.to_numpy(dtype=np.int64)[keep],
            n_requested=int(requested.size),
        )

    def data_dtype(self) -> np.dtype:
        """The dtype of the stored ``image.data``."""
        _, det = _open(self.proposal, self.run, self.detector_name)
        return np.dtype(det["image.data"].dtype)

    def read(self, train_id: int) -> TrainRead:
        """Every frame of one train, with the identities the files carry."""
        _, det = _open(self.proposal, self.run, self.detector_name)
        selected = det.select_trains(by_id[[int(train_id)]])
        key = selected["image.data"]
        return TrainRead(
            data=_frame_major(key.ndarray(decompress_threads=1)),
            mask=_frame_major(selected["image.mask"].ndarray(decompress_threads=1)),
            row_train_ids=selected["image.trainId"].ndarray(decompress_threads=1),
            pulse_ids=key.pulse_id_coordinates(),
            cell_ids=key.cell_id_coordinates(),
        )
