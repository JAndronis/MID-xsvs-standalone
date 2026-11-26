"""AGIPD-1M proc data as frame-major arrays; no other module reads EXtra-data.

A reader pickles as the run's name and opens the run once per process.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from extra_data import by_id, open_run
from extra_data.components import AGIPD1M

from xsvs.agipd import NPIX

#: Trains with fewer modules are dropped.
MIN_MODULES = 16


def pin_threads() -> None:
    """Make EXtra-data and OpenMP single-threaded here and in later child processes.

    These files decompress faster one thread per process.
    """
    os.environ["EXTRA_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"


@dataclass(frozen=True, eq=False)
class ProcPlan:
    """The trains to read, ascending, with their frame counts.

    ``n_requested`` counts the distinct trains asked for, dropped ones included.
    """

    train_ids: np.ndarray
    n_frames: np.ndarray
    n_requested: int


@dataclass(frozen=True, eq=False)
class TrainRead:
    """One train as read.

    ``data`` and ``mask`` are (n_frames, NPIX), ``pulse_ids`` and ``cell_ids``
    (n_frames,). ``row_train_ids`` (modules, n_frames), each module's own
    ``image.trainId`` rows, alone shows that the rows belong to this train.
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
        """The requested trains, default all, that have frames in every module."""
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
