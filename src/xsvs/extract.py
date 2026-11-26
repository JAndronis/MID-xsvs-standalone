"""Extract per-frame photon statistics of one run into one HDF5 file.

Workers read whole trains and return, per block of trains, the frame records and the
per-pixel partial totals over the ring pixels. The parent is the only writer. The
file is written beside ``out`` under a temporary name and renamed over it when
complete, so ``out`` is either absent, the previous file, or a finished one.

File layout (root attribute ``xsvs_file_version = 1``):

``/frames``, one row per frame in plan order (trains ascending, then the reader's
frame order), R rings::

    trainId u8, pulseId u8, cellId u2, status u1          (n,)
    n_valid u4, s1 u4, s2 u4, max_k u2                    (n, R)
    hist u4                                               (n, R, k_max + 2)

``status`` is a :class:`xsvs.FrameStatus`. A row that is not ``OK`` holds zeros in the
statistics, and in ``pulseId`` and ``cellId`` when the train was ``LABEL_MISMATCH``.
``hist`` counts more than ``k_max`` photons in its last bin.

``/pixels``, over the flat pixel index, zero outside the rings and summed over the
``OK`` frames only::

    counts u8       photons in the frames in which the pixel was not bad
    valid_frames u4 frames in which the pixel was not bad (static mask included)

Both cover the same frames, so counts / valid_frames is the pixel's mean count. A
flagged pixel can still hold photons, and adding them would raise that mean.

``/rings``: ``edges_nm`` (R, 2), ``labels`` i2 (NPIX,), ``exclude_nm`` (W, 2);
attributes ``labels_sha256``, ``recipe`` (JSON) and ``k_max``. ``/static_bad``: bool
(NPIX,).

Root attributes: proposal, run, detector_name, mask_bits, bits_present,
n_trains_requested, n_trains_read, n_frames, status_counts (JSON), versions (JSON),
host, n_workers, wall_seconds, written_utc, provenance (JSON, the caller's).
"""

from __future__ import annotations

import json
import os
import socket
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np

from xsvs.agipd import NPIX
from xsvs.cpu import physical_cores
from xsvs.frames import FrameStatus
from xsvs.kernel import frame_stats, ring_counts
from xsvs.proc import ProcReader, pin_threads
from xsvs.rings import Rings

#: Trains per block. A block takes seconds of reading, so the cost of returning its
#: ring-pixel partials (a few MB) is negligible, and a run of thousands of trains
#: still splits into many blocks per worker, which keeps the last block short.
TRAINS_PER_BLOCK = 4

FILE_VERSION = 1


@dataclass(frozen=True, eq=False)
class _Job:
    reader: object
    labels: np.ndarray
    static_bad: np.ndarray
    n_rings: int
    k_max: int
    mask_bits: int


@dataclass(eq=False)
class _BlockResult:
    index: int
    trainId: np.ndarray
    pulseId: np.ndarray
    cellId: np.ndarray
    status: np.ndarray
    n_valid: np.ndarray
    hist: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    max_k: np.ndarray
    counts: np.ndarray
    valid_frames: np.ndarray
    bits_present: int


_JOB: _Job | None = None
_RING: tuple | None = None


def _init_worker(job: _Job) -> None:
    global _JOB, _RING
    ring_n, in_ring = ring_counts(job.labels, job.n_rings)
    _JOB, _RING = job, (ring_n, in_ring, np.flatnonzero(in_ring))


def _train_is_mismatched(read, train_id: int, expected: int) -> bool:
    """True when the train's frames cannot be attributed to ``train_id`` as planned."""
    return bool(
        read.data.shape[0] != expected
        or read.mask.shape[0] != expected
        or read.pulse_ids.size != expected
        or read.cell_ids.size != expected
        or not np.all(read.row_train_ids == train_id)
    )


def _process_block(
    index: int, train_ids: tuple[int, ...], expected: tuple[int, ...]
) -> _BlockResult:
    job = _JOB
    ring_n, in_ring, ring_idx = _RING
    n_rings, k_max = ring_n.size, job.k_max
    n = sum(expected)
    res = _BlockResult(
        index=index,
        trainId=np.zeros(n, np.uint64),
        pulseId=np.zeros(n, np.uint64),
        cellId=np.zeros(n, np.uint16),
        status=np.full(n, FrameStatus.OK, np.uint8),
        n_valid=np.zeros((n, n_rings), np.uint32),
        hist=np.zeros((n, n_rings, k_max + 2), np.uint32),
        s1=np.zeros((n, n_rings), np.uint32),
        s2=np.zeros((n, n_rings), np.uint32),
        max_k=np.zeros((n, n_rings), np.uint16),
        counts=np.empty(0),
        valid_frames=np.empty(0),
        bits_present=0,
    )
    counts_sum = np.zeros(NPIX, np.int64)
    bad_sum = np.zeros(NPIX, np.int32)
    n_ok = 0
    bits = np.uint32(job.mask_bits)
    offset = 0
    for train_id, want in zip(train_ids, expected, strict=True):
        rows = slice(offset, offset + want)
        offset += want
        res.trainId[rows] = train_id
        read = job.reader.read(train_id)
        if _train_is_mismatched(read, train_id, want):
            res.status[rows] = FrameStatus.LABEL_MISMATCH
            continue
        res.pulseId[rows] = read.pulse_ids
        res.cellId[rows] = read.cell_ids
        res.bits_present |= int(np.bitwise_or.reduce(read.mask, axis=None))
        for frame in range(want):
            row = rows.start + frame
            counts = read.data[frame]
            if counts.min() < 0:
                res.status[row] = FrameStatus.DATA_CHECK_FAILED
                continue
            bad = ((read.mask[frame] & bits) != 0) | job.static_bad
            stats = frame_stats(counts, bad, job.labels, ring_n, in_ring, k_max)
            res.n_valid[row], res.hist[row], res.s1[row], res.s2[row] = stats[:4]
            res.max_k[row] = stats[4]
            counts_sum += np.where(bad, 0, counts)
            bad_sum += bad
            n_ok += 1
    res.counts = counts_sum[ring_idx].astype(np.uint32)
    res.valid_frames = (n_ok - bad_sum[ring_idx]).astype(np.uint32)
    return res


def _check_inputs(reader, static_bad, out, k_max, overwrite) -> None:
    if k_max < 3:
        raise ValueError(f"k_max must be at least 3, got {k_max}")
    if static_bad.dtype != bool or static_bad.shape != (NPIX,):
        raise ValueError(
            f"static_bad must be a bool array of shape ({NPIX},), got "
            f"{static_bad.dtype} {static_bad.shape}; build it with xsvs.static_mask"
        )
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass overwrite=True to replace it")
    dtype = reader.data_dtype()
    if dtype.kind not in "iu":
        raise TypeError(
            f"proc image.data has dtype {dtype}; this package needs photon-counted "
            "proc data (an integer dtype)"
        )


def _blocks(plan, trains_per_block: int):
    ids, frames = plan.train_ids, plan.n_frames
    return [
        (
            i // trains_per_block,
            tuple(int(t) for t in ids[i : i + trains_per_block]),
            tuple(int(f) for f in frames[i : i + trains_per_block]),
        )
        for i in range(0, ids.size, trains_per_block)
    ]


def _frame_datasets(f: h5py.File, n: int, n_rings: int, k_max: int, chunk: int):
    group = f.create_group("frames")
    opts = dict(compression="gzip", compression_opts=1)

    def make(name, shape, dtype):
        group.create_dataset(
            name, shape=(n, *shape), dtype=dtype, chunks=(chunk, *shape), **opts
        )

    for name, dtype in (("trainId", "u8"), ("pulseId", "u8"), ("cellId", "u2")):
        make(name, (), dtype)
    make("status", (), "u1")
    for name, dtype in (("n_valid", "u4"), ("s1", "u4"), ("s2", "u4"), ("max_k", "u2")):
        make(name, (n_rings,), dtype)
    make("hist", (n_rings, k_max + 2), "u4")
    return group


def extract_from(
    reader,
    *,
    rings: Rings,
    static_bad: np.ndarray,
    out: str | Path,
    trains: Sequence[int] | None = None,
    k_max: int = 15,
    mask_bits: int = 0xFFFFFFFF,
    n_workers: int | None = None,
    trains_per_block: int = TRAINS_PER_BLOCK,
    overwrite: bool = False,
    provenance: dict | None = None,
) -> Path:
    """Extract the frames of ``reader`` into ``out`` (layout in the module docstring).

    ``reader`` is a :class:`xsvs.ProcReader`, or any picklable object with its
    interface and the attributes ``proposal``, ``run`` and ``detector_name``.
    ``mask_bits`` selects the ``image.mask`` bits that make a pixel bad; the static
    mask is always added. ``n_workers`` defaults to the physical cores.

    Workers are spawned, so a script that calls this must guard its entry point with
    ``if __name__ == "__main__"``; without it each worker re-runs the script, dies,
    and the parent waits on it.

    :raises TypeError: proc data that is not an integer dtype.
    :raises ValueError: ``k_max`` below 3, a ``static_bad`` that is not bool (NPIX,),
        or no train to read.
    :raises FileExistsError: ``out`` exists and ``overwrite`` is false.
    """
    started = time.perf_counter()
    out = Path(out)
    static_bad = np.asarray(static_bad)
    _check_inputs(reader, static_bad, out, k_max, overwrite)
    pin_threads()
    plan = reader.plan(trains)
    if plan.train_ids.size == 0:
        raise ValueError(
            f"none of the {plan.n_requested} requested trains has AGIPD frames in "
            "every module; check the run and the train ids"
        )
    blocks = _blocks(plan, trains_per_block)
    n_workers = min(n_workers or physical_cores() or os.cpu_count() or 1, len(blocks))
    offsets = np.concatenate([[0], np.cumsum(plan.n_frames)])
    n_frames, n_rings = int(offsets[-1]), rings.n_rings
    job = _Job(reader, rings.labels, static_bad, n_rings, k_max, int(mask_bits))
    ring_idx = np.flatnonzero(rings.labels >= 0)

    tmp = out.with_name(f".{out.name}.{uuid.uuid4().hex}.tmp")
    try:
        counts = np.zeros(ring_idx.size, np.uint64)
        valid = np.zeros(ring_idx.size, np.uint64)
        bits_present = 0
        with h5py.File(tmp, "x") as f:
            chunk = max(1, min(int(plan.n_frames.max()), n_frames))
            frames = _frame_datasets(f, n_frames, n_rings, k_max, chunk)
            pool = ProcessPoolExecutor(
                n_workers,
                mp_context=get_context("spawn"),
                initializer=_init_worker,
                initargs=(job,),
            )
            try:
                futures = [pool.submit(_process_block, *block) for block in blocks]
                for future in as_completed(futures):
                    res = future.result()
                    lo = int(offsets[res.index * trains_per_block])
                    hi = lo + res.trainId.size
                    for name in ("trainId", "pulseId", "cellId", "status", "n_valid",
                                 "hist", "s1", "s2", "max_k"):  # fmt: skip
                        frames[name][lo:hi] = getattr(res, name)
                    counts += res.counts
                    valid += res.valid_frames
                    bits_present |= res.bits_present
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            pool.shutdown()
            status = frames["status"][:]
            _write_products(
                f, rings, static_bad, ring_idx, counts, valid, k_max, n_rings
            )
            _write_attrs(
                f, reader, plan, status, mask_bits, bits_present, n_workers,
                time.perf_counter() - started, provenance,
            )  # fmt: skip
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out


def _write_products(f, rings, static_bad, ring_idx, counts, valid, k_max, n_rings):
    pixels = f.create_group("pixels")
    full = np.zeros(NPIX, np.uint64)
    full[ring_idx] = counts
    pixels.create_dataset("counts", data=full, compression="gzip", compression_opts=1)
    full = np.zeros(NPIX, np.uint32)
    full[ring_idx] = valid
    pixels.create_dataset(
        "valid_frames", data=full, compression="gzip", compression_opts=1
    )
    group = f.create_group("rings")
    group.create_dataset("edges_nm", data=rings.edges_nm)
    group.create_dataset(
        "labels", data=rings.labels, compression="gzip", compression_opts=1
    )
    group.create_dataset(
        "exclude_nm", data=np.array(rings.exclude_nm, np.float64).reshape(-1, 2)
    )
    group.attrs["labels_sha256"] = rings.labels_sha256
    group.attrs["recipe"] = json.dumps(rings.recipe)
    group.attrs["k_max"] = k_max
    f.create_dataset(
        "static_bad", data=static_bad, compression="gzip", compression_opts=1
    )


def _write_attrs(
    f, reader, plan, status, mask_bits, bits_present, n_workers, wall, provenance
):
    import extra_data

    f.attrs["xsvs_file_version"] = FILE_VERSION
    f.attrs["proposal"] = str(reader.proposal)
    f.attrs["run"] = int(reader.run)
    f.attrs["detector_name"] = reader.detector_name or ""
    f.attrs["mask_bits"] = int(mask_bits)
    f.attrs["bits_present"] = int(bits_present)
    f.attrs["n_trains_requested"] = plan.n_requested
    f.attrs["n_trains_read"] = int(plan.train_ids.size)
    f.attrs["n_frames"] = int(status.size)
    f.attrs["status_counts"] = json.dumps(
        {s.name: int((status == s).sum()) for s in FrameStatus}
    )
    f.attrs["versions"] = json.dumps(
        {
            "xsvs": version("xsvs"),
            "extra_data": extra_data.__version__,
            "numpy": np.__version__,
            "h5py": h5py.__version__,
        }
    )
    f.attrs["host"] = socket.gethostname()
    f.attrs["n_workers"] = n_workers
    f.attrs["wall_seconds"] = wall
    f.attrs["written_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    f.attrs["provenance"] = json.dumps(provenance or {})


def extract(
    proposal,
    run: int,
    *,
    rings: Rings,
    static_bad: np.ndarray,
    out: str | Path,
    trains: Sequence[int] | None = None,
    detector_name: str | None = None,
    k_max: int = 15,
    mask_bits: int = 0xFFFFFFFF,
    n_workers: int | None = None,
    trains_per_block: int = TRAINS_PER_BLOCK,
    overwrite: bool = False,
    provenance: dict | None = None,
) -> Path:
    """Extract one proc run; the keywords are those of :func:`extract_from`."""
    return extract_from(
        ProcReader(proposal, run, detector_name),
        rings=rings,
        static_bad=static_bad,
        out=out,
        trains=trains,
        k_max=k_max,
        mask_bits=mask_bits,
        n_workers=n_workers,
        trains_per_block=trains_per_block,
        overwrite=overwrite,
        provenance=provenance,
    )
