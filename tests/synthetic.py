"""Synthetic inputs with a known answer, shared by the test modules."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from xsvs import (
    NPIX,
    Rings,
    frame_stats,
    frames_dataset,
    ring_counts,
    shape_factor,
)
from xsvs.proc import ProcPlan, TrainRead

BETA, KBAR, N_PIX, K_MAX = 0.04, 0.08, 8000, 15


class PixelsAt:
    """A stand-in geometry that returns the given pixel-centre positions."""

    def __init__(self, positions):
        self.positions = positions

    def get_pixel_positions(self, centre=True):
        return self.positions


def nb_run(rng, n_frames, n_rings=2, beta=BETA, kbar=KBAR, hot=0, n_pix=N_PIX):
    """Frame records of gamma-Poisson pixels with a known contrast.

    Pixel p of a ring has mean kbar * w_p, with w running from 0.7 to 1.3. Its
    intensity is Gamma(1 / beta) around that mean, so its counts are negative
    binomial with contrast beta. ``hot`` pixels per frame hold 10 photons whatever
    the intensity. The dataset carries the shape factor measured from the frames'
    own per-pixel totals.

    :returns: a namespace with ``ds``, ``labels``, ``w``, ``totals``, ``valid``
        and ``true_shape`` (mean(w**2) / mean(w)**2, the ring's 1 + cv**2).
    """
    w = np.tile(np.linspace(0.7, 1.3, n_pix), n_rings)
    labels = np.repeat(np.arange(n_rings), n_pix).astype(np.int16)
    ring_n, in_ring = ring_counts(labels, n_rings)
    bad = np.zeros(labels.size, bool)
    records = [[] for _ in range(5)]
    totals = np.zeros(labels.size)
    m = 1.0 / beta
    for _ in range(n_frames):
        counts = rng.poisson(rng.gamma(m, kbar * w / m)).astype(np.int16)
        if hot:
            counts[rng.choice(counts.size, hot, replace=False)] = 10
        totals += counts
        for store, value in zip(
            records,
            frame_stats(counts, bad, labels, ring_n, in_ring, K_MAX),
            strict=True,
        ):
            store.append(value)
    n_valid, hist, s1, s2, max_k = (np.array(r) for r in records)
    valid = np.full(labels.size, float(n_frames))
    shape = shape_factor(labels, n_rings, totals, valid)
    edges = np.array([[0.35, 0.375], [0.375, 0.4]])[:n_rings]
    ds = frames_dataset(
        trainId=1000 + np.arange(n_frames) // 10,
        pulseId=np.arange(n_frames) % 10,
        cellId=np.zeros(n_frames, np.uint16),
        n_valid=n_valid, hist=hist, s1=s1, s2=s2, max_k=max_k,
        edges_nm=edges, shape=shape,
    )  # fmt: skip
    w1 = w[:n_pix]
    return SimpleNamespace(
        ds=ds,
        labels=labels,
        w=w,
        totals=totals,
        valid=valid,
        true_shape=float(np.mean(w1**2) / np.mean(w1) ** 2),
    )


@dataclass(frozen=True)
class FakeReader:
    """A picklable stand-in for ``xsvs.ProcReader`` with deterministic frames.

    Frame values come from ``seed`` and the train id alone, so a parent and a spawned
    worker see the same frames. Photon counts are Poisson; ``image.mask`` has bit 0 on
    about 2 % of the pixels and bit 5 on another 2 %. The injections are the faults a
    read can carry: ``wrong_label_train`` has one module's ``image.trainId`` rows
    naming another train, ``negative_frame`` is a ``(train, frame)`` holding a negative
    count, ``fail_train`` makes the read raise, ``short`` is a ``(train, array)`` whose
    named array (``data``, ``mask``, ``pulse_ids`` or ``cell_ids``) has one frame too
    few, ``dtype`` is the proc dtype. A train with a label fault also has mask bit 9
    set on one pixel, so that a worker that reads its mask shows it.
    """

    train_ids: tuple[int, ...]
    n_frames: tuple[int, ...]
    seed: int = 0
    dtype: str = "int16"
    wrong_label_train: int | None = None
    negative_frame: tuple[int, int] | None = None
    fail_train: int | None = None
    short: tuple[int, str] | None = None
    n_absent: int = 0
    proposal: str = "fake"
    run: int = 7
    detector_name: str = "FAKE-1M"

    def plan(self, trains=None):
        ids = np.asarray(self.train_ids, dtype=np.int64)
        frames = np.asarray(self.n_frames, dtype=np.int64)
        if trains is None:
            return ProcPlan(ids, frames, ids.size + self.n_absent)
        requested = np.unique(np.asarray(trains, dtype=np.int64))
        keep = np.isin(ids, requested)
        return ProcPlan(ids[keep], frames[keep], int(requested.size))

    def data_dtype(self):
        return np.dtype(self.dtype)

    def read(self, train_id):
        if train_id == self.fail_train:
            raise RuntimeError(f"injected failure reading train {train_id}")
        n = self.n_frames[self.train_ids.index(train_id)]
        rng = np.random.default_rng([self.seed, int(train_id)])
        data = rng.poisson(0.05, (n, NPIX)).astype(self.dtype)
        data[:, ::997] += 3  # a fixed set of bright pixels, so high k occur
        mask = (rng.random((n, NPIX)) < 0.02).astype(np.uint32)
        mask |= (rng.random((n, NPIX)) < 0.02).astype(np.uint32) << 5
        if self.negative_frame is not None and self.negative_frame[0] == train_id:
            data[self.negative_frame[1], 1234] = -1
        rows = np.full((16, n), train_id, dtype=np.uint64)
        if train_id == self.wrong_label_train:
            rows[3, 1] += 1
        arrays = {
            "data": data,
            "mask": mask,
            "pulse_ids": (200 + 2 * np.arange(n)).astype(np.uint64),
            "cell_ids": (1 + np.arange(n)).astype(np.uint16),
        }
        if self.has_label_fault(train_id):
            mask[:, 77] |= 1 << 9
        if self.short is not None and self.short[0] == train_id:
            arrays[self.short[1]] = arrays[self.short[1]][:-1]
        return TrainRead(row_train_ids=rows, **arrays)

    def has_label_fault(self, train_id):
        return train_id == self.wrong_label_train or (
            self.short is not None and self.short[0] == train_id
        )


def block_rings():
    """Three rings over index ranges of the detector, with an excluded window."""
    labels = np.full(NPIX, -1, np.int16)
    labels[200_000:260_000] = 0
    labels[300_000:420_000] = 1
    labels[500_000:530_000] = 2
    edges = ((0.30, 0.35), (0.40, 0.45), (0.50, 0.55))
    return Rings(edges, labels, exclude_nm=((0.36, 0.39),))


def static_bad_mask(seed=5):
    return np.random.default_rng(seed).random(NPIX) < 0.03


def dense_extraction(reader, rings, static_bad, *, mask_bits, k_max):
    """Per-frame statistics and per-pixel totals counted densely from the frames.

    The statuses come from the injections the reader was built with, not from what
    the reader returns, so a worker that mislabels a frame disagrees with this.
    """
    n_rings = rings.n_rings
    labels = rings.labels
    keys = ("n_valid", "hist", "s1", "s2", "max_k")
    rows = {k: [] for k in ("trainId", "pulseId", "cellId", "status", *keys)}
    counts = np.zeros(NPIX, np.int64)
    valid = np.zeros(NPIX, np.int64)
    bits = 0
    for tid, n in zip(reader.train_ids, reader.n_frames, strict=True):
        read = reader.read(tid)
        mismatch = reader.has_label_fault(tid)
        if not mismatch:
            bits |= int(np.bitwise_or.reduce(read.mask, axis=None))
        for f in range(n):
            failed = reader.negative_frame == (tid, f)
            status = 1 if mismatch else 2 if failed else 0
            pulse, cell = (0, 0) if mismatch else (read.pulse_ids[f], read.cell_ids[f])
            for k, v in zip(("trainId", "pulseId", "cellId", "status"),
                            (tid, pulse, cell, status), strict=True):  # fmt: skip
                rows[k].append(v)
            stats = [np.zeros(n_rings), np.zeros((n_rings, k_max + 2))]
            stats += [np.zeros(n_rings) for _ in range(3)]
            if status == 0:
                bad = ((read.mask[f] & np.uint32(mask_bits)) != 0) | static_bad
                counts += np.where(bad, 0, read.data[f])
                valid += ~bad
                for r in range(n_rings):
                    k = read.data[f][(labels == r) & ~bad].astype(np.int64)
                    stats[0][r] = k.size
                    stats[1][r] = np.bincount(np.minimum(k, k_max + 1),
                                              minlength=k_max + 2)  # fmt: skip
                    stats[2][r] = k.sum()
                    stats[3][r] = (k * (k - 1)).sum()
                    stats[4][r] = k.max() if k.size else 0
            for key, value in zip(keys, stats, strict=True):
                rows[key].append(value)
    out = {k: np.array(v) for k, v in rows.items()}
    in_ring = labels >= 0
    out["counts"] = np.where(in_ring, counts, 0)
    out["valid_frames"] = np.where(in_ring, valid, 0)
    out["bits_present"] = bits
    return out
