#!/usr/bin/env python
"""Validate an xsvs extraction against the stored p010400 photon-statistics file.

Extracts N evenly spaced trains of one run (or all with --all) using the stored file's
ring labels, then matches rows by (trainId, pulseId, cellId) among the OK frames and
reports, per array, how many rows differ. It also builds the rings from the geometry,
the distance, the energy and the Fit2D beam centre, and reports how many pixel labels
differ from the stored ones. Prints the weighted contrast per plain XPCS group.

Not unit-tested; the check is running it. It does not import ``analysis``.

    python scripts/validate_against_p010400.py --run 423 --n-trains 20 \\
        --workers 36 --out-dir /gpfs/.../scratch/xsvs_check
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import h5py
import numpy as np
from extra_geom import AGIPD_1MGeometry

import xsvs

PROPOSAL = 10400
BASE = Path("/gpfs/exfel/exp/MID/202601/p010400/usr")
STORED = BASE / "cached_files/agipd_photon_stats/r{run:04d}/agipd_photon_stats.h5"
GEOMETRY = BASE / "geometry/geom_latest.geom"
PIXEL_MASK = BASE / "masks/mask_2026-09-08_AGIPD_SAXS.npy"
EXCLUDE_NM = ((0.57, 0.65), (0.68, 0.74))
SDD_M, ENERGY_KEV = 7.531, 9.04
FIT2D_CENTRE_PX = (607.4598195630211, 672.076693118667)
#: Plain XPCS ROIs: label (inverse Angstrom) -> ring indices.
GROUPS = {
    0.02875: [0, 1, 2, 3, 4],
    0.04: [5, 6, 7, 8],
    0.0505: [9, 10, 11, 12],
    0.0805: [13, 14, 15, 16],
}
ARRAYS = ("n_valid", "hist", "s1", "s2", "max_k")


def row_keys(train, pulse, cell):
    """One integer per frame identity; ids are far below the multipliers."""
    return (
        train.astype(np.uint64) * 4096 + pulse.astype(np.uint64)
    ) * 512 + cell.astype(np.uint64)


def pick_trains(stored_path, n_trains, every):
    with h5py.File(stored_path, "r") as f:
        ids = np.unique(f["frames/trainId"][:])
    if every:
        return ids
    index = np.unique(np.round(np.linspace(0, ids.size - 1, n_trains)).astype(int))
    return ids[index]


def stored_rows(stored_path, trains):
    with h5py.File(stored_path, "r") as f:
        train = f["frames/trainId"][:]
        keep = (f["frames/status"][:] == 0) & np.isin(train, trains)
        index = np.flatnonzero(keep)
        lo, hi = int(index[0]), int(index[-1]) + 1
        take = index - lo
        rows = {
            name: f[f"frames/{name}"][lo:hi][take]
            for name in ("trainId", "reader_pulseId", "cellId", *ARRAYS)
        }
        edges = f["rings/edges_nm"][:]
        labels = f["rings/labels"][:]
    return rows, edges, labels


def compare(stored, ours):
    """Rows that differ per array among shared frames, and frames in one file only."""
    a = row_keys(stored["trainId"], stored["reader_pulseId"], stored["cellId"])
    b = row_keys(ours["trainId"], ours["pulseId"], ours["cellId"])
    _, ia, ib = np.intersect1d(a, b, return_indices=True)
    report = {
        "frames_matched": int(ia.size),
        "frames_only_in_stored": int(a.size - ia.size),
        "frames_only_in_xsvs": int(b.size - ib.size),
        "rows_that_differ": {},
    }
    for name in ARRAYS:
        x, y = stored[name][ia], ours[name][ib]
        report["rows_that_differ"][name] = int(
            (x.reshape(ia.size, -1) != y.reshape(ib.size, -1)).any(axis=1).sum()
        )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--n-trains", type=int, default=20)
    ap.add_argument("--all", action="store_true", help="every train of the stored file")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    started = time.perf_counter()
    stored_path = Path(str(STORED).format(run=args.run))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trains = pick_trains(stored_path, args.n_trains, args.all)
    stored, edges, stored_labels = stored_rows(stored_path, trains)

    rings_a = xsvs.Rings(edges_nm=edges, labels=stored_labels, exclude_nm=EXCLUDE_NM)
    geometry = AGIPD_1MGeometry.from_crystfel_geom(str(GEOMETRY))
    rings_b = xsvs.Rings.from_geometry(
        geometry,
        sdd_m=SDD_M,
        energy_kev=ENERGY_KEV,
        beam_xy_m=xsvs.beam_from_fit2d(geometry, *FIT2D_CENTRE_PX),
        edges_nm=edges,
        exclude_nm=EXCLUDE_NM,
    )
    label_diff = int((rings_a.labels != rings_b.labels).sum())
    print(f"pixel labels differing, stored vs from geometry: {label_diff}")

    static_bad = xsvs.static_mask(pixel_mask=PIXEL_MASK, asic_seams=True)
    out = args.out_dir / f"r{args.run:04d}_xsvs.h5"
    t0 = time.perf_counter()
    xsvs.extract(
        PROPOSAL, args.run, rings=rings_a, static_bad=static_bad, out=out,
        trains=trains, n_workers=args.workers, overwrite=True,
        provenance={"script": Path(__file__).name, "n_trains": int(trains.size)},
    )  # fmt: skip
    extract_seconds = time.perf_counter() - t0

    ds = xsvs.read(out)
    ours = {
        "trainId": ds.trainId.values,
        "pulseId": ds.pulseId.values,
        "cellId": ds.cellId.values,
        **{name: ds[name].values for name in ARRAYS},
    }
    report = compare(stored, ours)
    for key, value in report.items():
        print(f"{key}: {value}")

    beta = xsvs.contrast(ds, weighted=True, groups=GROUPS)
    betas = {
        str(label): {
            "beta": float(beta.beta.sel(group=label)),
            "sigma": float(beta.sigma.sel(group=label)),
            "kbar": float(beta.kbar.sel(group=label)),
        }
        for label in GROUPS
    }
    for label, values in betas.items():
        print(f"beta[{label}] = {values['beta']:.4f} +- {values['sigma']:.4f}")

    summary = {
        "run": args.run,
        "n_trains": int(trains.size),
        "workers": args.workers,
        "pixel_labels_differing": label_diff,
        **report,
        "weighted_beta": betas,
        "host": socket.gethostname(),
        "extract_seconds": extract_seconds,
        "wall_seconds": time.perf_counter() - started,
        "output": str(out),
    }
    path = Path(__file__).with_name(f"validate_against_p010400_r{args.run:04d}.json")
    path.write_text(json.dumps(summary, indent=2))
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
