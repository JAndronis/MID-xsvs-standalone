# xsvs

`xsvs` measures the single-frame speckle contrast of AGIPD-1M data at EuXFEL MID. For
every frame of a run and every ring of constant q, it stores the photon-count histogram
and the exact sums S1 = Σk and S2 = Σk(k − 1). From those it computes the contrast β
with a jackknife error, and checks the counts against the negative-binomial
distribution. It works for any proposal. You supply the geometry, beam position,
detector distance, photon energy, pixel mask and rings, and nothing has a beamtime
default.

[docs/method.md](docs/method.md) explains the estimator and how it was validated.

## Check that your data fit

`xsvs` reads the corrected (proc) AGIPD-1M data of a run through EXtra-data.

- The proc `image.data` must hold photon counts in an integer dtype. If your
  correction wrote floats, `extract` raises `TypeError` before it reads a frame.
- A train needs frames from all 16 modules. `extract` skips the others and records
  how many it skipped.
- Each process opens the run with `extra_data.open_run(proposal, run, data="proc")`,
  so you need read access to the proposal's proc folder.

## Install

The repository is private. Ask its owner to add your GitHub account as a
collaborator. Then, once git can sign in to GitHub (for example after
`gh auth login`), install it into your environment:

```bash
pip install "git+https://github.com/JAndronis/xsvs.git"
```

To change the code, clone it and install the clone instead:

```bash
git clone https://github.com/JAndronis/xsvs.git
pip install ./xsvs
```

It needs Python 3.11 or newer, numpy, h5py, xarray, EXtra-data and EXtra-geom.

## Extract a run

`extract` reads every frame once, in parallel, and writes one HDF5 file per run. It
starts one worker process per physical core.

The workers are started with `spawn`, so they import your script. Put the call under
`if __name__ == "__main__":`. Without that guard each worker runs the script again
and the extraction hangs. A Jupyter notebook needs no guard.

```python
from extra_geom import AGIPD_1MGeometry

import xsvs


def main():
    geom = AGIPD_1MGeometry.from_crystfel_geom("agipd.geom")
    rings = xsvs.Rings.from_geometry(
        geom,
        sdd_m=7.5,
        energy_kev=9.0,
        beam_xy_m=xsvs.beam_from_fit2d(geom, 600.0, 670.0),
        edges_nm=xsvs.tile([(0.225, 0.35), (0.35, 0.45)], 0.025),
        exclude_nm=[(0.57, 0.65)],
    )
    static_bad = xsvs.static_mask(pixel_mask="agipd_mask.npy")
    xsvs.extract(900123, 42, rings=rings, static_bad=static_bad, out="r0042_xsvs.h5")


if __name__ == "__main__":
    main()
```

Replace every value with your beamtime's. The sections below say what each one means.

### Give the beam position in the geometry's frame

`beam_xy_m` is the beam (x, y) in metres, in the frame of
`geom.get_pixel_positions()`. In a CrystFEL geometry file the beam sits at the
origin, so `(0.0, 0.0)` is correct when the file was made for your beam.

If your beam centre is a Fit2D centre in pixels, as extra-speckle's `ConfigSAXS` uses
it at MID, convert it with `xsvs.beam_from_fit2d(geom, centre_x_px, centre_y_px)`.
That centre is measured from the corner of `geom.to_distortion_array()`, not from the
geometry origin. On one MID geometry that corner lies 12 cm and 14 cm from the origin,
so passing a Fit2D centre straight in as `beam_xy_m` puts the beam far off the
detector.

### Choose the rings

`edges_nm` lists the rings as (lo, hi) pairs in nm⁻¹, ascending and disjoint. A pixel
belongs to a ring when lo ≤ q < hi, with q taken at the pixel centre.
`xsvs.tile(bands, width)` splits each band into equal rings of about `width`.

`exclude_nm` lists the q windows no ring may touch, for example your sample's Bragg
peaks. Bragg speckle gives a contrast near 1, which would swamp the liquid's. Pass
`[]` if there are none.

`Rings` raises `ValueError` if a ring overlaps an excluded window, or if a ring holds
no pixel. An empty ring usually means the rings lie outside the q range of your
distance and energy.

If you already have a q map, use `xsvs.Rings.from_q(q, edges_nm=..., exclude_nm=...)`
instead. It takes one q value per pixel, in the order of the (16, 512, 128) frame.

### Build the static mask

`xsvs.static_mask(pixel_mask=...)` takes a `.npy` path or an array with shape
(16, 512, 128), (8192, 128) or (1048576,). Non-zero means excluded. It adds the
double-width pixels at the ASIC edges, which the corrected files do not flag. Pass
`asic_seams=False` to leave them in.

Each frame's own `image.mask` is applied on top. By default any set bit excludes the
pixel. To use only some bits, pass `mask_bits`. The file records every bit seen in
the run as `bits_present`.

### Extract only some trains

Pass `trains=[...]` to read only those train ids. Use it when only part of the run
holds the sample, for example the hit trains of a mesh scan. The weighted contrast
takes each pixel's mean intensity over every frame in the file, so the file should
hold frames that share one intensity pattern.

## Compute the contrast

```python
ds = xsvs.read("r0042_xsvs.h5")
per_ring = xsvs.contrast(ds)
per_roi = xsvs.contrast(ds, groups={"low q": [0, 1, 2, 3, 4], "mid q": [5, 6, 7, 8]})
shape = xsvs.nb_checks(ds, per_ring.beta.values)
```

- `read` returns an xarray Dataset of the frames whose status is `OK`. Pass
  `trains=[...]` to keep only some trains, for example a time slice.
- `contrast` returns `beta`, `sigma`, `kbar` and `n_frames` per ring. With `groups`,
  it pools each group's rings before it divides, and returns one value per group.
  `sigma` comes from a jackknife over 50 contiguous blocks of trains.
- `contrast(ds, weighted=False)` assumes a flat intensity across each ring. It reads
  high by the ring's intensity spread.
- `nb_checks` returns the histogram ratios 2·P0·P2/P1² and 3·P1·P3/(2·P2²) per ring,
  and their expected values for the given β. Over many frames the pooled ratios also
  carry the spread of k̄ between frames, so they flag hot pixels and pile-up rather
  than test the speckle statistics.

## Run it on Maxwell

Submit the script as one job on one whole node:

```bash
#!/bin/bash
#SBATCH --clusters=maxwell
#SBATCH --partition=allcpu
#SBATCH --nodes=1
#SBATCH --time=01:00:00
python extract_run.py
```

A run of 465 000 frames took 284 s on an `allcpu` node with two 24-core EPYC 7402
processors (48 workers). The file is about 250 bytes per frame.

## Read the file

Each file is self-describing. `/frames` holds one row per frame, with its `trainId`,
`pulseId`, `cellId`, `status`, and per ring `n_valid`, `hist`, `s1`, `s2` and
`max_k`. `/pixels` holds each ring pixel's photon total and its number of valid
frames. `/rings` and `/static_bad` hold the inputs you gave. The root attributes
record the run, the package versions, the host and the time taken. The docstring of
[`src/xsvs/extract.py`](src/xsvs/extract.py) lists every dataset with its dtype and
shape.

A frame's `status` is `OK` (0), `LABEL_MISMATCH` (1) when its train's frame count or
any module's own `image.trainId` rows disagree with the plan, or `DATA_CHECK_FAILED`
(2) when it holds a negative count. Only `OK` frames enter the statistics.

`extract` writes to a hidden temporary file beside `out`, and renames it over `out`
only after the whole run is written. It refuses an existing `out` unless you pass
`overwrite=True`. A job killed by Slurm can leave the hidden temporary file behind.
`out` itself is never half-written.

## Develop

```bash
uv sync
.venv/bin/python -m pytest
.venv/bin/python scripts/mutants.py -j 6
uvx ruff format && uvx ruff check
```

Every test must fail against at least one mutant in `scripts/mutants/*.toml`.
[CLAUDE.md](CLAUDE.md) lists the working rules.
