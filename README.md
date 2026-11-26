# xsvs

Single-frame speckle contrast of AGIPD-1M data at EuXFEL MID, for any proposal. For
every frame and every ring of constant q, `xsvs` stores the photon histogram and the
sums S1 = Σk and S2 = Σk(k − 1), then computes the contrast β with a jackknife error.
[docs/method.md](docs/method.md) explains the estimator and its validation.

## Requirements

- Proc `image.data` must hold photon counts as integers. `extract` raises `TypeError`
  otherwise.
- Trains without all 16 modules are skipped.
- You need read access to the proposal's proc folder.

## Install

The repository is private, so ask its owner to add your GitHub account. Then, with git
signed in to GitHub (for example through `gh auth login`):

```bash
pip install "git+https://github.com/JAndronis/xsvs.git"
```

## Extract a run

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

`extract` starts one worker per physical core with `spawn`, which imports your script.
A script therefore needs the `__main__` guard. A notebook does not.

- `beam_xy_m` is the beam position in metres, in the frame of
  `geom.get_pixel_positions()`. A CrystFEL geometry made for your beam puts it at
  `(0, 0)`. `beam_from_fit2d` converts a Fit2D centre in pixels, as extra-speckle uses
  it.
- `edges_nm` lists the rings as ascending (lo, hi) pairs in nm⁻¹. `tile` splits bands
  into equal rings.
- `exclude_nm` lists q windows no ring may touch, such as Bragg peaks. Pass `[]` for
  none. `Rings` refuses a ring that overlaps one or holds no pixel.
- `static_mask` takes a `.npy` path or an array (non-zero excludes) and adds the ASIC
  seams. Each frame's `image.mask` applies on top, and `mask_bits` selects its bits.
- `trains=[...]` extracts only those trains, for example a mesh scan's hits. The
  weights use every frame in the file, so extract frames that share one intensity
  pattern.

On Maxwell, run the script as an `sbatch` job on one whole `allcpu` node. A run of
465 000 frames took 284 s on 48 cores and wrote 250 bytes per frame.

## Compute the contrast

```python
ds = xsvs.read("r0042_xsvs.h5")
per_ring = xsvs.contrast(ds)
per_band = xsvs.contrast(ds, groups={"low q": [0, 1, 2, 3, 4]})
shape = xsvs.nb_checks(ds, per_ring.beta.values)
```

`contrast` returns `beta`, `sigma`, `kbar` and `n_frames` per ring, or per group of
pooled rings. `weighted=False` ignores the intensity spread across a ring and reads
high. `nb_checks` returns the negative-binomial histogram ratios, which flag hot pixels
and pile-up.

## The output file

`/frames` holds one row per frame, `/pixels` the per-pixel totals behind the weights,
and `/rings` and `/static_bad` your inputs. The docstring of `src/xsvs/extract.py`
lists every dataset. Only frames with status `OK` enter the statistics. A train whose
frames disagree with its train id is `LABEL_MISMATCH`, and a frame with a negative count
is `DATA_CHECK_FAILED`.

`extract` refuses an existing file unless `overwrite=True`. It writes a hidden
temporary file and renames it when done, so a killed job leaves that file, never a
partial `out`.

## Develop

```bash
uv sync
.venv/bin/python -m pytest
.venv/bin/python scripts/mutants.py -j 6
```

Every test must fail against a mutant in `scripts/mutants/`. [CLAUDE.md](CLAUDE.md)
has the rules.
