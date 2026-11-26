# CLAUDE.md: xsvs

Single-frame speckle contrast of AGIPD-1M data at EuXFEL MID, for any proposal. Extracted
from the MID p010400 analysis (github.com/JAndronis/MID-10400), which is not a
dependency.

## Working rules

1. **No beamtime defaults.** Geometry, beam position, distance, energy, pixel mask, rings
   and excluded windows are required inputs. Only AGIPD-1M or proc-file properties, and
   settings that change no q, mask or frame selection (`k_max`, `trains_per_block`,
   `n_workers`), may have defaults.
2. **Tests first.** A new test must fail against a named mutant in
   `scripts/mutants/<slice>.toml` (`python scripts/mutants.py -j 6`). Assert against an
   independent oracle, such as a dense count, pyFAI or a known synthetic β.
3. **Validate where proc is read** (dtype, modules, frame identity, ring overlaps). The
   kernel and estimators are pure functions.
4. **Frame identity** comes from each frame's own `image.trainId` rows.
   `train_id_coordinates()` always matches the train asked for, so it cannot check it.
5. **Reading AGIPD** needs `EXTRA_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and
   `decompress_threads=1`. EXtra-data's threaded path is slower on these files.
6. **Docstrings and comments stand alone.** One summary sentence, then only the contract,
   units, shapes and failure modes. Why, not what. No history or unsourced numbers.
7. **Style:** `uvx ruff format`, `uvx ruff check`.

## Environment

`uv sync` builds `.venv` with pytest and pyFAI, the q oracle. On Maxwell, a venv that
others use needs an interpreter outside your home directory: set
`UV_PYTHON_INSTALL_DIR` to a shared folder and pass its `python3.12` to
`uv sync --python`. `scripts/validate_against_p010400.py` needs access to proposal
10400.
