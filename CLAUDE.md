# CLAUDE.md: xsvs

Photon-count statistics (XSVS) of AGIPD-1M frames at EuXFEL MID, portable between
proposals. For each frame and each ring it stores the photon histogram and the exact
sums S1 = Σk and S2 = Σk(k − 1), and from those it computes the single-frame contrast β
and checks the counts against the negative-binomial distribution. It was extracted from
the MID p010400 analysis (`analysis.saxs.photon_stats`, `analysis.diagnostics.photon_stats`
in github.com/JAndronis/MID-10400). That repository is not a dependency.

## Working rules

1. **No beamtime defaults.** Geometry, beam position, detector distance, photon energy,
   pixel mask, ring edges and excluded (Bragg) windows are required inputs. A default is
   allowed only for a property of AGIPD-1M or of EuXFEL proc files. Settings that change no
   q, mask or frame selection (`k_max`, `trains_per_block`, `n_workers`) may have defaults.
2. **Tests first.** A new test must fail against a named mutant in
   `scripts/mutants/<slice>.toml` before it counts (`python scripts/mutants.py -j 6`), and a
   deleted test must leave every table green. Assert behaviour against an independent
   oracle (a dense count, pyFAI, a synthetic β known by construction), never against the
   code's own output.
3. **Validate at the read boundary** (dtype, modules, frame identity, ring overlaps).
   The histogram kernel and the estimators are pure functions.
4. **Frame identity** comes from each frame's own `image.trainId` rows, never from array
   position. `train_id_coordinates()` is built from INDEX counts and always matches the
   train asked for, so it cannot check identity.
5. **Reading AGIPD:** set `EXTRA_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, and read with
   `decompress_threads=1`. EXtra-data's threaded path is slower on these files.
6. **Comments and docstrings stand alone.** State the fact in place; why, not what; no
   history, dates or numbers without a source. Docstrings: one summary sentence, then only
   what a caller must know (contract, units, shapes, failure modes).
7. **Style:** `uvx ruff format`, `uvx ruff check`.

## Environment

`uv sync` builds `.venv` with the dev group (pytest, and pyFAI for the q oracle). Run
everything with `.venv/bin/python`.

A uv venv links to its interpreter. uv's default interpreter lives in your home
directory, which on Maxwell nobody else can read, so a venv others must use needs an
interpreter in a shared folder: set `UV_PYTHON_INSTALL_DIR` to that folder and pass
its `python3.12` to `uv sync --python`.

The tests read no beamtime data. `scripts/validate_against_p010400.py` reads proposal
10400's proc and stored files, so it runs only for someone with access to that
proposal.
