# About the contrast estimator

## Why a single frame

An XFEL pulse lasts femtoseconds, so one frame records the speckle of a sample that did
not move. Its contrast is the optical contrast of the setup, free of the sample's
dynamics. Comparing it with the XPCS contrast at the first lag shows how much
decorrelation happens within one pulse period.

## The estimator

For photon counts with mean μ and contrast β, E[k(k − 1)] = (1 + β)·μ². Pixel p of
frame f has mean a_f·w_p, where a_f is the pulse's brightness and w_p the ring's
intensity pattern. The frame's S1 estimates a_f, so the S2 expected at β = 0 is

```
expected_f = (S1² − S1) · shape / n_valid,    shape = n_valid · Σw² / (Σw)² = 1 + cv²
```

`contrast` sums S2 and `expected` over frames, and over the rings of a group, before
it divides: β = ΣS2 / Σexpected − 1. Without `shape` (`weighted=False`) β reads high
by cv², a few 10⁻³ in a narrow ring. The error is a jackknife over 50 contiguous blocks
of trains.

## The weights

`extract` stores each ring pixel's photon total c and its number of valid frames v,
over the same frames. A flagged pixel can still hold photons, so its photons count only
in frames where it is valid. Then

```
shape = Σ (c² − c) / v · Σ v / (Σ c)²
```

over the pixels with v > 0. The − c removes the Poisson noise of each pixel's mean,
which would raise `shape` by about 1 / (N·k̄): 2 × 10⁻⁴ for N = 465 000 frames at
k̄ = 0.011.

One `shape` per ring serves every frame. If the intensity pattern changes along the
run, β reads high, so extract a stretch of trains with one pattern. The few pixels each
frame's mask flags change β by 5.4 × 10⁻⁵ or less, measured on two runs.

## The shape checks

`nb_checks` computes 2·P0·P2 / P1², which equals 1 + β, and 3·P1·P3 / (2·P2²), which
equals (1 + 2β) / (1 + β), from the histogram pooled over frames. Pooling frames of
different k̄ raises the second ratio, so over a whole run these flag artefacts rather
than test the speckle statistics. Extra 3-photon pixels read high, and hot pixels read
low.

## Validation

`scripts/validate_against_p010400.py` compared `xsvs` with the photon-statistics pass
of MID proposal 10400 on 2026-11-25, with the same proc files, ring map and static
mask. No frame differed in `n_valid`, `hist`, `s1`, `s2` or `max_k`: 3100 frames each
of r0423 and r0450, and all 465 000 frames of r0450 (284 s on 48 cores).

β differs from that pipeline's estimator, which weights pixels per memory cell and has
no − c term. Those two terms predict every difference on r0450 to 5 × 10⁻⁶:

| q band [nm⁻¹] | β, xsvs | Difference | Predicted |
|---|---|---|---|
| 0.225–0.35 | 0.04252 ± 0.00053 | −1.7 × 10⁻⁵ | −1.7 × 10⁻⁵ |
| 0.35–0.45 | 0.03285 ± 0.00049 | +8.5 × 10⁻⁶ | +8.4 × 10⁻⁶ |
| 0.45–0.56 | 0.02677 ± 0.00040 | +2.5 × 10⁻⁵ | +2.5 × 10⁻⁵ |
| 0.75–0.86 | 0.02223 ± 0.00084 | +1.7 × 10⁻⁴ | +1.8 × 10⁻⁴ |
