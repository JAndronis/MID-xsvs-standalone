# About the contrast estimator

This page explains what `xsvs.contrast` computes, why it weights pixels the way it
does, and how the package was checked against an independent pipeline. The
[README](../README.md) says how to run it.

## Why measure the contrast of a single frame

An XFEL pulse lasts femtoseconds, so one frame records the speckle of a sample that
did not move during the exposure. The contrast of that frame is the optical contrast
of the setup: beam coherence, pixel size and sample thickness set it, and the sample's
dynamics do not. An XPCS correlation measures the contrast that survives to the first
lag, which is one pulse period. Comparing the two shows how much decorrelation happens
faster than the pulse period, where the correlation itself cannot resolve it.

## The estimator

For photon counts k with mean μ and speckle contrast β, the second factorial moment is
E[k(k − 1)] = (1 + β)·μ². This holds for the negative-binomial distribution and for any
intensity distribution with that contrast.

Within a ring, pixel p of frame f has mean μ_p = a_f·w_p. The frame's brightness a_f
changes from pulse to pulse, and the pattern w_p is the ring's mean-intensity profile
over pixels. Summing over the ring's valid pixels gives

```
E[S2] = (1 + β) · a_f² · Σ w_p²
```

The frame's own S1 estimates a_f. Because S1 also carries Poisson noise,
(S1² − S1) rather than S1² estimates a_f²·(Σ w_p)². So the S2 expected at β = 0 is

```
expected_f = (S1² − S1) · shape / n_valid,   shape = n_valid · Σ w_p² / (Σ w_p)²
```

and `shape` is 1 + cv², the squared relative spread of w over the ring. `contrast`
sums S2 and `expected` separately over frames, and over rings when you give `groups`,
and only then divides: β = ΣS2 / Σexpected − 1. Averaging per-frame ratios instead
would be biased, because each ratio has a noisy denominator.

Leaving out `shape`, as `weighted=False` does, reads β high by about cv². Within a
narrow ring that is a few times 10⁻³. Across a wide q band it can match the contrast
itself.

## Where the weights come from

`extract` keeps, for every ring pixel, its photon total c_p and the number of frames
v_p in which it was valid. Both cover the same frames, so c_p / v_p is the pixel's
mean count. A pixel flagged in `image.mask` can still hold photons. Counting those
photons without counting the frame would raise the pixel's mean and inflate `shape`.

`xsvs.shape_factor` computes

```
shape = Σ (c_p² − c_p) / v_p · Σ v_p / (Σ c_p)²
```

over the ring's pixels with v_p > 0. Pixels valid in more frames weigh more, as they do
in the pooled sum. The − c_p removes the Poisson noise of each pixel's own mean, which
would otherwise raise `shape` by about 1 / (N·k̄) for N frames at k̄ photons per pixel.
That term matters for short extractions and for weak rings. At N = 465 000 and
k̄ = 0.011 it is 2 × 10⁻⁴.

One `shape` per ring serves every frame. Two assumptions come with that choice:

- **One intensity pattern.** If the pattern changes along the run, for example a
  droplet that shrinks or a beam that moves across a droplet's edge, the pooled
  pattern is flatter than each frame's and β reads high. Extract a stretch of trains
  that share one pattern instead.
- **The same valid pixels.** Frames differ only by the few pixels their own mask
  flags, and those pixels change Σw²/(Σw)² very little. On r0423 and r0450 of
  proposal 10400, weights computed per memory cell instead moved β by 5.4 × 10⁻⁵ or
  less below 0.6 nm⁻¹.

The error is a jackknife over 50 contiguous blocks of trains. Contiguous blocks keep
correlated frames, such as the frames of one train, in the same block.

## The shape checks

For one k̄, a negative-binomial histogram satisfies 2·P0·P2 / P1² = 1 + β and
3·P1·P3 / (2·P2²) = (1 + 2β) / (1 + β). `nb_checks` computes both ratios from the
histogram pooled over frames and pixels. Pooling mixes different k̄, which raises the
second ratio by ⟨m⟩⟨m³⟩/⟨m²⟩² over the frames' mean counts m. Over a whole run that
alone can exceed the statistical error many times over. So the ratios are a check for
artefacts, not a test of speckle statistics. Too many 3-photon pixels read high. Hot
pixels far in the tail raise S2, and with it β, so they read low.

## How it was checked

The package was compared with the photon-statistics pass of MID proposal 10400, an
independent pipeline that integrates the same proc files. Both pipelines used the same
ring map and the same static mask. The script is
[`scripts/validate_against_p010400.py`](../scripts/validate_against_p010400.py), and it
needs read access to that proposal. These are the results of 2026-11-25:

| Run | Frames compared | Frames that differ in `n_valid`, `hist`, `s1`, `s2` or `max_k` |
|---|---|---|
| r0423 | 3100 (20 trains) | 0 |
| r0450 | 3100 (20 trains) | 0 |
| r0450 | 465 000 (every train) | 0 |

The whole-run extraction of r0450 took 284 s on `max-wn082` (two 24-core EPYC 7402,
48 workers, Slurm job 25944120).

The contrast differs from the proposal's own estimator by known amounts. That estimator
weights pixels per memory cell and leaves out the − c_p term. On r0450 the two terms
predict the difference in every q band to within 5 × 10⁻⁶:

| q band [nm⁻¹] | β, xsvs | β, proposal 10400 | Difference | Predicted |
|---|---|---|---|---|
| 0.225–0.35 | 0.04252 ± 0.00053 | 0.04254 | −1.7 × 10⁻⁵ | −1.7 × 10⁻⁵ |
| 0.35–0.45 | 0.03285 ± 0.00049 | 0.03284 | +8.5 × 10⁻⁶ | +8.4 × 10⁻⁶ |
| 0.45–0.56 | 0.02677 ± 0.00040 | 0.02675 | +2.5 × 10⁻⁵ | +2.5 × 10⁻⁵ |
| 0.75–0.86 | 0.02223 ± 0.00084 | 0.02205 | +1.7 × 10⁻⁴ | +1.8 × 10⁻⁴ |

The last band differs most because its k̄ is lowest, so the − c_p term is largest
there.
