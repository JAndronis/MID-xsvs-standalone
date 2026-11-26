"""Single-frame contrast and shape checks against frames of known contrast."""

import numpy as np
import pytest

from synthetic import BETA, K_MAX, KBAR, N_PIX, nb_run
from xsvs import contrast, frames_dataset, nb_checks, shape_factor


@pytest.fixture(scope="module")
def run():
    return nb_run(np.random.default_rng(3), 800)


def test_the_shape_factor_is_the_pixel_pattern_with_its_poisson_noise_removed():
    """Against the true 1 + cv^2 of the pattern, on 300 frames of 8000 pixels per ring.

    The plain sum(c^2) / sum(c)^2 reads high by about 1 / (frames * kbar) = 0.04, more
    than the 0.03 it measures; subtracting c leaves only the estimate's own noise.
    Over five seeds the corrected error is at most 0.0022 and the naive one 0.044.
    """
    run = nb_run(np.random.default_rng(5), 300, beta=0.04)
    got = shape_factor(run.labels, 2, run.totals, run.valid)
    n_pix = N_PIX
    c, v = run.totals[:n_pix], run.valid[:n_pix]
    naive = n_pix * (c**2).sum() / c.sum() ** 2
    assert got.shape == (2,)
    assert abs(naive - run.true_shape) > 0.03
    np.testing.assert_allclose(got, run.true_shape, atol=0.006)
    assert np.abs(got - run.true_shape).max() < 0.25 * abs(naive - run.true_shape)
    assert v.min() == 300


def test_the_shape_factor_weights_pixels_by_their_valid_frames_and_skips_unseen_ones():
    # Hand arithmetic on four pixels of ring 0: c = (4, 2, 0, 6), v = (2, 2, 0, 3).
    # sum (c^2 - c) / v = 12/2 + 2/2 + 30/3 = 17; sum v = 7; (sum c)^2 = 144.
    # The v = 0 pixel carries no counts and must not divide by zero.
    labels = np.array([0, 0, 0, 0, 1, -1], np.int16)
    counts = np.array([4, 2, 0, 6, 9, 9.0])
    valid = np.array([2, 2, 0, 3, 1, 1.0])
    got = shape_factor(labels, 3, counts, valid)
    assert got[0] == pytest.approx(17 * 7 / 144)
    assert got[1] == pytest.approx(72 * 1 / 81)
    assert np.isnan(got[2])  # a ring that saw no photon has no pattern


def test_the_shape_factor_refuses_arrays_of_unequal_length():
    with pytest.raises(ValueError, match="has shape"):
        shape_factor(np.zeros(5, np.int16), 1, np.zeros(4), np.zeros(5))


def test_the_weighted_contrast_recovers_beta(run):
    c = contrast(run.ds)
    assert c.attrs["weighted"] and c.attrs["n_blocks"] == 50  # 80 trains
    for r in range(2):
        assert float(c.sigma[r]) < 0.01
        assert abs(float(c.beta[r]) - BETA) < 4 * float(c.sigma[r])
        assert float(c.kbar[r]) == pytest.approx(KBAR, rel=0.02)
        assert float(c.n_frames[r]) == 800


def test_the_unweighted_contrast_reads_high_by_the_ring_spread(run):
    plain = contrast(run.ds, weighted=False)
    weighted = contrast(run.ds)
    assert not plain.attrs["weighted"]
    cv2 = run.true_shape - 1
    np.testing.assert_allclose(
        (plain.beta - weighted.beta).values, cv2 * (1 + BETA), rtol=0.15
    )


def test_the_weighted_contrast_needs_a_shape():
    ds = frames_dataset(**hand_record(), shape=None)
    with pytest.raises(ValueError, match="shape"):
        contrast(ds)
    contrast(ds, weighted=False)


def hand_record():
    """Four frames, two rings, with s1, s2 and n_valid chosen by hand."""
    return dict(
        trainId=[1, 1, 2, 2],
        n_valid=[[100, 50], [100, 50], [80, 0], [60, 40]],
        hist=np.zeros((4, 2, 3)),
        s1=[[10, 4], [12, 5], [8, 0], [6, 3]],
        s2=[[3, 1], [4, 1], [1, 0], [0, 1]],
        max_k=np.zeros((4, 2)),
        edges_nm=[[0.30, 0.35], [0.40, 0.45]],
    )


def test_the_contrast_is_the_ratio_of_pooled_moments_and_the_expected_moment():
    rec, shape = hand_record(), np.array([1.2, 1.5])
    ds = frames_dataset(**rec, shape=shape)
    s1, s2, n = (np.asarray(rec[k], float) for k in ("s1", "s2", "n_valid"))
    expected = np.zeros_like(s1)
    for f in range(4):
        for r in range(2):
            if n[f, r] > 0:
                expected[f, r] = (s1[f, r] ** 2 - s1[f, r]) * shape[r] / n[f, r]
    got = contrast(ds, groups={"a": [0], "b": [1], "both": [0, 1]}, n_blocks=2)
    want = {
        "a": s2[:, 0].sum() / expected[:, 0].sum() - 1,
        "b": s2[:, 1].sum() / expected[:, 1].sum() - 1,
        "both": s2.sum() / expected.sum() - 1,
    }
    for g, beta in want.items():
        assert float(got.beta.sel(group=g)) == pytest.approx(beta, rel=1e-12)
    assert float(got.kbar.sel(group="both")) == pytest.approx(s1.sum() / n.sum())
    assert float(got.kbar.sel(group="b")) == pytest.approx(12 / 140)
    assert float(got.n_frames.sel(group="both")) == 4
    # unweighted: the shape is 1 whatever the dataset carries
    plain = contrast(ds, weighted=False, groups={"both": [0, 1]})
    flat = np.where(n > 0, (s1**2 - s1) / np.where(n > 0, n, 1), 0.0)
    assert float(plain.beta[0]) == pytest.approx(s2.sum() / flat.sum() - 1)


def test_contrast_defaults_to_one_group_per_ring():
    ds = frames_dataset(**hand_record(), shape=[1.0, 1.0])
    got = contrast(ds, n_blocks=2)
    assert got.sizes["group"] == 2 and list(got.group.values) == [0, 1]


def test_the_sigma_is_the_jackknife_over_contiguous_blocks_of_trains():
    """Eight frames over four trains in two blocks: leave one block out, by hand."""
    rec = dict(
        trainId=[7, 7, 8, 8, 9, 9, 10, 10],
        n_valid=np.full((8, 1), 100),
        hist=np.zeros((8, 1, 3)),
        s1=[[10], [10], [12], [12], [20], [20], [30], [30]],
        s2=[[2], [3], [2], [4], [9], [8], [15], [20]],
        max_k=np.zeros((8, 1)),
        edges_nm=[[0.3, 0.35]],
    )
    ds = frames_dataset(**rec)
    s1 = np.asarray(rec["s1"], float)[:, 0]
    s2 = np.asarray(rec["s2"], float)[:, 0]
    expected = (s1**2 - s1) / 100
    first, second = slice(0, 4), slice(4, 8)  # trains {7, 8} and {9, 10}
    loo = (
        np.array(
            [
                s2[second].sum() / expected[second].sum(),
                s2[first].sum() / expected[first].sum(),
            ]
        )
        - 1
    )
    sigma = np.sqrt(0.5 * ((loo - loo.mean()) ** 2).sum())
    got = contrast(ds, weighted=False, n_blocks=2)
    assert float(got.sigma[0]) == pytest.approx(sigma, rel=1e-12)
    assert got.attrs["n_blocks"] == 2
    assert contrast(ds, weighted=False, n_blocks=50).attrs["n_blocks"] == 4


def test_the_contrast_sigma_is_the_scatter_of_independent_repeats():
    """Twelve runs of 200 single-ring frames, their moments taken straight from the
    counts; the jackknife sigma of each must match the scatter of beta between them."""
    n_rep, n_frames, n_pix = 12, 200, 2000
    rng = np.random.default_rng(0)
    w = np.linspace(0.7, 1.3, n_pix)
    shape = float(np.mean(w**2) / np.mean(w) ** 2)
    m = 1.0 / BETA
    counts = rng.poisson(rng.gamma(m, KBAR * w / m, (n_rep, n_frames, n_pix)))
    s1 = counts.sum(axis=2, dtype=np.float64)
    s2 = (counts * (counts - 1)).sum(axis=2, dtype=np.float64)
    betas, sigmas = [], []
    for i in range(n_rep):
        ds = frames_dataset(
            trainId=np.arange(n_frames) // 10,
            n_valid=np.full((n_frames, 1), n_pix),
            hist=np.zeros((n_frames, 1, 2)),
            s1=s1[i, :, None], s2=s2[i, :, None],
            max_k=np.zeros((n_frames, 1)),
            edges_nm=[[0.3, 0.35]], shape=[shape],
        )  # fmt: skip
        c = contrast(ds, n_blocks=10)
        betas.append(float(c.beta[0]))
        sigmas.append(float(c.sigma[0]))
    # twelve repeats know their scatter to about 20 %, ten blocks theirs to 25 %
    assert np.std(betas, ddof=1) == pytest.approx(np.median(sigmas), rel=0.4)
    assert np.mean(betas) == pytest.approx(BETA, abs=3 * np.median(sigmas))


def test_the_shape_check_passes_speckle_and_flags_hot_pixels(run):
    beta = contrast(run.ds).beta.values
    clean = nb_checks(run.ds, beta)
    assert (np.abs(clean.r3_z) < 4).all()
    np.testing.assert_allclose(clean.r2_expected, 1 + beta)
    np.testing.assert_allclose(clean.r3_expected, (1 + 2 * beta) / (1 + beta))
    # 10-photon pixels never reach P(3) but inflate sum k(k-1): the moment contrast
    # leaves the low orders behind, and the shape check says so, here from below
    hot = nb_run(np.random.default_rng(4), 600, hot=3).ds
    beta = contrast(hot).beta.values
    checks = nb_checks(hot, beta)
    assert (beta > 5 * BETA).all()
    assert (np.abs(checks.r3_z) > 5).all()
    assert (checks.max_k >= 10).all()


def test_the_shape_ratios_are_the_histogram_ratios():
    hist = np.zeros((1, 1, K_MAX + 2))
    hist[0, 0, :4] = [900, 60, 20, 8]
    ds = frames_dataset(
        trainId=[1], n_valid=[[988]], hist=hist, s1=[[0]], s2=[[0]],
        max_k=[[3]], edges_nm=[[0.3, 0.35]],
    )  # fmt: skip
    out = nb_checks(ds)
    assert float(out.r2[0]) == pytest.approx(2 * 900 * 20 / 60**2)
    assert float(out.r3[0]) == pytest.approx(3 * 60 * 8 / (2 * 20**2))
    assert float(out.r2_sigma[0]) == pytest.approx(out.r2[0] * np.sqrt(4 / 60 + 1 / 20))
    assert float(out.r3_sigma[0]) == pytest.approx(
        out.r3[0] * np.sqrt(1 / 60 + 1 / 8 + 4 / 20)
    )
    assert "r3_z" not in out


def test_the_shape_ratio_sigmas_are_the_scatter_of_independent_repeats():
    """Each "ring" is one repeat of 10 000 negative-binomial pixels at kbar = 0.5,
    where P2 and P3 weigh enough for a wrong sigma formula to show."""
    rng = np.random.default_rng(0)
    n_rep, kbar = 300, 0.5
    counts = rng.negative_binomial(1 / BETA, 1 / (1 + kbar * BETA), (n_rep, 10_000))
    hist = np.stack([np.bincount(c, minlength=K_MAX + 2)[: K_MAX + 2] for c in counts])
    edges = np.c_[np.arange(n_rep), np.arange(n_rep) + 1] * 0.01
    ds = frames_dataset(
        trainId=[1], n_valid=np.full((1, n_rep), 10_000), hist=hist[None],
        s1=np.zeros((1, n_rep)), s2=np.zeros((1, n_rep)),
        max_k=counts.max(axis=1)[None], edges_nm=edges,
    )  # fmt: skip
    out = nb_checks(ds, np.full(n_rep, BETA))
    # 300 repeats know their scatter to 4 %
    assert float(out.r2.std() / out.r2_sigma.median()) == pytest.approx(1, abs=0.1)
    assert float(out.r3.std() / out.r3_sigma.median()) == pytest.approx(1, abs=0.1)
    assert float(out.r3.mean()) == pytest.approx((1 + 2 * BETA) / (1 + BETA), abs=0.025)
