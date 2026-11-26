"""q maps and rings: q against pyFAI and Bragg's law, ring labels and invariants."""

import hashlib

import numpy as np
import pytest
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from synthetic import PixelsAt
from xsvs import Rings, beam_from_fit2d, q_map, tile
from xsvs.agipd import NPIX, SHAPE
from xsvs.rings import HC_KEV_NM

SDD, ENERGY = 7.5, 9.04
BEAMS = [(0.0, 0.0), (0.0123, -0.0087), (-0.02, 0.03)]


def pyfai_q(geometry, beam_xy):
    """pyFAI's pixel-centre q [nm^-1] for the beam at ``beam_xy`` in the geometry frame.

    pyFAI measures poni1 along the detector's slow axis (y of the geometry) and
    poni2 along its fast axis (x), so the beam (x, y) is (poni2, poni1).
    """
    ai = AzimuthalIntegrator(
        dist=SDD,
        poni1=beam_xy[1],
        poni2=beam_xy[0],
        detector=geometry.to_pyfai_detector(),
        wavelength=HC_KEV_NM / ENERGY * 1e-9,
    )
    return ai.array_from_unit((SHAPE[0] * SHAPE[1], SHAPE[2]), "center", "q_nm^-1")


@pytest.mark.parametrize("beam", BEAMS)
def test_q_map_agrees_with_pyfai(geometry, beam):
    """Largest difference measured here: 5.0e-8 nm^-1 (pyFAI 2026.9), for each beam."""
    ours = q_map(geometry, sdd_m=SDD, energy_kev=ENERGY, beam_xy_m=beam)
    assert ours.shape == SHAPE and ours.dtype == np.float64
    np.testing.assert_allclose(
        ours.reshape(-1), pyfai_q(geometry, beam).reshape(-1), rtol=0, atol=1e-6
    )


def pyfai_fit2d_q(geometry, centre_x, centre_y, sdd_m=SDD):
    """pyFAI's q after the Fit2D construction used at MID.

    The pixel corners are replaced by ``to_distortion_array()`` (origin at the corner
    of the bounding box) and the centre is installed with ``setFit2D``; both steps
    are needed, since ``to_pyfai_detector()`` puts its origin elsewhere.
    """
    detector = geometry.to_pyfai_detector()
    detector.set_pixel_corners(geometry.to_distortion_array())
    ai = AzimuthalIntegrator(detector=detector, wavelength=HC_KEV_NM / ENERGY * 1e-9)
    ai.setFit2D(sdd_m * 1e3, centre_x, centre_y)
    return ai.array_from_unit((SHAPE[0] * SHAPE[1], SHAPE[2]), "center", "q_nm^-1")


@pytest.mark.parametrize(
    "centre", [(607.4598195630211, 672.076693118667), (100.5, 900.25), (0.0, 0.0)]
)
def test_beam_from_fit2d_reproduces_pyfais_setfit2d(geometry, centre):
    """Largest difference measured here: 1.2e-7 nm^-1 (pyFAI 2026.9)."""
    beam = beam_from_fit2d(geometry, *centre)
    ours = q_map(geometry, sdd_m=SDD, energy_kev=ENERGY, beam_xy_m=beam)
    np.testing.assert_allclose(
        ours.reshape(-1),
        pyfai_fit2d_q(geometry, *centre).reshape(-1),
        rtol=0,
        atol=1e-6,
    )


def test_q_map_puts_pixels_on_braggs_law():
    """Pixels placed at the radius where d-spacing d scatters read q = 2 pi / d."""
    lam = HC_KEV_NM / ENERGY
    d = 4.0 + np.arange(16)[:, None, None] + np.zeros(SHAPE)  # nm, one per module
    two_theta = 2 * np.arcsin(lam / (2 * d))
    z = 0.01 * np.arange(16)[:, None, None] + np.zeros(SHAPE)  # per-module depth
    r = (SDD + z) * np.tan(two_theta)
    phi = np.linspace(0, 2 * np.pi, NPIX).reshape(SHAPE)
    beam = (0.0123, -0.0087)
    pos = np.stack([beam[0] + r * np.cos(phi), beam[1] + r * np.sin(phi), z], axis=-1)
    q = q_map(PixelsAt(pos), sdd_m=SDD, energy_kev=ENERGY, beam_xy_m=beam)
    np.testing.assert_allclose(q, 2 * np.pi / d, rtol=1e-10)


@pytest.mark.parametrize(
    "kwargs",
    [dict(sdd_m=0.0, energy_kev=9.0), dict(sdd_m=-1.0, energy_kev=9.0),
     dict(sdd_m=7.5, energy_kev=0.0), dict(sdd_m=7.5, energy_kev=-9.0)],
)  # fmt: skip
def test_q_map_refuses_a_non_positive_distance_or_energy(geometry, kwargs):
    with pytest.raises(ValueError, match="positive"):
        q_map(geometry, beam_xy_m=(0.0, 0.0), **kwargs)


def test_tile_splits_a_band_into_equal_rings():
    rings = tile([(0.225, 0.35)], 0.025)
    assert len(rings) == 5
    np.testing.assert_allclose(
        rings, np.c_[np.linspace(0.225, 0.325, 5), np.linspace(0.25, 0.35, 5)]
    )


def test_tile_keeps_a_band_narrower_than_the_width_as_one_ring():
    assert tile([(0.30, 0.31)], 0.025) == ((0.30, 0.31),)


def test_tile_rings_do_not_overlap_across_bands():
    rings = tile([(0.2, 0.3), (0.4, 0.45)], 0.05)
    assert rings[0][0] == 0.2 and rings[-1][1] == 0.45
    assert len(rings) == 3 and rings[1][1] == pytest.approx(0.3)


def uniform_q(special):
    """A q map of 9 nm^-1 everywhere but at the given leading pixels."""
    q = np.full(NPIX, 9.0)
    q[: len(special)] = special
    return q


def test_rings_label_a_pixel_by_lo_inclusive_hi_exclusive():
    edges = [(0.30, 0.35), (0.40, 0.45)]
    special = [0.30, 0.2999999, 0.35, 0.3499999, 0.40, 0.449, 0.45, 0.375, np.nan]
    want = [0, -1, -1, 0, 1, 1, -1, -1, -1]
    rings = Rings.from_q(uniform_q(special), edges_nm=edges, exclude_nm=())
    assert rings.labels.dtype == np.int16 and rings.labels.shape == (NPIX,)
    np.testing.assert_array_equal(rings.labels[: len(want)], want)
    assert (rings.labels[len(want) :] == -1).all()
    assert rings.n_rings == 2
    np.testing.assert_array_equal(rings.edges_nm, edges)


def test_rings_hash_is_the_sha256_of_the_int16_labels():
    rings = Rings.from_q(
        uniform_q([0.31, 0.41]), edges_nm=[(0.3, 0.35), (0.4, 0.45)], exclude_nm=()
    )
    want = hashlib.sha256(np.asarray(rings.labels, dtype="<i2").tobytes()).hexdigest()
    assert rings.labels_sha256 == want
    other = Rings.from_q(
        uniform_q([0.41, 0.31]), edges_nm=[(0.3, 0.35), (0.4, 0.45)], exclude_nm=()
    )
    assert other.labels_sha256 != want


def build(edges, exclude=(), q=None):
    if q is None:
        q = uniform_q([0.5 * (lo + hi) for lo, hi in edges])
    return Rings.from_q(q, edges_nm=edges, exclude_nm=exclude)


def test_a_ring_that_overlaps_an_exclusion_window_is_refused():
    for ring in [(0.55, 0.62), (0.62, 0.70), (0.58, 0.60), (0.50, 0.70)]:
        with pytest.raises(ValueError, match=r"ring 0.*window 0\.57"):
            build([ring], [(0.57, 0.65)])


def test_a_ring_beside_an_exclusion_window_is_accepted():
    build([(0.45, 0.57)], [(0.57, 0.65)])  # touching below
    build([(0.65, 0.70)], [(0.57, 0.65)])  # touching above
    build([(0.80, 0.85)], [(0.57, 0.65)])  # entirely above
    build([(0.30, 0.35)], [(0.57, 0.65)])  # entirely below
    build([(0.30, 0.35)], [])


def test_rings_that_are_not_ascending_or_disjoint_are_refused():
    with pytest.raises(ValueError, match="ring 1.*ascending"):
        build([(0.4, 0.45), (0.3, 0.35)], q=uniform_q([0.42, 0.32]))
    with pytest.raises(ValueError, match="ring 1.*overlap"):
        build([(0.3, 0.40), (0.35, 0.45)], q=uniform_q([0.32, 0.42]))


def test_a_ring_with_lo_not_below_hi_is_refused():
    with pytest.raises(ValueError, match="ring 0.*lo not below hi"):
        build([(0.4, 0.4)], q=uniform_q([0.4]))
    with pytest.raises(ValueError, match="ring 1.*lo not below hi"):
        build([(0.2, 0.3), (0.5, 0.4)], q=uniform_q([0.25, 0.45]))


@pytest.mark.parametrize("window", [(0.7, 0.6), (0.6, 0.6)])
def test_an_exclusion_window_with_lo_not_below_hi_is_refused(window):
    with pytest.raises(ValueError, match="window.*lo not below hi"):
        build([(0.3, 0.35)], [window])


def test_a_ring_with_no_pixel_is_refused():
    with pytest.raises(ValueError, match="ring 1.*no pixel"):
        Rings.from_q(
            uniform_q([0.31]), edges_nm=[(0.3, 0.35), (5.0, 5.5)], exclude_nm=()
        )


def test_rings_need_at_least_one_ring_and_a_full_q_map():
    with pytest.raises(ValueError, match="no rings"):
        build([], q=uniform_q([]))
    with pytest.raises(ValueError, match="NPIX|pixels"):
        Rings.from_q(np.zeros(10), edges_nm=[(0.0, 1.0)], exclude_nm=())


def test_rings_from_geometry_record_how_q_was_built(geometry):
    beam = (0.0123, -0.0087)
    edges = tile([(0.225, 0.35)], 0.025)
    rings = Rings.from_geometry(
        geometry, sdd_m=SDD, energy_kev=ENERGY, beam_xy_m=beam,
        edges_nm=edges, exclude_nm=((0.57, 0.65),),
    )  # fmt: skip
    q = q_map(geometry, sdd_m=SDD, energy_kev=ENERGY, beam_xy_m=beam).reshape(-1)
    want = np.full(NPIX, -1)
    for r, (lo, hi) in enumerate(edges):
        want[(q >= lo) & (q < hi)] = r
    np.testing.assert_array_equal(rings.labels, want)
    assert rings.exclude_nm == ((0.57, 0.65),)
    assert rings.recipe["sdd_m"] == SDD
    assert rings.recipe["energy_kev"] == ENERGY
    assert tuple(rings.recipe["beam_xy_m"]) == beam
    assert (
        rings.recipe["q_sha256"]
        == hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    )
