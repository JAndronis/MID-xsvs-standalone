"""The static pixel mask: ASIC seams united with a stored pixel mask."""

import numpy as np
import pytest
from extra_geom import agipd_asic_seams

from xsvs import static_mask
from xsvs.agipd import NPIX, SHAPE


def seams():
    return np.broadcast_to(agipd_asic_seams(), SHAPE).reshape(-1)


def test_the_mask_is_the_union_of_the_seams_and_the_pixel_mask(tmp_path):
    pixel = np.zeros(SHAPE, np.uint8)
    pixel[3, 100, 5] = 1
    pixel[15, 511, 127] = 2  # any non-zero value excludes
    path = tmp_path / "mask.npy"
    np.save(path, pixel)
    want = seams() | (pixel.reshape(-1) != 0)
    for given in (path, str(path), pixel):
        got = static_mask(pixel_mask=given)
        assert got.dtype == bool and got.shape == (NPIX,)
        np.testing.assert_array_equal(got, want)
    assert got.sum() == want.sum() > seams().sum()


def test_seams_alone_and_pixel_mask_alone():
    np.testing.assert_array_equal(static_mask(pixel_mask=None), seams())
    pixel = np.zeros(NPIX, bool)
    pixel[7] = True
    np.testing.assert_array_equal(
        static_mask(pixel_mask=pixel, asic_seams=False), pixel
    )
    assert not static_mask(pixel_mask=None, asic_seams=False).any()


@pytest.mark.parametrize("shape", [SHAPE, (16 * 512, 128), (NPIX,)])
def test_the_pixel_mask_may_be_stored_in_any_flattening(shape):
    pixel = np.zeros(NPIX, np.int64)
    pixel[12345] = 1
    got = static_mask(pixel_mask=pixel.reshape(shape), asic_seams=False)
    assert np.flatnonzero(got).tolist() == [12345]


@pytest.mark.parametrize(
    "shape", [(512, 128), (128, 512, 16), (10,), (16, 512, 128, 1)]
)
def test_a_pixel_mask_of_another_shape_is_refused(shape):
    with pytest.raises(ValueError, match="shape"):
        static_mask(pixel_mask=np.zeros(shape, bool))


def test_the_returned_mask_is_read_only():
    assert not static_mask(pixel_mask=None).flags.writeable
