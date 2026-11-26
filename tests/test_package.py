"""The package surface and the detector constants."""

import numpy as np
from extra_geom import AGIPD_1MGeometry

import xsvs
from xsvs.agipd import NPIX, SHAPE

EXPORTS = {
    "SHAPE", "NPIX", "q_map", "tile", "Rings", "static_mask", "frame_stats",
    "ring_counts", "frames_dataset", "shape_factor", "contrast", "nb_checks",
    "FrameStatus", "beam_from_fit2d", "ProcReader", "extract", "read",
}  # fmt: skip


def test_the_shape_is_the_agipd_1m_proc_layout():
    assert SHAPE == AGIPD_1MGeometry.expected_data_shape
    assert NPIX == int(np.prod(SHAPE))


def test_the_package_exports_exactly_the_public_names():
    assert set(xsvs.__all__) == EXPORTS
    for name in EXPORTS:
        assert hasattr(xsvs, name), name
