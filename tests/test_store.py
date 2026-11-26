"""Reading an extraction file back: OK frames, train filter, the pattern factor."""

import numpy as np
import pytest

from synthetic import FakeReader, block_rings, dense_extraction, static_bad_mask
from xsvs import read, shape_factor
from xsvs.extract import extract_from

K_MAX = 7
TRAINS = (5001, 5002, 5004)
FRAMES = (3, 2, 3)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    rings, static_bad = block_rings(), static_bad_mask()
    rdr = FakeReader(TRAINS, FRAMES, wrong_label_train=5002, negative_frame=(5004, 0))
    path = tmp_path_factory.mktemp("store") / "run.h5"
    extract_from(rdr, rings=rings, static_bad=static_bad, out=path, k_max=K_MAX,
                 n_workers=2, trains_per_block=1)  # fmt: skip
    dense = dense_extraction(rdr, rings, static_bad, mask_bits=0xFFFFFFFF, k_max=K_MAX)
    return path, rings, dense


def test_read_returns_the_ok_frames_with_their_statistics(stored):
    path, rings, dense = stored
    ds = read(path)
    ok = dense["status"] == 0
    assert ok.sum() == 5
    for key in ("trainId", "pulseId", "cellId"):
        np.testing.assert_array_equal(ds[key].values, dense[key][ok], err_msg=key)
    for key in ("n_valid", "hist", "s1", "s2", "max_k"):
        np.testing.assert_array_equal(ds[key].values, dense[key][ok], err_msg=key)
    np.testing.assert_array_equal(ds.ring_lo.values, rings.edges_nm[:, 0])
    np.testing.assert_array_equal(ds.ring_hi.values, rings.edges_nm[:, 1])


def test_read_filters_by_train(stored):
    path, _, dense = stored
    ds = read(path, trains=[5004, 5002])
    ok = (dense["status"] == 0) & (dense["trainId"] == 5004)
    assert list(ds.trainId.values) == [5004, 5004]
    np.testing.assert_array_equal(ds.hist.values, dense["hist"][ok])
    assert read(path, trains=[5002]).sizes["frame"] == 0
    assert read(path, trains=[123]).sizes["frame"] == 0


@pytest.mark.parametrize("trains", [None, [5001]])
def test_the_shape_factor_comes_from_every_ok_frame_of_the_file(stored, trains):
    path, rings, dense = stored
    want = shape_factor(
        rings.labels, rings.n_rings, dense["counts"], dense["valid_frames"]
    )
    assert np.isfinite(want).all()
    np.testing.assert_allclose(read(path, trains=trains).shape.values, want, rtol=1e-12)


def test_the_attributes_name_the_file_and_the_rings(stored):
    path, rings, _ = stored
    attrs = read(path).attrs
    assert attrs["file"] == str(path)
    assert (attrs["proposal"], attrs["run"], attrs["k_max"]) == ("fake", 7, K_MAX)
    assert attrs["labels_sha256"] == rings.labels_sha256
