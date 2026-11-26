"""The per-frame record schema."""

import numpy as np
import pytest

from xsvs import FrameStatus, frames_dataset

EDGES = np.array([[0.30, 0.35], [0.40, 0.45], [0.50, 0.55]])


def record(n_frames=4, n_rings=3, n_k=5):
    rng = np.random.default_rng(0)
    return dict(
        trainId=np.arange(n_frames) // 2,
        n_valid=rng.integers(1, 9, (n_frames, n_rings)),
        hist=rng.integers(0, 9, (n_frames, n_rings, n_k)),
        s1=rng.integers(0, 9, (n_frames, n_rings)),
        s2=rng.integers(0, 9, (n_frames, n_rings)),
        max_k=rng.integers(0, 4, (n_frames, n_rings)),
        edges_nm=EDGES,
    )


def test_the_dataset_has_the_documented_dims_dtypes_and_coords():
    rec = record()
    ds = frames_dataset(**rec, pulseId=np.arange(4), cellId=np.arange(4) % 2)
    assert ds.n_valid.dims == ("frame", "ring") and ds.n_valid.dtype == np.int64
    assert ds.hist.dims == ("frame", "ring", "k") and ds.hist.dtype == np.int64
    assert ds.s1.dtype == np.float64 and ds.s2.dtype == np.float64
    assert ds.max_k.dtype == np.int64
    np.testing.assert_array_equal(ds.hist, rec["hist"])
    np.testing.assert_array_equal(ds.s2, rec["s2"])
    np.testing.assert_array_equal(ds.trainId, rec["trainId"])
    np.testing.assert_array_equal(ds.pulseId, np.arange(4))
    np.testing.assert_array_equal(ds.cellId, [0, 1, 0, 1])
    np.testing.assert_array_equal(ds.ring, [0, 1, 2])
    np.testing.assert_array_equal(ds.ring_lo, EDGES[:, 0])
    np.testing.assert_array_equal(ds.ring_hi, EDGES[:, 1])
    np.testing.assert_array_equal(ds.k, np.arange(5))
    assert "shape" not in ds


def test_pulse_and_cell_ids_are_optional_and_shape_is_per_ring():
    ds = frames_dataset(**record(), shape=[1.1, 1.2, 1.3])
    assert "pulseId" not in ds.coords and "cellId" not in ds.coords
    assert ds["shape"].dims == ("ring",) and ds["shape"].dtype == np.float64
    np.testing.assert_array_equal(ds["shape"], [1.1, 1.2, 1.3])


@pytest.mark.parametrize(
    "change",
    [
        dict(trainId=np.arange(3)),
        dict(edges_nm=EDGES[:2]),
        dict(n_valid=np.ones((4, 2))),
        dict(hist=np.ones((4, 3))),
        dict(hist=np.ones((4, 2, 5))),
        dict(s1=np.ones((4, 2))),
        dict(shape=[1.0, 1.0]),
        dict(pulseId=np.arange(3)),
        dict(cellId=np.arange(5)),
    ],
)
def test_inconsistent_inputs_are_refused(change):
    with pytest.raises(ValueError, match="has shape"):
        frames_dataset(**{**record(), **change})


def test_frame_status_values_are_the_stored_codes():
    assert [(s.name, int(s)) for s in FrameStatus] == [
        ("OK", 0), ("LABEL_MISMATCH", 1), ("DATA_CHECK_FAILED", 2)
    ]  # fmt: skip
