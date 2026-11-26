"""The EXtra-data boundary, against a real proc run written with known contents."""

import os
import pickle

import numpy as np
import pytest

from mock_proc import (
    CELL_OFFSET,
    FIRST_TRAIN,
    expected_frame,
    mask_value,
    value,
    write_run,
)
from synthetic import block_rings
from xsvs import ProcReader, extract
from xsvs.agipd import NPIX
from xsvs.proc import pin_threads

FRAMES = 3


@pytest.fixture(scope="module")
def proposal(tmp_path_factory):
    return str(write_run(tmp_path_factory.mktemp("clean")))


def test_read_returns_frame_major_arrays_with_the_module_axis_folded_in(proposal):
    read = ProcReader(proposal, 238, None).read(FIRST_TRAIN + 1)
    assert read.data.shape == (FRAMES, NPIX) and read.data.dtype == np.int16
    assert read.mask.shape == (FRAMES, NPIX) and read.mask.dtype == np.uint32
    plane = (np.arange(512)[:, None] + np.arange(128)) % 3
    for frame in range(FRAMES):
        data = read.data[frame].reshape(16, 512, 128)
        mask = read.mask[frame].reshape(16, 512, 128)
        for module in range(16):
            np.testing.assert_array_equal(data[module], value(module, 1, frame) + plane)
            assert (mask[module] == mask_value(module, 1, frame)).all()


def test_read_carries_every_modules_own_train_rows_and_the_frame_ids(proposal):
    read = ProcReader(proposal, 238, None).read(FIRST_TRAIN + 2)
    np.testing.assert_array_equal(
        read.row_train_ids, np.full((16, FRAMES), FIRST_TRAIN + 2)
    )
    np.testing.assert_array_equal(read.pulse_ids, np.arange(FRAMES))
    np.testing.assert_array_equal(read.cell_ids, CELL_OFFSET + np.arange(FRAMES))


def test_a_module_whose_rows_name_another_train_shows_in_row_train_ids(tmp_path):
    root = write_run(tmp_path, wrong_rows=(9, 1))
    reader = ProcReader(str(root), 238, None)
    rows = reader.read(FIRST_TRAIN + 1).row_train_ids
    assert (rows[9] == FIRST_TRAIN + 2).all()
    assert (np.delete(rows, 9, axis=0) == FIRST_TRAIN + 1).all()
    assert (reader.read(FIRST_TRAIN).row_train_ids == FIRST_TRAIN).all()


def test_the_plan_lists_the_trains_with_their_frame_counts(proposal):
    plan = ProcReader(proposal, 238, None).plan()
    assert list(plan.train_ids) == [FIRST_TRAIN + i for i in range(4)]
    assert list(plan.n_frames) == [FRAMES] * 4 and plan.n_requested == 4


def test_a_train_without_every_module_is_not_planned_but_is_counted(tmp_path):
    root = write_run(tmp_path, drop_module=5)
    reader = ProcReader(str(root), 238, None)
    plan = reader.plan()
    assert list(plan.train_ids) == [FIRST_TRAIN + i for i in range(3)]
    assert plan.n_requested == 4
    plan = reader.plan([FIRST_TRAIN + 3, FIRST_TRAIN + 1, 7])
    assert list(plan.train_ids) == [FIRST_TRAIN + 1] and plan.n_requested == 3


def test_a_selection_keeps_ascending_order_and_drops_unrequested_trains(proposal):
    plan = ProcReader(proposal, 238, None).plan([FIRST_TRAIN + 3, FIRST_TRAIN + 1])
    assert list(plan.train_ids) == [FIRST_TRAIN + 1, FIRST_TRAIN + 3]
    assert list(plan.n_frames) == [FRAMES, FRAMES] and plan.n_requested == 2
    repeated = ProcReader(proposal, 238, None).plan([FIRST_TRAIN + 1] * 3)
    assert list(repeated.train_ids) == [FIRST_TRAIN + 1] and repeated.n_requested == 1


def test_the_data_dtype_is_the_stored_one(proposal):
    assert ProcReader(proposal, 238, None).data_dtype() == np.int16


def test_a_reader_pickles_without_opening_the_run():
    reader = ProcReader("/does/not/exist", 12, "DET")
    assert pickle.loads(pickle.dumps(reader)) == reader
    with pytest.raises(AttributeError):
        reader.run = 13


def test_pin_threads_sets_both_variables(monkeypatch):
    monkeypatch.setenv("EXTRA_NUM_THREADS", "8")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    pin_threads()
    assert (os.environ["EXTRA_NUM_THREADS"], os.environ["OMP_NUM_THREADS"]) == (
        "1",
        "1",
    )


def test_extract_reads_a_real_proc_run_through_the_pool(proposal, tmp_path):
    import h5py

    rings = block_rings()
    out = extract(proposal, 238, rings=rings, static_bad=np.zeros(NPIX, bool),
                  out=tmp_path / "r.h5", mask_bits=0, k_max=7, n_workers=2,
                  trains_per_block=2)  # fmt: skip
    ring_px = rings.labels >= 0
    frames = [expected_frame(t, f) for t in range(4) for f in range(FRAMES)]
    with h5py.File(out, "r") as f:
        assert list(f["frames/trainId"][:]) == [
            FIRST_TRAIN + t for t in range(4) for _ in range(FRAMES)
        ]
        assert list(f["frames/pulseId"][:]) == list(range(FRAMES)) * 4
        assert (f["frames/status"][:] == 0).all()
        for r in range(3):
            want = [fr[rings.labels == r].sum() for fr in frames]
            np.testing.assert_array_equal(f["frames/s1"][:, r], want)
        np.testing.assert_array_equal(
            f["pixels/counts"][:], np.where(ring_px, sum(frames), 0)
        )
        assert (f["pixels/valid_frames"][:][ring_px] == len(frames)).all()
        assert f.attrs["detector_name"] == "" and f.attrs["run"] == 238
