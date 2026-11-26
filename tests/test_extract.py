"""Extraction against a dense count: rows, statuses, totals, boundaries, output."""

import importlib
import json
import os
from dataclasses import replace

import h5py
import numpy as np
import pytest

from synthetic import FakeReader, block_rings, dense_extraction, static_bad_mask
from xsvs import FrameStatus, extract
from xsvs.agipd import NPIX
from xsvs.extract import extract_from

K_MAX = 7
TRAINS = (5001, 5002, 5004, 5005, 5009)
FRAMES = (3, 2, 3, 1, 2)
FRAME_KEYS = ("trainId", "pulseId", "cellId", "status", "n_valid", "hist", "s1",
              "s2", "max_k")  # fmt: skip


@pytest.fixture(scope="module")
def rings():
    return block_rings()


@pytest.fixture(scope="module")
def static_bad():
    return static_bad_mask()


def reader(**kwargs):
    return FakeReader(TRAINS, FRAMES, **kwargs)


def run_extract(path, rings, static_bad, rdr, **kwargs):
    kwargs = {"k_max": K_MAX, "n_workers": 2, "trains_per_block": 2} | kwargs
    return extract_from(rdr, rings=rings, static_bad=static_bad, out=path, **kwargs)


def check_against_dense(path, rings, static_bad, rdr, mask_bits=0xFFFFFFFF):
    dense = dense_extraction(rdr, rings, static_bad, mask_bits=mask_bits, k_max=K_MAX)
    with h5py.File(path, "r") as f:
        for key in FRAME_KEYS:
            np.testing.assert_array_equal(f["frames"][key][:], dense[key], err_msg=key)
        np.testing.assert_array_equal(f["pixels/counts"][:], dense["counts"])
        np.testing.assert_array_equal(
            f["pixels/valid_frames"][:], dense["valid_frames"]
        )
        assert f.attrs["bits_present"] == dense["bits_present"]
    return dense


@pytest.mark.parametrize(
    ("mask_bits", "per_block"), [(0xFFFFFFFF, 2), (0x01, 1), (0x20, 5)]
)
def test_extraction_equals_a_dense_count(
    tmp_path, rings, static_bad, mask_bits, per_block
):
    """Rows follow the plan whatever the block size; mask_bits picks the bad bits."""
    rdr = reader()
    path = run_extract(
        tmp_path / "run.h5", rings, static_bad, rdr,
        mask_bits=mask_bits, trains_per_block=per_block,
    )  # fmt: skip
    dense = check_against_dense(path, rings, static_bad, rdr, mask_bits)
    assert (dense["status"] == 0).all()
    with h5py.File(path, "r") as f:
        assert f.attrs["xsvs_file_version"] == 1
        assert f["frames/hist"].shape == (sum(FRAMES), 3, K_MAX + 2)
        assert f["frames/hist"].dtype == np.uint32 and f["frames/max_k"].dtype == "u2"
        assert f["frames/trainId"].dtype == "u8" and f["frames/cellId"].dtype == "u2"
        assert f["frames/hist"].compression == "gzip"
        assert f["frames/hist"].compression_opts == 1
        assert f["frames/hist"].chunks[0] == max(FRAMES)
        assert (
            f["pixels/counts"].dtype == "u8" and f["pixels/valid_frames"].dtype == "u4"
        )
        np.testing.assert_array_equal(f["rings/labels"][:], rings.labels)
        np.testing.assert_array_equal(f["rings/edges_nm"][:], rings.edges_nm)
        np.testing.assert_array_equal(f["rings/exclude_nm"][:], [[0.36, 0.39]])
        np.testing.assert_array_equal(f["static_bad"][:], static_bad)
        assert f["rings"].attrs["labels_sha256"] == rings.labels_sha256
        assert f["rings"].attrs["k_max"] == K_MAX
        assert json.loads(f["rings"].attrs["recipe"]) == {}


def test_a_mismatched_train_is_marked_in_every_row_and_adds_nothing(
    tmp_path, rings, static_bad
):
    rdr = reader(wrong_label_train=5004)
    path = run_extract(tmp_path / "run.h5", rings, static_bad, rdr)
    dense = check_against_dense(path, rings, static_bad, rdr)
    rows = dense["trainId"] == 5004
    assert (
        rows.sum() == 3 and (dense["status"][rows] == FrameStatus.LABEL_MISMATCH).all()
    )
    assert (dense["status"][~rows] == FrameStatus.OK).all()
    with h5py.File(path, "r") as f:
        assert json.loads(f.attrs["status_counts"]) == {
            "OK": 8, "LABEL_MISMATCH": 3, "DATA_CHECK_FAILED": 0,
        }  # fmt: skip


@pytest.mark.parametrize("short", ["data", "mask", "pulse_ids", "cell_ids"])
def test_a_train_with_a_missing_frame_in_any_array_is_a_mismatch(
    tmp_path, rings, static_bad, short
):
    rdr = reader(short=(5001, short))
    path = run_extract(tmp_path / "run.h5", rings, static_bad, rdr)
    dense = check_against_dense(path, rings, static_bad, rdr)
    assert list(dense["status"][:4]) == [1, 1, 1, 0]


def test_a_negative_count_fails_its_frame_and_adds_nothing(tmp_path, rings, static_bad):
    rdr = reader(negative_frame=(5002, 1))
    path = run_extract(tmp_path / "run.h5", rings, static_bad, rdr)
    dense = check_against_dense(path, rings, static_bad, rdr)
    assert list(dense["status"]) == [0, 0, 0, 0, 2] + [0] * 6
    with h5py.File(path, "r") as f:
        assert json.loads(f.attrs["status_counts"])["DATA_CHECK_FAILED"] == 1


def test_the_root_attributes_record_the_run(tmp_path, rings, static_bad):
    rdr = replace(reader(), n_absent=2)
    path = run_extract(
        tmp_path / "run.h5", rings, static_bad, rdr,
        mask_bits=0x21, provenance={"note": "x"},
    )  # fmt: skip
    with h5py.File(path, "r") as f:
        a = f.attrs
        assert (a["proposal"], a["run"], a["detector_name"]) == ("fake", 7, "FAKE-1M")
        assert a["mask_bits"] == 0x21 and a["bits_present"] == 0x21
        assert (a["n_trains_requested"], a["n_trains_read"]) == (7, 5)
        assert a["n_frames"] == sum(FRAMES) and a["n_workers"] == 2
        assert json.loads(a["provenance"]) == {"note": "x"}
        assert set(json.loads(a["versions"])) == {"xsvs", "extra_data", "numpy", "h5py"}
        assert (
            a["host"] and a["written_utc"].endswith("+00:00") and a["wall_seconds"] > 0
        )


def test_a_train_selection_reads_only_those_trains(tmp_path, rings, static_bad):
    rdr = reader()
    path = run_extract(
        tmp_path / "run.h5", rings, static_bad, rdr, trains=[5009, 5002, 777]
    )
    with h5py.File(path, "r") as f:
        assert list(f["frames/trainId"][:]) == [5002, 5002, 5009, 5009]
        assert (f.attrs["n_trains_requested"], f.attrs["n_trains_read"]) == (3, 2)


@pytest.mark.parametrize(
    ("kwargs", "error", "text"),
    [
        ({"k_max": 2}, ValueError, "k_max"),
        ({"trains": [1, 2]}, ValueError, "2 requested trains"),
    ],
)
def test_bad_arguments_are_refused_before_any_output(
    tmp_path, rings, static_bad, kwargs, error, text
):
    with pytest.raises(error, match=text):
        run_extract(tmp_path / "run.h5", rings, static_bad, reader(), **kwargs)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad", [np.zeros(NPIX, np.uint8), np.zeros((16, 512, 128), bool)]
)
def test_a_static_mask_that_is_not_a_flat_bool_array_is_refused(tmp_path, rings, bad):
    with pytest.raises(ValueError, match="static_bad"):
        run_extract(tmp_path / "run.h5", rings, bad, reader())
    assert list(tmp_path.iterdir()) == []


def test_float_proc_data_is_refused_before_anything_is_written(
    tmp_path, rings, static_bad
):
    with pytest.raises(TypeError, match="photon-counted"):
        run_extract(tmp_path / "run.h5", rings, static_bad, reader(dtype="float32"))
    assert list(tmp_path.iterdir()) == []


def test_an_existing_output_is_kept_unless_overwrite(tmp_path, rings, static_bad):
    out = tmp_path / "run.h5"
    out.write_bytes(b"previous")
    with pytest.raises(FileExistsError, match="overwrite"):
        run_extract(out, rings, static_bad, reader())
    assert out.read_bytes() == b"previous"
    run_extract(out, rings, static_bad, reader(), overwrite=True)
    with h5py.File(out, "r") as f:
        assert f["frames/trainId"].shape == (sum(FRAMES),)
    assert [p.name for p in tmp_path.iterdir()] == ["run.h5"]


def test_a_worker_failure_raises_and_leaves_output_and_directory_untouched(
    tmp_path, rings, static_bad
):
    out = tmp_path / "run.h5"
    out.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="injected failure reading train 5009"):
        run_extract(out, rings, static_bad, reader(fail_train=5009), overwrite=True)
    assert out.read_bytes() == b"previous"
    assert [p.name for p in tmp_path.iterdir()] == ["run.h5"]


def test_extract_opens_the_run_by_proposal_run_and_detector(
    tmp_path, rings, static_bad, monkeypatch
):
    seen = {}

    def fake_extract_from(rdr, **kwargs):
        seen["reader"], seen["kwargs"] = rdr, kwargs
        return kwargs["out"]

    monkeypatch.setattr(
        importlib.import_module("xsvs.extract"), "extract_from", fake_extract_from
    )
    extract(
        10400, 423, rings=rings, static_bad=static_bad, out=tmp_path / "o.h5",
        detector_name="MID_DET_AGIPD1M-1", n_workers=3, k_max=9, overwrite=True,
    )  # fmt: skip
    assert (seen["reader"].proposal, seen["reader"].run) == (10400, 423)
    assert seen["reader"].detector_name == "MID_DET_AGIPD1M-1"
    assert seen["kwargs"]["n_workers"] == 3 and seen["kwargs"]["k_max"] == 9
    assert seen["kwargs"]["overwrite"] is True


def test_extract_pins_the_thread_environment_before_the_pool(
    tmp_path, rings, static_bad, monkeypatch
):
    monkeypatch.delenv("EXTRA_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    run_extract(tmp_path / "run.h5", rings, static_bad, reader())
    assert os.environ["EXTRA_NUM_THREADS"] == os.environ["OMP_NUM_THREADS"] == "1"


@pytest.mark.parametrize(("cores", "per_block", "expected"), [(4, 1, 4), (8, 2, 3)])
def test_workers_default_to_physical_cores_but_never_exceed_the_blocks(
    tmp_path, rings, static_bad, monkeypatch, cores, per_block, expected
):
    """Five trains are five blocks of one and three blocks of two."""
    monkeypatch.setattr(
        importlib.import_module("xsvs.extract"), "physical_cores", lambda: cores
    )
    path = run_extract(
        tmp_path / "run.h5", rings, static_bad, reader(),
        n_workers=None, trains_per_block=per_block,
    )  # fmt: skip
    with h5py.File(path, "r") as f:
        assert f.attrs["n_workers"] == expected
