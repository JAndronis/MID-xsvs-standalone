"""A real EXtra-data AGIPD-1M proc run on disk, with known frame contents."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from extra_data.tests.mockdata import write_file
from extra_data.tests.mockdata.detectors import AGIPDModule

FIRST_TRAIN = 10000
#: Cell ids are the frame index plus this, so that they differ from the pulse ids.
CELL_OFFSET = 10
SOURCE = "MID_DET_AGIPD1M-1/CORR/{}CH0"


class CountsModule(AGIPDModule):
    """A corrected AGIPD module whose image data is int16, like photon-counted proc."""

    @property
    def image_keys(self):
        keys = {k: (k, t, d, o) for k, t, d, o in super().image_keys}
        keys["data"] = ("data", "i2", self.image_dims, {})
        return list(keys.values())


def value(module, train, frame):
    """The int16 count of pixel (y, x) of a module frame is value + (y + x) % 3."""
    return (7 * module + 3 * train + frame) % 5


def mask_value(module, train, frame):
    return (1 << (module % 4)) * (frame + 1)


def write_run(
    root: Path, *, run=238, n_trains=4, frames=3, drop_module=None, wrong_rows=None
):
    """Write ``root/proc/r{run:04d}`` and return ``root``.

    Module ``drop_module`` lacks the last train. ``wrong_rows`` is ``(module, train
    index)``: that module's own ``image.trainId`` rows of that train name the next
    train.
    """
    directory = Path(root) / "proc" / f"r{run:04d}"
    directory.mkdir(parents=True)
    for module in range(16):
        path = directory / f"CORR-R{run:04d}-AGIPD{module:02d}-S00000.h5"
        n = n_trains - (1 if module == drop_module else 0)
        write_file(
            path,
            [CountsModule(SOURCE.format(module), raw=False, frames_per_train=frames,
                          channel_name="output")],
            ntrains=n, firsttrain=FIRST_TRAIN, chunksize=32,
        )  # fmt: skip
        with h5py.File(path, "r+") as f:
            image = f[f"INSTRUMENT/{SOURCE.format(module)}:output/image"]
            for t in range(n):
                rows = slice(t * frames, (t + 1) * frames)
                for frame in range(frames):
                    y_plus_x = (np.arange(512)[:, None] + np.arange(128)) % 3
                    image["data"][t * frames + frame] = (
                        value(module, t, frame) + y_plus_x
                    )
                    image["mask"][t * frames + frame] = mask_value(module, t, frame)
                image["cellId"][rows] = CELL_OFFSET + np.arange(frames)
                if wrong_rows == (module, t):
                    image["trainId"][rows] = FIRST_TRAIN + t + 1
    return Path(root)


def expected_frame(train, frame):
    """The int16 counts of one frame over the flat pixel index, from ``value``."""
    plane = (np.arange(512)[:, None] + np.arange(128)) % 3
    return (
        np.stack([value(m, train, frame) + plane for m in range(16)])
        .reshape(-1)
        .astype(np.int16)
    )
