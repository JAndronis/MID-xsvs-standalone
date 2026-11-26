"""The static pixel mask."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from extra_geom import agipd_asic_seams

from xsvs.agipd import NPIX, SHAPE

#: Layouts a stored pixel mask may have; all flatten to the pixel order.
_MASK_SHAPES = (SHAPE, (SHAPE[0] * SHAPE[1], SHAPE[2]), (NPIX,))


def static_mask(
    *, pixel_mask: str | Path | np.ndarray | None, asic_seams: bool = True
) -> np.ndarray:
    """Pixels never to use, as a read-only boolean array over the flat pixel index.

    The union of the ASIC seams and ``pixel_mask``. Corrected files do not flag the
    double-width pixels at the ASIC edges, so the seams are added by default.

    :param pixel_mask: a ``.npy`` path or an array, non-zero = excluded, with
        shape (16, 512, 128), (8192, 128) or (NPIX,); None for no pixel mask.
    :raises ValueError: a pixel mask of another shape.
    """
    bad = np.zeros(NPIX, dtype=bool)
    if asic_seams:
        bad |= np.broadcast_to(agipd_asic_seams(), SHAPE).reshape(-1)
    if pixel_mask is not None:
        array = (
            np.load(pixel_mask) if isinstance(pixel_mask, str | Path) else pixel_mask
        )
        array = np.asarray(array)
        if array.shape not in _MASK_SHAPES:
            raise ValueError(
                f"pixel mask has shape {array.shape}; expected one of {_MASK_SHAPES}"
            )
        bad |= array.reshape(-1) != 0
    bad.flags.writeable = False
    return bad
