"""Pixel q and the rings of constant q."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from xsvs.agipd import NPIX

#: h * c [keV nm] (CODATA); lambda [nm] = HC_KEV_NM / E [keV].
HC_KEV_NM = 1.239841984


def q_map(
    geometry,
    *,
    sdd_m: float,
    energy_kev: float,
    beam_xy_m: tuple[float, float],
) -> np.ndarray:
    """Momentum transfer q [nm^-1] at each pixel centre, shape (16, 512, 128).

    ``beam_xy_m`` is the beam (x, y) [m] in the ``extra_geom`` geometry's frame, and
    ``sdd_m`` the sample's distance to its z = 0 plane.

    :raises ValueError: a distance or energy that is not positive.
    """
    if not sdd_m > 0:
        raise ValueError(f"sdd_m must be positive, got {sdd_m}")
    if not energy_kev > 0:
        raise ValueError(f"energy_kev must be positive, got {energy_kev}")
    bx, by = beam_xy_m
    pos = np.asarray(geometry.get_pixel_positions(centre=True), dtype=np.float64)
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    dx = x - bx
    dy = y - by
    two_theta = np.arctan2(np.hypot(dx, dy), sdd_m + z)
    wavelength_nm = HC_KEV_NM / energy_kev
    return 4 * np.pi / wavelength_nm * np.sin(two_theta / 2)


def beam_from_fit2d(
    geometry, centre_x_px: float, centre_y_px: float
) -> tuple[float, float]:
    """The beam (x, y) [m] for :func:`q_map` from a Fit2D centre in pixels.

    The centre is in the frame of ``geometry.to_distortion_array()``. With the result,
    q_map equals pyFAI's q after ``set_pixel_corners(to_distortion_array())`` and
    ``setFit2D``.
    """
    corners = geometry.to_distortion_array(allow_negative_xy=True)
    min_y, min_x = (float(v) for v in corners[..., 1:].reshape(-1, 2).min(axis=0))
    pitch = float(geometry.pixel_size)
    return min_x + centre_x_px * pitch, min_y + centre_y_px * pitch


def tile(
    bands_nm: tuple[tuple[float, float], ...], width_nm: float
) -> tuple[tuple[float, float], ...]:
    """Split each (lo, hi) band into equal rings of about ``width_nm``, at least one."""
    rings = []
    for lo, hi in bands_nm:
        n = max(round((hi - lo) / width_nm), 1)
        bounds = np.linspace(lo, hi, n + 1)
        rings += [
            (float(a), float(b)) for a, b in zip(bounds[:-1], bounds[1:], strict=True)
        ]
    return tuple(rings)


def _sha256(array: np.ndarray, dtype: str) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=dtype).tobytes()
    ).hexdigest()


@dataclass(frozen=True, eq=False)
class Rings:
    """Rings of constant q, with each flat pixel's ring (-1 for none) and the q recipe.

    A pixel is in ring r when ``lo <= q < hi``.

    :raises ValueError: edges that are not ascending and disjoint, a ring that
        overlaps an exclusion window, or a ring without a pixel.
    """

    edges_nm: np.ndarray
    labels: np.ndarray
    exclude_nm: tuple[tuple[float, float], ...]
    recipe: dict = field(default_factory=dict)

    def __post_init__(self):
        edges = np.array(self.edges_nm, dtype=np.float64).reshape(-1, 2)
        labels = np.array(self.labels, dtype=np.int16)
        exclude = tuple((float(lo), float(hi)) for lo, hi in self.exclude_nm)
        if labels.shape != (NPIX,):
            raise ValueError(f"labels must cover the {NPIX} pixels, got {labels.shape}")
        if not len(edges):
            raise ValueError("no rings")
        for w_lo, w_hi in exclude:
            if not w_lo < w_hi:
                raise ValueError(f"exclusion window {w_lo}-{w_hi} has lo not below hi")
        for r, (lo, hi) in enumerate(edges):
            if not lo < hi:
                raise ValueError(f"ring {r} ({lo}-{hi}) has lo not below hi")
            if r and lo < edges[r - 1, 0]:
                raise ValueError(f"ring {r} ({lo}-{hi}) is not ascending")
            if r and lo < edges[r - 1, 1]:
                raise ValueError(f"ring {r} ({lo}-{hi}) overlaps ring {r - 1}")
            for w_lo, w_hi in exclude:
                if lo < w_hi and hi > w_lo:
                    raise ValueError(
                        f"ring {r} ({lo}-{hi}) overlaps exclusion window {w_lo}-{w_hi}"
                    )
        counts = np.bincount(labels[labels >= 0], minlength=len(edges))
        for r in np.flatnonzero(counts[: len(edges)] == 0):
            lo, hi = edges[r]
            raise ValueError(
                f"ring {r} ({lo}-{hi}) has no pixel; the rings do not fit this geometry"
            )
        edges.flags.writeable = False
        labels.flags.writeable = False
        object.__setattr__(self, "edges_nm", edges)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "exclude_nm", exclude)

    @property
    def n_rings(self) -> int:
        return len(self.edges_nm)

    @property
    def labels_sha256(self) -> str:
        return _sha256(self.labels, "<i2")

    @classmethod
    def from_q(cls, q, *, edges_nm, exclude_nm, recipe=None) -> Rings:
        """Rings over a q map [nm^-1] with NPIX pixels in the flat pixel order."""
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if q.size != NPIX:
            raise ValueError(f"q must have {NPIX} pixels, got {q.size}")
        edges = np.asarray(edges_nm, dtype=np.float64).reshape(-1, 2)
        labels = np.full(NPIX, -1, dtype=np.int16)
        for r, (lo, hi) in enumerate(edges):
            labels[(q >= lo) & (q < hi)] = r
        return cls(edges, labels, exclude_nm, dict(recipe or {}))

    @classmethod
    def from_geometry(
        cls, geometry, *, sdd_m, energy_kev, beam_xy_m, edges_nm, exclude_nm
    ) -> Rings:
        """Rings over ``q_map(geometry, ...)``, with the q recipe recorded."""
        q = q_map(geometry, sdd_m=sdd_m, energy_kev=energy_kev, beam_xy_m=beam_xy_m)
        recipe = {
            "sdd_m": float(sdd_m),
            "energy_kev": float(energy_kev),
            "beam_xy_m": [float(beam_xy_m[0]), float(beam_xy_m[1])],
            "q_sha256": _sha256(q, "<f8"),
        }
        return cls.from_q(q, edges_nm=edges_nm, exclude_nm=exclude_nm, recipe=recipe)
