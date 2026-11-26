"""Shared fixtures: a synthetic AGIPD-1M geometry."""

import pytest
from extra_geom import AGIPD_1MGeometry


@pytest.fixture(scope="session")
def geometry():
    """An AGIPD-1M geometry from quadrant positions; every pixel at z = 0."""
    return AGIPD_1MGeometry.from_quad_positions(
        [(-525, 625), (-550, -10), (520, -160), (542.5, 475)]
    )
