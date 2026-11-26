"""The AGIPD-1M pixel layout the package indexes by."""

import numpy as np

#: (module, slow scan, fast scan), the layout of corrected AGIPD-1M frames.
SHAPE = (16, 512, 128)
#: Pixels per frame. A flat pixel index runs over SHAPE in C order.
NPIX = int(np.prod(SHAPE))
