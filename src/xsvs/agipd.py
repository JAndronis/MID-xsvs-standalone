"""The AGIPD-1M pixel layout the package indexes by."""

import numpy as np

#: Corrected AGIPD-1M frame layout (module, slow scan, fast scan).
SHAPE = (16, 512, 128)
#: Pixels per frame. A flat pixel index runs over SHAPE in C order.
NPIX = int(np.prod(SHAPE))
