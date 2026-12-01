"""LFAST Shack-Hartmann wavefront sensing: frames in, Zernikes and wavefront maps out.

    from lfast_shwfs import Calibration, Processor
    cal = Calibration.load("t00.shwfs-cal.npz")
    result, arrays = Processor(cal).process_series(frames)

No hardware code: frames come from files (camera-control's wfs_capture.py) or
from the caller. See README.md for conventions and the command-line tool.
"""

from .calibration import Calibration
from .config import OpticsConfig
from .pipeline import Processor
from .result import Result

__version__ = "0.1.0.dev0"
__all__ = ["Calibration", "OpticsConfig", "Processor", "Result", "__version__"]
