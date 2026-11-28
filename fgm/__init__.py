"""FpvGateMarker (FGM): a striped marker for FPV drone race gates, and its detector.

FpvGateMarker（FGM）: FPV ドローンのゲートに貼る縦縞のマーカーと、その検出。
"""
from .detector import FGM_CENTER, FGM_LEFT, FGM_MIN_SIZE_PCT, FGM_RIGHT, FGM_TOL, Detection, FgmDetector, crop_aspect

__version__ = "0.1.0"
__all__ = ["FGM_CENTER", "FGM_LEFT", "FGM_MIN_SIZE_PCT", "FGM_RIGHT", "FGM_TOL", "Detection", "FgmDetector",
           "crop_aspect", "__version__"]
