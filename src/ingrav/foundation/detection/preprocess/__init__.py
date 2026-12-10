"""Detection preprocess stage: region crop and input-size selection."""

from __future__ import annotations

from ingrav.foundation.detection.preprocess.region import crop_frame, roi_from_pixels
from ingrav.foundation.detection.preprocess.resize import adaptive_imgsz, choose_imgsz

__all__ = ["adaptive_imgsz", "choose_imgsz", "crop_frame", "roi_from_pixels"]
