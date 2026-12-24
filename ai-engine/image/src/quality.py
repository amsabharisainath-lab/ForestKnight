"""Step 4 & 6: Objective crop quality assessment (blur, brightness, size, border clipping)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute 2D discrete Laplacian variance without requiring OpenCV."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    g = gray.astype(np.float32)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(np.var(lap))


def assess_crop_quality(
    crop: Image.Image,
    bbox_xyxy: Tuple[int, int, int, int],
    image_size: Tuple[int, int],
    det_confidence: float = 1.0,
    min_crop_px: int = 48,
    min_blur_var: float = 35.0,
    min_brightness: float = 28.0,
    max_brightness: float = 242.0,
) -> Dict[str, Any]:
    """Assess whether an animal crop is blurry, dark, tiny, or border-clipped."""
    img_w, img_h = image_size
    x1, y1, x2, y2 = bbox_xyxy
    crop_w, crop_h = crop.size
    area_ratio = (crop_w * crop_h) / max(1.0, float(img_w * img_h))

    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    blur_var = _laplacian_variance(gray)
    brightness = float(np.mean(gray))

    # Count how many sides touch the image border (within 2 pixels) -> proxy for half-hidden
    border_touches = sum([
        x1 <= 2,
        y1 <= 2,
        x2 >= img_w - 2,
        y2 >= img_h - 2,
    ])

    flags: List[str] = []
    if crop_w < min_crop_px or crop_h < min_crop_px or area_ratio < 0.005:
        flags.append("tiny")
    if blur_var < min_blur_var:
        flags.append("blurry")
    if brightness < min_brightness:
        flags.append("dark")
    elif brightness > max_brightness:
        flags.append("overexposed")
    if border_touches >= 2:
        flags.append("half_hidden")
    if det_confidence < 0.40:
        flags.append("low_det_conf")

    is_low_quality = len(flags) > 0
    if not flags:
        flags = ["ok"]

    return {
        "flags": flags,
        "is_low_quality": is_low_quality,
        "crop_px": [int(crop_w), int(crop_h)],
        "area_ratio": round(area_ratio, 5),
        "blur_var": round(blur_var, 2),
        "brightness": round(brightness, 2),
        "border_touches": int(border_touches),
        "det_confidence": round(float(det_confidence), 4),
    }
