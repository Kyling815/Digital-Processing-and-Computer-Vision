from __future__ import annotations

import cv2
import numpy as np


def enhance(corrected_bgr: np.ndarray, adaptive_block_size: int = 31, adaptive_c: float = 12,
            clahe_clip_limit: float = 2.0) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(corrected_bgr, cv2.COLOR_BGR2GRAY) if corrected_bgr.ndim == 3 else corrected_bgr.copy()
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8)).apply(gray)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    block = max(3, int(adaptive_block_size)); block += 1 - block % 2
    adaptive = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, adaptive_c)
    return {"color": corrected_bgr, "grayscale": gray, "clahe": clahe, "otsu": otsu, "binary": adaptive}

