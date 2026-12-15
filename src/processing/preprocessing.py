from __future__ import annotations

import cv2
import numpy as np


def preprocess(image: np.ndarray, max_dimension: int = 1000, gaussian_kernel: int = 5,
               normalize_contrast: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    if image is None or image.size == 0:
        raise ValueError("Empty input image")
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(height, width)) if max_dimension > 0 else 1.0
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized.copy()
    if normalize_contrast:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    kernel = max(1, int(gaussian_kernel))
    kernel += 1 - kernel % 2
    blurred = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    return resized, blurred, scale

