from __future__ import annotations

import cv2
import numpy as np


def adaptive_canny_thresholds(gray: np.ndarray, mode: str = "median", sigma: float = 0.33,
                              gradient_percentiles: tuple[float, float] = (60.0, 90.0)) -> tuple[int, int]:
    if gray is None or gray.size == 0:
        return 0, 0
    if mode == "median":
        center = float(np.median(gray))
        lower, upper = (1.0 - sigma) * center, (1.0 + sigma) * center
    elif mode == "gradient":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        lower, upper = np.percentile(magnitude, gradient_percentiles)
        lower = max(10.0, lower)
        upper = max(lower + 20.0, upper)
    else:
        raise ValueError(f"Unknown adaptive threshold mode: {mode}")
    return int(np.clip(lower, 0, 255)), int(np.clip(upper, 0, 255))


def detect_edges(gray: np.ndarray, mode: str = "fixed", lower: int = 50, upper: int = 150,
                 sigma: float = 0.33, gradient_percentiles: tuple[float, float] = (60.0, 90.0),
                 morphology: str = "closing", morph_kernel: int = 5, morph_iterations: int = 1,
                 use_clahe: bool = False) -> tuple[np.ndarray, dict]:
    working = cv2.createCLAHE(2.0, (8, 8)).apply(gray) if use_clahe else gray
    if mode in {"median", "gradient"}:
        lower, upper = adaptive_canny_thresholds(working, mode, sigma, gradient_percentiles)
    elif mode != "fixed":
        raise ValueError(f"Unknown edge mode: {mode}")
    edges = cv2.Canny(working, lower, upper)
    kernel_size = max(1, int(morph_kernel)); kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    if morphology == "closing" and kernel_size > 1:
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=morph_iterations)
    elif morphology == "dilation" and kernel_size > 1:
        edges = cv2.dilate(edges, kernel, iterations=morph_iterations)
    elif morphology == "erosion" and kernel_size > 1:
        edges = cv2.erode(edges, kernel, iterations=morph_iterations)
    elif morphology not in {"none", "closing", "dilation", "erosion"}:
        raise ValueError(f"Unknown morphology operation: {morphology}")
    return edges, {"lower": lower, "upper": upper, "mode": mode, "morphology": morphology,
                   "morph_kernel": kernel_size, "morph_iterations": morph_iterations, "use_clahe": use_clahe}


def lab_b_foreground(image_bgr: np.ndarray, kernel_size: int = 9, inverse: bool = True) -> np.ndarray:
    """Segment blue/yellow chroma; useful for white paper on warm SmartDoc surfaces."""
    channel = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 2]
    channel = cv2.GaussianBlur(channel, (7, 7), 0)
    return _lab_b_mask_from_channel(channel,kernel_size,inverse)


def _lab_b_mask_from_channel(channel: np.ndarray, kernel_size: int, inverse: bool) -> np.ndarray:
    _, mask = cv2.threshold(channel, 0, 255, (cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY) + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def lab_b_polarity_masks(image_bgr: np.ndarray, kernel_size: int = 9) -> dict[str,np.ndarray]:
    """Compute both historical polarity masks from one cached Lab channel."""
    channel=cv2.cvtColor(image_bgr,cv2.COLOR_BGR2LAB)[:,:,2]
    channel=cv2.GaussianBlur(channel,(7,7),0)
    return {'inverse':_lab_b_mask_from_channel(channel,kernel_size,True),
            'normal':_lab_b_mask_from_channel(channel,kernel_size,False)}


def canny_edges(gray: np.ndarray, lower: int = 50, upper: int = 150, morph_kernel: int = 5) -> np.ndarray:
    edges = cv2.Canny(gray, lower, upper)
    if morph_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return edges


def threshold_foreground(gray: np.ndarray, morph_kernel: int = 7) -> np.ndarray:
    # Both polarities are candidates; select the one whose largest non-border component is larger.
    _, light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = cv2.bitwise_not(light)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
    candidates = [cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2) for mask in (light, dark)]
    h, w = gray.shape[:2]
    def score(mask: np.ndarray) -> float:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        areas = [cv2.contourArea(c) for c in contours if cv2.boundingRect(c)[2] < 0.98*w or cv2.boundingRect(c)[3] < 0.98*h]
        return max(areas, default=0.0)
    return max(candidates, key=score)


def sobel_edges(gray: np.ndarray, percentile: float = 75.0) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    threshold = float(np.percentile(magnitude, percentile))
    return (magnitude >= threshold).astype(np.uint8) * 255

