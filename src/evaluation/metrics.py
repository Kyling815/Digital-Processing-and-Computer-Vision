from __future__ import annotations

import cv2
import numpy as np

from ..processing.corner_detection import order_corners


def corner_error(predicted: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    pred, gt = order_corners(predicted), order_corners(ground_truth)
    distances = np.linalg.norm(pred - gt, axis=1)
    return {"mean": float(distances.mean()), "median": float(np.median(distances)), "max": float(distances.max())}


def normalized_corner_error(predicted: np.ndarray, ground_truth: np.ndarray, image_shape: tuple[int, ...]) -> float:
    diagonal = float(np.hypot(image_shape[0], image_shape[1]))
    return corner_error(predicted, ground_truth)["mean"] / diagonal


def polygon_iou(first: np.ndarray, second: np.ndarray) -> float:
    a, b = order_corners(first).astype(np.float32), order_corners(second).astype(np.float32)
    area_a, area_b = abs(cv2.contourArea(a)), abs(cv2.contourArea(b))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def summarize(records: list[dict], success_threshold: float = 0.90) -> dict:
    ious = np.array([record.get("iou", 0.0) for record in records], dtype=float)
    valid_errors = np.array([record["corner_error_px"] for record in records if record.get("corner_error_px") is not None])
    times = np.array([record["processing_time_ms"] for record in records], dtype=float)
    return {
        "evaluated_count": len(records), "valid_prediction_count": int(len(valid_errors)),
        "mean_iou": float(ious.mean()) if len(ious) else None,
        "success_rate": float((ious >= success_threshold).mean()) if len(ious) else None,
        "mean_corner_error_px": float(valid_errors.mean()) if len(valid_errors) else None,
        "median_corner_error_px": float(np.median(valid_errors)) if len(valid_errors) else None,
        "average_time_ms": float(times.mean()) if len(times) else None,
        "median_time_ms": float(np.median(times)) if len(times) else None,
        "p95_time_ms": float(np.percentile(times, 95)) if len(times) else None,
        "effective_fps": float(1000 / times.mean()) if len(times) and times.mean() > 0 else None,
    }

