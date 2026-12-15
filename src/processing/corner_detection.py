from __future__ import annotations

import cv2
import numpy as np


def order_corners(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    cyclic = points[np.argsort(angles)]
    # The top side is the cyclic edge with the smallest midpoint y. Starting
    # from an edge (rather than the top-most vertex) handles rotated pages.
    edge_mid_y = (cyclic[:, 1] + np.roll(cyclic[:, 1], -1)) / 2
    index = int(np.argmin(edge_mid_y))
    first, second = cyclic[index], cyclic[(index + 1) % 4]
    if first[0] <= second[0]:
        ordered = np.array([first, second, cyclic[(index + 2) % 4], cyclic[(index + 3) % 4]])
    else:
        ordered = np.array([second, first, cyclic[(index - 1) % 4], cyclic[(index - 2) % 4]])
    return ordered.astype(np.float32)  # TL, TR, BR, BL


def validate_quadrilateral(points: np.ndarray, image_shape: tuple[int, ...] | None = None,
                           min_area: float = 1.0) -> bool:
    try:
        ordered = order_corners(points)
    except (ValueError, IndexError):
        return False
    if len(np.unique(ordered, axis=0)) != 4 or not cv2.isContourConvex(ordered.astype(np.int32)):
        return False
    area = abs(cv2.contourArea(ordered))
    if not np.isfinite(ordered).all() or area < min_area:
        return False
    edges = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    if np.min(edges) < 2 or np.max(edges) / np.min(edges) > 20:
        return False
    if image_shape is not None:
        h, w = image_shape[:2]
        margin = max(h, w) * 0.02
        if ((ordered[:, 0] < -margin) | (ordered[:, 0] > w - 1 + margin) |
                (ordered[:, 1] < -margin) | (ordered[:, 1] > h - 1 + margin)).any():
            return False
    return True

