from __future__ import annotations

import cv2
import numpy as np

from .corner_detection import order_corners


def _normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    mean_distance = np.linalg.norm(points - center, axis=1).mean()
    if mean_distance < 1e-12:
        raise ValueError("Degenerate point configuration")
    scale = np.sqrt(2.0) / mean_distance
    transform = np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]], dtype=float)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    normalized = (transform @ homogeneous.T).T[:, :2]
    return normalized, transform


def estimate_homography_dlt(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=float).reshape(-1, 2)
    destination = np.asarray(destination, dtype=float).reshape(-1, 2)
    if len(source) < 4 or len(source) != len(destination):
        raise ValueError("DLT requires at least four corresponding point pairs")
    src, ts = _normalize_points(source)
    dst, td = _normalize_points(destination)
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.extend([[-x, -y, -1, 0, 0, 0, u*x, u*y, u],
                     [0, 0, 0, -x, -y, -1, v*x, v*y, v]])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    normalized_h = vt[-1].reshape(3, 3)
    matrix = np.linalg.inv(td) @ normalized_h @ ts
    if abs(matrix[2, 2]) < 1e-12 or not np.isfinite(matrix).all():
        raise ValueError("Degenerate homography")
    return matrix / matrix[2, 2]


def estimate_homography_dlt_robust(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """Normalized DLT with explicit degeneracy checks for the A8 path."""
    src = np.asarray(source, dtype=np.float64)
    dst = np.asarray(destination, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("Expected matching N x 2 point arrays with N >= 4")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Non-finite correspondence")
    for points in (src, dst):
        scale = max(float(np.ptp(points, axis=0).max()), 1.0)
        if min(np.linalg.norm(a-b) for i, a in enumerate(points) for b in points[i+1:]) < 1e-6*scale:
            raise ValueError("Duplicate correspondence")
        centered = points - points.mean(axis=0)
        singular = np.linalg.svd(centered, compute_uv=False)
        if singular[1] <= 1e-6 * singular[0]:
            raise ValueError("Nearly collinear correspondence")
    norm_src, ts = _normalize_points(src)
    norm_dst, td = _normalize_points(dst)
    rows = []
    for (x,y),(u,v) in zip(norm_src,norm_dst):
        rows.extend([[-x,-y,-1,0,0,0,u*x,u*y,u], [0,0,0,-x,-y,-1,v*x,v*y,v]])
    matrix_a = np.asarray(rows, dtype=np.float64)
    _, singular, vt = np.linalg.svd(matrix_a, full_matrices=True)
    if singular[7] <= 1e-8 * singular[0] or singular[0] / singular[7] > 1e8:
        raise ValueError("DLT system has insufficient rank or poor conditioning")
    normalized_h = vt[-1].reshape(3,3)
    h = np.linalg.inv(td) @ normalized_h @ ts
    norm = np.max(np.abs(h))
    if not np.isfinite(h).all() or norm <= 0:
        raise ValueError("Degenerate homography")
    h /= norm
    if abs(np.linalg.det(h)) <= 1e-12:
        raise ValueError("Non-invertible homography")
    projected = transform_points_safe(src, h)
    error = np.linalg.norm(projected-dst, axis=1)
    if not np.isfinite(error).all() or error.max() > 1e-4 * max(float(np.ptp(dst, axis=0).max()), 1.0):
        raise ValueError("Homography reprojection inconsistency")
    return h


def transform_points_safe(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float64)
    matrix = np.asarray(matrix, np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or matrix.shape != (3,3) or not np.isfinite(points).all() or not np.isfinite(matrix).all():
        raise ValueError("Invalid homogeneous transformation input")
    mapped = (matrix @ np.column_stack([points, np.ones(len(points))]).T).T
    if np.any(np.abs(mapped[:,2]) < 1e-12):
        raise ValueError("Homogeneous denominator is zero")
    return mapped[:,:2] / mapped[:,2,None]


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack([np.asarray(points, dtype=float).reshape(-1, 2), np.ones(len(points))])
    mapped = (np.asarray(matrix, dtype=float) @ homogeneous.T).T
    return mapped[:, :2] / mapped[:, 2:3]


def target_geometry(corners: np.ndarray, max_dimension: int = 2400) -> tuple[np.ndarray, tuple[int, int]]:
    tl, tr, br, bl = order_corners(corners)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    width, height = max(2, int(round(width))), max(2, int(round(height)))
    scale = min(1.0, max_dimension / max(width, height)) if max_dimension > 0 else 1.0
    width, height = max(2, int(width * scale)), max(2, int(height * scale))
    destination = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    return destination, (width, height)


def rectify(image: np.ndarray, corners: np.ndarray, method: str = "custom", max_output_dimension: int = 2400,
            robust: bool = False) -> tuple[np.ndarray, np.ndarray]:
    source = order_corners(corners).astype(np.float32)
    if robust and (max_output_dimension < 2 or max_output_dimension > 10000 or not np.isfinite(source).all()):
        raise ValueError("Invalid output size or corners")
    destination, size = target_geometry(source, max_output_dimension)
    if robust and size[0] * size[1] > 25_000_000:
        raise ValueError("Rectified image exceeds pixel budget")
    if method == "custom":
        matrix = estimate_homography_dlt_robust(source, destination) if robust else estimate_homography_dlt(source, destination)
    elif method == "opencv":
        matrix = cv2.getPerspectiveTransform(source, destination)
    else:
        raise ValueError(f"Unknown homography method: {method}")
    warped = cv2.warpPerspective(image, matrix, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped, matrix

