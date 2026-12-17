from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .corner_detection import order_corners, validate_quadrilateral


@dataclass
class HoughCandidate:
    points: np.ndarray
    score: float
    edge_support: float
    area_ratio: float


def line_intersection(first: tuple[float, float], second: tuple[float, float]) -> np.ndarray | None:
    rho1, theta1 = first; rho2, theta2 = second
    matrix = np.array([[np.cos(theta1), np.sin(theta1)], [np.cos(theta2), np.sin(theta2)]], dtype=float)
    if abs(np.linalg.det(matrix)) < 0.08:
        return None
    return np.linalg.solve(matrix, np.array([rho1, rho2], dtype=float))


def _angle_distance(first: float, second: float) -> float:
    distance = abs(first - second) % np.pi
    return min(distance, np.pi - distance)


def axial_mean(first: float, second: float) -> float:
    """Mean of undirected line-normal angles modulo pi."""
    return float((0.5 * np.arctan2(np.sin(2*first)+np.sin(2*second),
                                   np.cos(2*first)+np.cos(2*second))) % np.pi)


def aligned_rho_distance(first: tuple[float,float], second: tuple[float,float]) -> float:
    """Compare offsets after aligning equivalent line-normal directions."""
    rho2 = -second[0] if np.cos(first[1]-second[1]) < 0 else second[0]
    return abs(first[0]-rho2)


def _support(points: np.ndarray, distance: np.ndarray, tolerance: float = 3.0) -> float:
    values = []
    for start, end in zip(points, np.roll(points, -1, axis=0)):
        samples = np.linspace(start, end, max(10, int(np.linalg.norm(end - start))))
        x = np.clip(np.rint(samples[:, 0]).astype(int), 0, distance.shape[1] - 1)
        y = np.clip(np.rint(samples[:, 1]).astype(int), 0, distance.shape[0] - 1)
        values.append(float(np.mean(distance[y, x] <= tolerance)))
    return float(np.mean(values))


def hough_document_candidates(edge_map: np.ndarray, max_lines: int = 35, max_parallel_pairs: int = 40,
                              max_hypotheses: int = 800, time_budget_ms: float = 150.0,
                              min_area_ratio: float = 0.035, axial_geometry: bool = False) -> tuple[list[HoughCandidate], dict]:
    """Bounded standard-Hough fallback; confidence is a heuristic score, not probability."""
    started = perf_counter(); h, w = edge_map.shape
    detected = cv2.HoughLines(edge_map, 1, np.pi / 180, threshold=max(45, int(0.045 * max(h, w))))
    if detected is None:
        return [], {"line_count": 0, "pair_count": 0, "hypotheses_tested": 0, "timed_out": False}
    lines = [tuple(map(float, row[0])) for row in detected[:max_lines]]
    pairs = []
    for i, first in enumerate(lines):
        for j in range(i + 1, len(lines)):
            second = lines[j]
            separation = aligned_rho_distance(first, second) if axial_geometry else abs(first[0] - second[0])
            if _angle_distance(first[1], second[1]) < np.deg2rad(18) and separation > 0.07 * min(h, w):
                pairs.append((first, second, i + j))
    pairs = sorted(pairs, key=lambda item: item[2])[:max_parallel_pairs]
    distance = cv2.distanceTransform(cv2.bitwise_not(edge_map), cv2.DIST_L2, 3)
    candidates: list[HoughCandidate] = []; tested = 0; timed_out = False
    for first_index, first_pair in enumerate(pairs):
        mean_first = axial_mean(first_pair[0][1], first_pair[1][1]) if axial_geometry else (first_pair[0][1] + first_pair[1][1]) / 2
        for second_pair in pairs[first_index + 1:]:
            if tested >= max_hypotheses or (perf_counter() - started) * 1000 > time_budget_ms:
                timed_out = True; break
            mean_second = axial_mean(second_pair[0][1], second_pair[1][1]) if axial_geometry else (second_pair[0][1] + second_pair[1][1]) / 2
            if _angle_distance(mean_first, mean_second) < np.deg2rad(40): continue
            intersections = [line_intersection(first_pair[a], second_pair[b]) for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))]
            tested += 1
            if any(point is None for point in intersections): continue
            points = order_corners(np.asarray(intersections, dtype=np.float32))
            if not validate_quadrilateral(points, edge_map.shape, h * w * min_area_ratio): continue
            area_ratio = abs(cv2.contourArea(points)) / (h * w)
            if area_ratio > 0.90: continue
            edge_support = _support(points, distance)
            center = points.mean(axis=0)
            center_score = max(0.0, 1.0 - np.linalg.norm(center - [w/2, h/2]) / np.hypot(w/2, h/2))
            score = 0.65 * edge_support + 0.25 * min(1.0, area_ratio / 0.25) + 0.10 * center_score
            candidates.append(HoughCandidate(points, float(score), edge_support, float(area_ratio)))
        if timed_out: break
    candidates.sort(key=lambda item: -item.score)
    return candidates, {"line_count": len(lines), "pair_count": len(pairs), "hypotheses_tested": tested, "timed_out": timed_out}

