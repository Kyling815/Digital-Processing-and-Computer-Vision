from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, asdict

from .corner_detection import order_corners, validate_quadrilateral


@dataclass
class DocumentCandidate:
    points: np.ndarray
    score: float
    area_score: float
    edge_support_score: float
    approximation_score: float
    geometry_score: float
    contour_rank: int
    epsilon: float
    source: str = "contour"

    def diagnostics(self) -> dict:
        result = asdict(self); result["points"] = self.points.tolist(); return result


def _edge_support(points: np.ndarray, binary: np.ndarray, tolerance: float = 3.0) -> float:
    distance = cv2.distanceTransform(cv2.bitwise_not(binary), cv2.DIST_L2, 3)
    supports = []
    for start, end in zip(points, np.roll(points, -1, axis=0)):
        samples = np.linspace(start, end, max(10, int(np.linalg.norm(end - start))))
        x = np.clip(np.rint(samples[:, 0]).astype(int), 0, binary.shape[1] - 1)
        y = np.clip(np.rint(samples[:, 1]).astype(int), 0, binary.shape[0] - 1)
        supports.append(float(np.mean(distance[y, x] <= tolerance)))
    return float(np.mean(supports))


def _geometry_score(points: np.ndarray) -> float:
    vectors = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(vectors, axis=1)
    if np.min(lengths) < 1e-6:
        return 0.0
    angle_scores = []
    for index in range(4):
        a = -vectors[index - 1]; b = vectors[index]
        cosine = abs(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
        angle_scores.append(1.0 - np.clip(cosine, 0, 1))
    balance = min(lengths[0], lengths[2]) / max(lengths[0], lengths[2])
    balance += min(lengths[1], lengths[3]) / max(lengths[1], lengths[3])
    return float(0.6 * np.mean(angle_scores) + 0.4 * balance / 2)


def generate_document_candidates(binary: np.ndarray, min_area_ratio: float = 0.04, max_area_ratio: float = 0.98,
                                 epsilon_factors=(0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07),
                                 max_candidates: int = 50, weights: dict | None = None,
                                 use_hull: bool = True, use_min_area_rect: bool = False) -> tuple[list[DocumentCandidate], list[dict]]:
    weights = weights or {"area": 0.20, "edge_support": 0.45, "approximation": 0.20, "geometry": 0.15}
    image_area = binary.shape[0] * binary.shape[1]
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_candidates]
    accepted: list[DocumentCandidate] = []; rejections: list[dict] = []
    for rank, original in enumerate(contours):
        area = cv2.contourArea(original); ratio = area / image_area
        if not min_area_ratio <= ratio <= max_area_ratio:
            rejections.append({"contour_rank": rank, "reason": "AREA_OUT_OF_RANGE", "area_ratio": ratio}); continue
        sources = [("contour", original)]
        if use_hull: sources.append(("convex_hull", cv2.convexHull(original)))
        produced = False
        for source, contour in sources:
            perimeter = cv2.arcLength(contour, True)
            for epsilon in epsilon_factors:
                polygon = cv2.approxPolyDP(contour, epsilon * perimeter, True)
                if len(polygon) != 4: continue
                points = order_corners(polygon.reshape(4, 2).astype(np.float32))
                if not validate_quadrilateral(points, binary.shape, image_area * min_area_ratio): continue
                # Suppress near-identical hypotheses deterministically.
                if any(float(np.mean(np.linalg.norm(candidate.points - points, axis=1))) < 4.0 for candidate in accepted): continue
                polygon_area = abs(cv2.contourArea(points))
                area_score = float(np.clip(polygon_area / (0.35 * image_area), 0, 1))
                edge_score = _edge_support(points, binary)
                approximation = float(min(area, polygon_area) / max(area, polygon_area, 1.0))
                geometry = _geometry_score(points)
                score = (weights["area"] * area_score + weights["edge_support"] * edge_score +
                         weights["approximation"] * approximation + weights["geometry"] * geometry)
                accepted.append(DocumentCandidate(points, score, area_score, edge_score, approximation, geometry,
                                                  rank, float(epsilon), source)); produced = True
        if use_min_area_rect and not produced:
            points = order_corners(cv2.boxPoints(cv2.minAreaRect(original)))
            if validate_quadrilateral(points, binary.shape, image_area * min_area_ratio):
                edge_score = _edge_support(points, binary); geometry = _geometry_score(points)
                area_score = float(np.clip(abs(cv2.contourArea(points)) / (0.35 * image_area), 0, 1))
                score = weights["area"]*area_score + weights["edge_support"]*edge_score + weights["geometry"]*geometry
                accepted.append(DocumentCandidate(points, score, area_score, edge_score, 0.0, geometry, rank, 0.0, "min_area_rect"))
                produced = True
        if not produced: rejections.append({"contour_rank": rank, "reason": "NO_VALID_QUADRILATERAL", "area_ratio": ratio})
    accepted.sort(key=lambda item: (-item.score, item.contour_rank, item.epsilon, item.source))
    return accepted, rejections


def find_document_contour(binary: np.ndarray, min_area_ratio: float = 0.08, max_area_ratio: float = 0.98,
                          epsilon_factors: list[float] | tuple[float, ...] = (0.02, 0.03, 0.04, 0.05),
                          max_candidates: int = 20) -> tuple[np.ndarray | None, list[dict]]:
    image_area = binary.shape[0] * binary.shape[1]
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_candidates]
    candidates: list[dict] = []
    for rank, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        ratio = area / image_area
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        perimeter = cv2.arcLength(contour, True)
        for epsilon in epsilon_factors:
            polygon = cv2.approxPolyDP(contour, epsilon * perimeter, True)
            if len(polygon) != 4:
                continue
            points = polygon.reshape(4, 2).astype(np.float32)
            if not validate_quadrilateral(points, binary.shape, min_area=image_area * min_area_ratio):
                continue
            ordered = order_corners(points)
            rectangularity = area / max(cv2.contourArea(cv2.boxPoints(cv2.minAreaRect(contour))), 1.0)
            score = ratio + 0.05 * rectangularity - rank * 1e-6 - epsilon * 1e-7
            candidates.append({"points": ordered, "area_ratio": ratio, "score": score, "epsilon": epsilon})
            break
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return (candidates[0]["points"] if candidates else None), candidates

