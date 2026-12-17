"""A8 candidate scoring and quality-aware cascade; A0--A7 remain in detector.py."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np

from .contour_detection import find_document_contour, generate_document_candidates
from .corner_detection import order_corners
from .edge_detection import detect_edges, lab_b_foreground, lab_b_polarity_masks
from .hough_detection import hough_document_candidates
from .preprocessing import preprocess


@dataclass
class ImageContext:
    original: np.ndarray
    working: np.ndarray
    gray: np.ndarray
    raw_gray: np.ndarray
    scale_x: float
    scale_y: float
    edge_map: np.ndarray
    edge_distance: np.ndarray

    def to_original(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points, np.float32) * np.array([1 / self.scale_x, 1 / self.scale_y], np.float32)


@dataclass
class DocumentCandidate:
    identifier: str
    corners: np.ndarray
    method: str
    stage: str
    metadata: dict = field(default_factory=dict)
    geometric_validity: bool = False
    edge_support: float = 0.0
    boundary_contrast: float = 0.0
    geometry_score: float = 0.0
    area_score: float = 0.0
    boundary_penalty: float = 0.0
    quality_score: float = 0.0
    rejection_reason: str | None = None

    def diagnostics(self) -> dict:
        return {"id": self.identifier, "method": self.method, "stage": self.stage,
                "corners_working": self.corners.tolist(), "metadata": self.metadata,
                "geometric_validity": self.geometric_validity, "edge_support": self.edge_support,
                "boundary_contrast": self.boundary_contrast, "geometry_score": self.geometry_score,
                "area_score": self.area_score, "boundary_penalty": self.boundary_penalty,
                "quality_score": self.quality_score, "rejection_reason": self.rejection_reason}


def make_context(image: np.ndarray, config: dict) -> ImageContext:
    if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a nonempty uint8 BGR image")
    working, gray, _ = preprocess(image, **config["preprocessing"])
    # Scoring evidence is independent of every generator's own mask.
    raw_gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(raw_gray, 50, 150)
    distance = cv2.distanceTransform(cv2.bitwise_not(edge), cv2.DIST_L2, 3)
    return ImageContext(image, working, gray, raw_gray, working.shape[1] / image.shape[1],
                        working.shape[0] / image.shape[0], edge, distance)


def validate_candidate(candidate: DocumentCandidate, context: ImageContext) -> bool:
    points = np.asarray(candidate.corners)
    h, w = context.working.shape[:2]
    if points.shape != (4, 2) or not np.isfinite(points).all():
        candidate.rejection_reason = "INVALID_COORDINATES"; return False
    if not cv2.isContourConvex(points.astype(np.float32)):
        candidate.rejection_reason = "SELF_INTERSECTION_OR_NONCONVEX"; return False
    points = order_corners(points)
    if min(np.linalg.norm(a - b) for i, a in enumerate(points) for b in points[i+1:]) < max(2.0, .003 * min(h, w)):
        candidate.rejection_reason = "DUPLICATE_OR_SHORT_EDGE"; return False
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < .01 * h * w:
        candidate.rejection_reason = "NONCONVEX_OR_DEGENERATE"; return False
    edge_lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if edge_lengths.min() < max(3.0, .01 * min(h, w)):
        candidate.rejection_reason = "SHORT_EDGE"; return False
    margin = .02 * max(h, w)
    if np.any(points[:, 0] < -margin) or np.any(points[:, 0] > w - 1 + margin) or np.any(points[:, 1] < -margin) or np.any(points[:, 1] > h - 1 + margin):
        candidate.rejection_reason = "OUT_OF_BOUNDS"; return False
    candidate.corners = points
    candidate.geometric_validity = True
    return True


def _side_samples(start: np.ndarray, end: np.ndarray, count: int = 60) -> np.ndarray:
    return np.linspace(start, end, count, dtype=np.float32)


def score_candidate(candidate: DocumentCandidate, context: ImageContext, cfg: dict) -> DocumentCandidate:
    if not validate_candidate(candidate, context): return candidate
    h, w = context.gray.shape
    gray = context.raw_gray
    center = candidate.corners.mean(axis=0)
    tolerance = max(2.0, .003 * max(h, w))
    offset = max(3.0, .006 * min(h, w))
    side_support, side_contrast = [], []
    for a, b in zip(candidate.corners, np.roll(candidate.corners, -1, axis=0)):
        line = _side_samples(a, b)
        x = np.clip(np.rint(line[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.rint(line[:, 1]).astype(int), 0, h - 1)
        side_support.append(float(np.mean(context.edge_distance[y, x] <= tolerance)))
        normal = np.array([-(b-a)[1], (b-a)[0]], np.float32) / np.linalg.norm(b-a)
        if np.dot(center - (a+b)/2, normal) < 0: normal = -normal
        inner, outer = line + offset * normal, line - offset * normal
        ix, iy = np.clip(np.rint(inner[:, 0]).astype(int), 0, w-1), np.clip(np.rint(inner[:, 1]).astype(int), 0, h-1)
        ox, oy = np.clip(np.rint(outer[:, 0]).astype(int), 0, w-1), np.clip(np.rint(outer[:, 1]).astype(int), 0, h-1)
        valid = ((outer[:, 0] >= 0) & (outer[:, 0] < w) & (outer[:, 1] >= 0) & (outer[:, 1] < h) &
                 (inner[:, 0] >= 0) & (inner[:, 0] < w) & (inner[:, 1] >= 0) & (inner[:, 1] < h))
        difference = np.abs(gray[iy, ix].astype(np.float32) - gray[oy, ox].astype(np.float32))
        side_contrast.append(float(np.clip(np.median(difference[valid]) / 50.0, 0, 1)) if valid.any() else 0.0)
    candidate.edge_support = float(.6 * np.mean(side_support) + .4 * np.min(side_support))
    candidate.boundary_contrast = float(.6 * np.mean(side_contrast) + .4 * np.min(side_contrast))
    lengths = np.linalg.norm(np.roll(candidate.corners, -1, axis=0) - candidate.corners, axis=1)
    candidate.geometry_score = float(np.clip(lengths.min() / (.08 * min(h, w)), 0, 1))
    area_ratio = cv2.contourArea(candidate.corners) / (h * w)
    candidate.area_score = float(np.clip(area_ratio / .15, 0, 1))
    border_distance = np.min(np.stack([candidate.corners[:, 0], candidate.corners[:, 1],
                                       w-1-candidate.corners[:, 0], h-1-candidate.corners[:, 1]], axis=1), axis=1)
    candidate.boundary_penalty = float(.08 * np.mean(border_distance < 2))
    weights = cfg.get("weights", {"edge": .4, "contrast": .25, "geometry": .2, "area": .15})
    candidate.quality_score = float(np.clip(weights["edge"]*candidate.edge_support +
        weights["contrast"]*candidate.boundary_contrast + weights["geometry"]*candidate.geometry_score +
        weights["area"]*candidate.area_score - candidate.boundary_penalty, 0, 1))
    return candidate


def rank_candidates(candidates: list[DocumentCandidate], similarity: float = .95) -> list[DocumentCandidate]:
    """Highest quality wins near-duplicate suppression; stable ties use identifier."""
    from ..evaluation.metrics import polygon_iou
    ranked = sorted((c for c in candidates if c.geometric_validity), key=lambda c: (-c.quality_score, c.identifier))
    selected = []
    for candidate in ranked:
        if not any(polygon_iou(candidate.corners, prior.corners) >= similarity for prior in selected):
            selected.append(candidate)
    return selected


def detect_a8(image: np.ndarray, config: dict, variant: str):
    """Returns the existing DetectionResult contract without changing A0--A7."""
    from .detector import DetectionResult
    started = perf_counter()
    if variant not in {"A8-Q", "A8-R"}: raise ValueError(f"Unknown A8 variant: {variant}")
    prep_started = perf_counter()
    try: context = make_context(image, config)
    except (ValueError, cv2.error) as exc:
        return DetectionResult(False, reason_code="INVALID_INPUT", processing_time_ms=(perf_counter()-started)*1000,
                               diagnostics={"reason": str(exc), "variant": variant})
    preprocessing_ms = (perf_counter()-prep_started)*1000
    cfg = config.get("a8", {})
    accept = float(cfg.get("accept_threshold", .70)); minimum = float(cfg.get("minimum_quality_threshold", .50))
    if not (0 <= minimum <= accept <= 1): raise ValueError("A8 thresholds require 0 <= minimum <= accept <= 1")
    candidates: list[DocumentCandidate] = []; stages = []; rejected = []
    scoring_ms = 0.0; selection_ms = 0.0
    def add(points, method, stage, metadata=None):
        nonlocal scoring_ms
        candidate = DocumentCandidate(f"{stage}:{len(candidates):04d}", np.asarray(points), method, stage, metadata or {})
        score_started = perf_counter()
        score_candidate(candidate, context, cfg)
        scoring_ms += (perf_counter()-score_started)*1000
        candidates.append(candidate)
        if candidate.rejection_reason: rejected.append({"id": candidate.identifier, "reason": candidate.rejection_reason})
    def best():
        nonlocal selection_ms
        select_started = perf_counter()
        ranked = rank_candidates(candidates, cfg.get("dedup_iou", .95))
        selection_ms += (perf_counter()-select_started)*1000
        return ranked[0] if ranked else None
    baseline_edges, _ = detect_edges(context.gray, mode="fixed", lower=50, upper=150,
                                     morphology="closing", morph_kernel=5, morph_iterations=1)
    _, baseline = find_document_contour(baseline_edges, min_area_ratio=.08, max_area_ratio=.98,
        epsilon_factors=config["contour"]["epsilon_factors"], max_candidates=config["contour"]["max_candidates"])
    for item in baseline: add(item["points"], "baseline_contour", "baseline", {"legacy_score": float(item["score"])})
    stages.append({"name": "baseline", "generated": len(baseline)})
    current = best()
    incumbent = current
    replacement_margin = float(cfg.get("replacement_margin", .02))
    def update_incumbent():
        nonlocal incumbent
        challenger = best()
        if challenger is not None and (incumbent is None or challenger.quality_score > incumbent.quality_score + replacement_margin):
            incumbent = challenger
    # A8-Q retains A7's stopping point. A8-R proceeds when quality is low.
    recover = current is None or (variant == "A8-R" and (current.quality_score < accept or cfg.get("force_recovery", False)))
    if recover:
        lab_count = 0
        cached_masks=(lab_b_polarity_masks(context.working,config.get("improvement_v2", {}).get("lab_b_kernel", 9))
                      if cfg.get('cache_lab_polarities',False) and variant=='A8-R' else None)
        for polarity in (("inverse", "normal") if variant == "A8-R" else ("inverse",)):
            mask = cached_masks[polarity] if cached_masks is not None else lab_b_foreground(
                context.working, config.get("improvement_v2", {}).get("lab_b_kernel", 9), inverse=(polarity == "inverse"))
            _, found = find_document_contour(mask, min_area_ratio=.03, max_area_ratio=.90,
                epsilon_factors=(.005,.01,.015,.02,.03,.04,.05,.07,.10), max_candidates=100)
            for item in found[:20]: add(item["points"], "lab_b_contour", "lab_b", {"polarity": polarity})
            lab_count += len(found[:20])
        stages.append({"name": "lab_b", "generated": lab_count})
        update_incumbent()
        if (variant == "A8-R" and (incumbent is None or incumbent.quality_score < accept or cfg.get("force_recovery", False))) or (variant == "A8-Q" and incumbent is None):
            repair = config.get("improvement_v2", {}).get("edge_repair", {"kernel": 7, "iterations": 2})
            repaired, _ = detect_edges(context.gray, mode="fixed", lower=50, upper=150, morphology="closing",
                                        morph_kernel=repair["kernel"], morph_iterations=repair["iterations"])
            cc = config.get("improvement_v2", {}).get("candidate", {})
            ranked, _ = generate_document_candidates(repaired, min_area_ratio=cc.get("min_area_ratio", .04),
                epsilon_factors=cc.get("epsilon_factors", (.01,.015,.02,.03,.04,.05,.07)),
                max_candidates=cc.get("max_candidates", 50), weights=cc.get("weights"), use_hull=True, use_min_area_rect=True)
            for item in ranked[:40]: add(item.points, item.source, "ranked_contours", {"legacy_score": item.score})
            stages.append({"name": "ranked_contours", "generated": len(ranked[:40])})
            update_incumbent()
            if ((variant == "A8-R" and (incumbent is None or incumbent.quality_score < accept or cfg.get("force_recovery", False))) or
                (variant == "A8-Q" and incumbent is None)) and int(cfg.get('max_recovery_stages',3)) >= 3:
                raw, _ = detect_edges(context.gray, mode="fixed", lower=30, upper=100, morphology="none")
                hough_cfg = dict(config.get("improvement_v2", {}).get("hough", {}))
                if variant == "A8-R":
                    # Fixed hypothesis count avoids clock-dependent candidate sets.
                    hough_cfg["time_budget_ms"] = float("inf")
                hough, info = hough_document_candidates(raw, **hough_cfg, axial_geometry=(variant == "A8-R"))
                for item in hough[:20]: add(item.points, "hough", "hough", {"legacy_score": item.score})
                stages.append({"name": "hough", "generated": len(hough[:20]), "diagnostics": info})
                update_incumbent()
    select_started = perf_counter()
    ranked = rank_candidates(candidates, cfg.get("dedup_iou", .95))
    selection_ms += (perf_counter()-select_started)*1000
    chosen = incumbent
    ambiguity = float(cfg.get("ambiguity_margin", 0))
    ambiguous = bool(chosen and len(ranked)>1 and ambiguity>0 and chosen.quality_score-ranked[1].quality_score<ambiguity)
    success = bool(chosen and chosen.quality_score >= minimum and not ambiguous)
    reason = None if success else ("NO_CANDIDATE" if chosen is None else "AMBIGUOUS_CANDIDATES" if ambiguous else "LOW_QUALITY_CANDIDATE")
    diagnostics = {"variant": variant, "stages": stages, "generated_count": len(candidates),
                   "evaluated_count": sum(c.geometric_validity for c in candidates),
                   "ranked_candidates": [c.diagnostics() for c in (ranked if cfg.get("diagnostic_all_candidates", False) else ranked[:10])],
                   "selected_candidate": chosen.diagnostics() if chosen else None,
                   "accept_threshold": accept, "minimum_quality_threshold": minimum,
                   "acceptance_reason": "EARLY_ACCEPT" if success and len(stages)==1 else "RECOVERED" if success else reason}
    elapsed_ms=(perf_counter()-started)*1000
    diagnostics["stage_runtimes_ms"]={"preprocessing":preprocessing_ms,"candidate_scoring":scoring_ms,
        "candidate_selection":selection_ms,
        "candidate_generation_and_overhead":max(0.0,elapsed_ms-preprocessing_ms-scoring_ms-selection_ms)}
    return DetectionResult(success, corners=context.to_original(chosen.corners) if success else None,
        method=chosen.method if chosen else None, confidence=chosen.quality_score if chosen else 0.0,
        candidate_count=len(candidates), rejection_reasons=rejected, processing_time_ms=(perf_counter()-started)*1000,
        reason_code=reason, debug_images={"resized": context.working, "preprocessed_gray": context.gray,
                                            "baseline_edge_map": baseline_edges}, diagnostics=diagnostics)
