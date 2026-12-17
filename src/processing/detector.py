from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np

from .contour_detection import find_document_contour, generate_document_candidates
from .edge_detection import detect_edges, lab_b_foreground
from .hough_detection import hough_document_candidates
from .preprocessing import preprocess


@dataclass
class DetectionResult:
    success: bool
    corners: np.ndarray | None = None
    method: str | None = None
    confidence: float = 0.0
    candidate_count: int = 0
    rejection_reasons: list[dict] = field(default_factory=list)
    processing_time_ms: float = 0.0
    reason_code: str | None = None
    debug_images: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)


class ImprovedDocumentDetector:
    """Conservative cascade: baseline first, recovery methods only after failure."""
    def __init__(self, config: dict):
        self.config = config

    def detect(self, image: np.ndarray, variant: str = "A7") -> DetectionResult:
        started = perf_counter()
        if variant.upper() in {"A9-D", "A9-S", "A9-E"}:
            from .document_aware import detect_a9
            return detect_a9(image, self.config, variant.upper())
        if variant.upper() in {"A8-Q", "A8-R"}:
            from .quality_aware import detect_a8
            return detect_a8(image, self.config, variant.upper())
        resized, gray, scale = preprocess(image, **self.config["preprocessing"])
        debug = {"resized": resized, "preprocessed_gray": gray}
        variant = variant.upper()
        improved_cfg = self.config.get("improvement_v2", {})
        repair_cfg = improved_cfg.get("edge_repair", {"kernel": 7, "iterations": 2})
        candidate_cfg = improved_cfg.get("candidate", {})
        modes = {
            "A0": ("fixed", 5, 1), "A1": ("median", 5, 1), "A2": ("fixed", 5, 1),
            "A3": ("fixed", repair_cfg["kernel"], repair_cfg["iterations"]),
            "A4": ("fixed", repair_cfg["kernel"], repair_cfg["iterations"]),
            "A5": ("fixed", repair_cfg["kernel"], repair_cfg["iterations"]),
            "A6": ("fixed", repair_cfg["kernel"], repair_cfg["iterations"]),
            "A7": ("fixed", repair_cfg["kernel"], repair_cfg["iterations"]),
        }
        if variant not in modes: raise ValueError(f"Unknown ablation variant: {variant}")
        if variant == "A7":
            baseline_edges, baseline_edge_info = detect_edges(gray, mode="fixed", lower=50, upper=150,
                                                              morphology="closing", morph_kernel=5, morph_iterations=1)
            baseline_points, baseline_candidates = find_document_contour(
                baseline_edges, min_area_ratio=0.08, max_area_ratio=0.98,
                epsilon_factors=self.config["contour"]["epsilon_factors"],
                max_candidates=self.config["contour"]["max_candidates"])
            debug["baseline_edge_map"] = baseline_edges
            if baseline_points is not None:
                return self._finish(baseline_points, scale, "baseline_contour", 1.0, len(baseline_candidates), [],
                                    started, debug, {"edge": baseline_edge_info, "stages": [{"name": "baseline", "candidate_count": len(baseline_candidates)}]})
            # Validation showed chroma segmentation is the most reliable recovery
            # for low-contrast warm surfaces; run it before more permissive ranks.
            color_mask = lab_b_foreground(resized, improved_cfg.get("lab_b_kernel", 9))
            debug["lab_b_mask"] = color_mask
            color_points, color_candidates = find_document_contour(
                color_mask, min_area_ratio=0.03, max_area_ratio=0.90,
                epsilon_factors=(0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10),
                max_candidates=100)
            if color_points is not None:
                diagnostics = {"edge": baseline_edge_info, "stages": [
                    {"name": "baseline", "candidate_count": 0},
                    {"name": "lab_b_fallback", "candidate_count": len(color_candidates)}]}
                return self._finish(color_points, scale, "lab_b_contour", 0.70, len(color_candidates), [],
                                    started, debug, diagnostics)
        mode, kernel, iterations = modes[variant]
        # A0 is byte-for-byte equivalent in thresholds/morphology to the historical path.
        edges, edge_info = detect_edges(gray, mode=mode, lower=50, upper=150, morphology="closing",
                                        morph_kernel=kernel, morph_iterations=iterations,
                                        use_clahe=(variant == "A2"))
        debug["edge_map"] = edges
        diagnostics = {"edge": edge_info, "stages": []}
        if variant in {"A0", "A1", "A2", "A3"}:
            corners, candidates = find_document_contour(edges, min_area_ratio=0.08 if variant in {"A0", "A1", "A2"} else 0.04,
                                                         max_area_ratio=0.98,
                                                         epsilon_factors=self.config["contour"]["epsilon_factors"],
                                                         max_candidates=self.config["contour"]["max_candidates"])
            return self._finish(corners, scale, "contour", 1.0 if corners is not None else 0.0,
                                len(candidates), [], started, debug, diagnostics)
        ranked, rejected = generate_document_candidates(edges, min_area_ratio=candidate_cfg.get("min_area_ratio", 0.04),
                                                         epsilon_factors=candidate_cfg.get("epsilon_factors", (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07)),
                                                         max_candidates=candidate_cfg.get("max_candidates", 50),
                                                         weights=candidate_cfg.get("weights"), use_hull=True,
                                                         use_min_area_rect=(variant in {"A5", "A6", "A7"}))
        diagnostics["stages"].append({"name": "ranked_contours", "candidate_count": len(ranked)})
        if ranked:
            best = ranked[0]
            diagnostics["selected_candidate"] = best.diagnostics()
            return self._finish(best.points, scale, "ranked_contour", best.score, len(ranked), rejected,
                                started, debug, diagnostics)
        if variant in {"A6", "A7"}:
            raw_edges, _ = detect_edges(gray, mode="fixed", lower=30, upper=100, morphology="none")
            hough, hough_info = hough_document_candidates(raw_edges, **improved_cfg.get("hough", {}))
            debug["hough_edge_map"] = raw_edges; diagnostics["hough"] = hough_info
            if hough:
                best = hough[0]
                return self._finish(best.points, scale, "hough", best.score, len(hough), rejected,
                                    started, debug, diagnostics)
        return self._finish(None, scale, None, 0.0, 0, rejected, started, debug, diagnostics)

    @staticmethod
    def _finish(points, scale, method, confidence, count, rejected, started, debug, diagnostics):
        elapsed = (perf_counter() - started) * 1000
        if points is None:
            return DetectionResult(False, method=method, confidence=confidence, candidate_count=count,
                                   rejection_reasons=rejected, processing_time_ms=elapsed,
                                   reason_code="NO_DOCUMENT_FOUND", debug_images=debug, diagnostics=diagnostics)
        return DetectionResult(True, corners=points / scale, method=method, confidence=float(confidence),
                               candidate_count=count, rejection_reasons=rejected, processing_time_ms=elapsed,
                               debug_images=debug, diagnostics=diagnostics)

