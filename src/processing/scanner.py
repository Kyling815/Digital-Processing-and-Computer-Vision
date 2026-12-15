from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np

from .contour_detection import find_document_contour
from .corner_detection import validate_quadrilateral
from .edge_detection import canny_edges, threshold_foreground
from .enhancement import enhance
from .homography import rectify
from .preprocessing import preprocess
from .detector import ImprovedDocumentDetector
from ..utils.config import load_config


@dataclass
class ScanResult:
    success: bool
    reason_code: str | None = None
    message: str = ""
    corners: np.ndarray | None = None
    homography: np.ndarray | None = None
    corrected_image: np.ndarray | None = None
    grayscale_image: np.ndarray | None = None
    binary_image: np.ndarray | None = None
    processing_time_ms: float = 0.0
    debug_images: dict[str, np.ndarray] = field(default_factory=dict)
    detection_method: str | None = None
    confidence: float = 0.0
    candidate_count: int = 0
    rejection_reasons: list[dict] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


class DocumentScanner:
    def __init__(self, config: dict | str | None = None):
        self.config = config if isinstance(config, dict) else load_config(config)

    def scan(self, image: np.ndarray, method: str | None = None, detector: str = "baseline",
             variant: str = "A7") -> ScanResult:
        started = perf_counter()
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return ScanResult(False, "IMAGE_READ_ERROR", "Input image is empty")
        try:
            if detector == "improved":
                detection = ImprovedDocumentDetector(self.config).detect(image, variant)
                if not detection.success:
                    return ScanResult(False, detection.reason_code, "No valid document candidate",
                                      processing_time_ms=(perf_counter()-started)*1000,
                                      debug_images=detection.debug_images, detection_method=detection.method,
                                      confidence=detection.confidence, candidate_count=detection.candidate_count,
                                      rejection_reasons=detection.rejection_reasons, diagnostics=detection.diagnostics)
                corners = detection.corners
                debug = detection.debug_images
                resized = debug["resized"]
                scale = resized.shape[1] / image.shape[1]
                corners_small = corners * scale
                overlay = resized.copy()
                cv2.polylines(overlay, [corners_small.astype(np.int32)], True, (0, 255, 0), 3)
                debug["detected_contour"] = overlay
                try:
                    corrected, matrix = rectify(image, corners, **self.config["homography"])
                except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
                    return ScanResult(False, "HOMOGRAPHY_FAILED", str(exc), corners=corners,
                                      processing_time_ms=(perf_counter()-started)*1000, debug_images=debug,
                                      detection_method=detection.method, confidence=detection.confidence,
                                      candidate_count=detection.candidate_count, diagnostics=detection.diagnostics)
                outputs = enhance(corrected, **self.config["enhancement"])
                return ScanResult(True, corners=corners, homography=matrix, corrected_image=outputs["color"],
                                  grayscale_image=outputs["grayscale"], binary_image=outputs["binary"],
                                  processing_time_ms=(perf_counter()-started)*1000,
                                  debug_images={**debug, "clahe": outputs["clahe"], "otsu": outputs["otsu"]},
                                  detection_method=detection.method, confidence=detection.confidence,
                                  candidate_count=detection.candidate_count,
                                  rejection_reasons=detection.rejection_reasons, diagnostics=detection.diagnostics)
            if detector != "baseline":
                return ScanResult(False, "INVALID_DETECTOR", f"Unknown detector: {detector}")
            resized, gray, scale = preprocess(image, **self.config["preprocessing"])
            edge_cfg = self.config["edge"]
            selected = method or edge_cfg.get("method", "canny")
            if selected == "canny":
                binary = canny_edges(gray, edge_cfg["canny_lower"], edge_cfg["canny_upper"], edge_cfg["morph_kernel"])
            elif selected == "threshold":
                binary = threshold_foreground(gray, edge_cfg.get("morph_kernel", 5))
            else:
                return ScanResult(False, "INVALID_METHOD", f"Unknown detection method: {selected}")
            corners_small, _ = find_document_contour(binary, **self.config["contour"])
            debug = {"resized": resized, "preprocessed_gray": gray, "edge_map": binary}
            if corners_small is None:
                return ScanResult(False, "NO_DOCUMENT_FOUND", "No valid four-point contour", processing_time_ms=(perf_counter()-started)*1000, debug_images=debug)
            corners = corners_small / scale
            if not validate_quadrilateral(corners, image.shape, min_area=image.shape[0]*image.shape[1]*self.config["contour"]["min_area_ratio"]):
                return ScanResult(False, "INVALID_QUADRILATERAL", processing_time_ms=(perf_counter()-started)*1000, debug_images=debug)
            overlay = resized.copy()
            cv2.polylines(overlay, [corners_small.astype(np.int32)], True, (0, 255, 0), 3)
            for index, (x, y) in enumerate(corners_small.astype(int)):
                cv2.putText(overlay, ("TL", "TR", "BR", "BL")[index], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            debug["detected_contour"] = overlay
            try:
                corrected, matrix = rectify(image, corners, **self.config["homography"])
            except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
                return ScanResult(False, "HOMOGRAPHY_FAILED", str(exc), corners=corners,
                                  processing_time_ms=(perf_counter()-started)*1000, debug_images=debug)
            outputs = enhance(corrected, **self.config["enhancement"])
            return ScanResult(True, corners=corners, homography=matrix, corrected_image=outputs["color"],
                              grayscale_image=outputs["grayscale"], binary_image=outputs["binary"],
                              processing_time_ms=(perf_counter()-started)*1000,
                              debug_images={**debug, "clahe": outputs["clahe"], "otsu": outputs["otsu"]})
        except (ValueError, cv2.error) as exc:
            return ScanResult(False, "PROCESSING_ERROR", str(exc), processing_time_ms=(perf_counter()-started)*1000)

