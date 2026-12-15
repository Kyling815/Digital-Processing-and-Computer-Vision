from __future__ import annotations

import csv
import json
import platform
from pathlib import Path

import cv2
import numpy as np

from .metrics import corner_error, normalized_corner_error, polygon_iou, summarize
from ..processing.scanner import DocumentScanner
from ..utils.image_io import read_image, write_image


def _corners(annotation: dict) -> np.ndarray:
    c = annotation["corners"]
    return np.asarray([c["top_left"], c["top_right"], c["bottom_right"], c["bottom_left"]], dtype=np.float32)


def evaluate_processed(dataset: str | Path, output: str | Path, config: str | Path | None = None,
                       success_threshold: float = 0.90, limit: int | None = None,
                       methods: tuple[str, ...] = ("canny", "threshold")) -> dict:
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scanner = DocumentScanner(config)
    all_summaries: dict[str, dict] = {}
    for method in methods:
        records: list[dict] = []
        samples: list[tuple[Path, dict]] = []
        for split in ("development", "validation", "test"):
            annotation_path = dataset / split / "annotations.json"
            if not annotation_path.exists():
                continue
            content = json.loads(annotation_path.read_text(encoding="utf-8"))
            for image_id, annotation in content.items():
                samples.append((dataset / split / "images" / f"{image_id}.jpg", annotation))
        for image_path, annotation in samples[:limit]:
            try:
                image = read_image(image_path)
                result = scanner.scan(image, method=method)
                gt = _corners(annotation)
                iou = polygon_iou(result.corners, gt) if result.success else 0.0
                error = corner_error(result.corners, gt)["mean"] if result.success else None
                normalized = normalized_corner_error(result.corners, gt, image.shape) if result.success else None
                records.append({"image_id": image_path.stem, "method": method, "success": result.success,
                                "reason_code": result.reason_code, "iou": iou, "corner_error_px": error,
                                "normalized_corner_error": normalized, "processing_time_ms": result.processing_time_ms})
                case_dir = output / ("success_cases" if iou >= success_threshold else "failure_cases") / method
                if len(list(case_dir.glob("*.jpg"))) < 5:
                    overlay = image.copy()
                    cv2.polylines(overlay, [gt.astype(np.int32)], True, (255, 0, 0), 4)
                    if result.corners is not None:
                        cv2.polylines(overlay, [result.corners.astype(np.int32)], True, (0, 255, 0), 4)
                    write_image(case_dir / f"{image_path.stem}.jpg", overlay)
            except Exception as exc:  # isolate malformed samples in a batch benchmark
                records.append({"image_id": image_path.stem, "method": method, "success": False,
                                "reason_code": f"EVALUATION_ERROR: {exc}", "iou": 0.0,
                                "corner_error_px": None, "normalized_corner_error": None, "processing_time_ms": 0.0})
        csv_path = output / f"exp01_{method}.csv"
        if records:
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
        all_summaries[method] = summarize(records, success_threshold)
    report = {"system": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()},
              "iou_success_threshold": success_threshold, "methods": all_summaries}
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

