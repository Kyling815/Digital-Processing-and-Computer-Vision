from __future__ import annotations

import csv
from copy import deepcopy
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..processing.enhancement import enhance
from ..processing.homography import estimate_homography_dlt, rectify, transform_points
from ..processing.scanner import DocumentScanner
from ..utils.config import load_config
from ..utils.image_io import read_image, write_image
from .metrics import polygon_iou


def create_corner_group_report(exp01_csv: str | Path, output: str | Path) -> list[dict]:
    data = pd.read_csv(exp01_csv)
    extracted = data["image_id"].str.extract(r"^(background\d+)_([A-Za-z]+)\d+_f\d+$")
    data["background"] = extracted[0]
    data["document_type"] = extracted[1]
    valid = data.dropna(subset=["corner_error_px"])
    records: list[dict] = []
    for (background, document_type), group in data.groupby(["background", "document_type"], dropna=False):
        errors = valid[(valid["background"] == background) & (valid["document_type"] == document_type)]["corner_error_px"]
        records.append({"background": background, "document_type": document_type, "evaluated_count": int(len(group)),
                        "valid_prediction_count": int(len(errors)), "mean_iou": float(group["iou"].mean()),
                        "mean_corner_error_px": float(errors.mean()) if len(errors) else None,
                        "median_corner_error_px": float(errors.median()) if len(errors) else None})
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
    if records:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    return records


def run_homography_experiment(output: str | Path, seed: int = 42, cases: int = 30) -> dict:
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    source = np.array([[0, 0], [600, 0], [600, 800], [0, 800]], dtype=np.float64)
    rows = []
    for case in range(cases):
        perturbation = rng.uniform(-120, 120, size=(4, 2))
        destination = source + perturbation + np.array([180, 120])
        custom = estimate_homography_dlt(source, destination)
        opencv = cv2.getPerspectiveTransform(source.astype(np.float32), destination.astype(np.float32))
        custom_error = float(np.linalg.norm(transform_points(source, custom) - destination, axis=1).mean())
        opencv_error = float(np.linalg.norm(transform_points(source, opencv) - destination, axis=1).mean())
        matrix_difference = float(np.linalg.norm(custom/custom[2, 2] - opencv/opencv[2, 2]))
        rows.append({"case": case, "custom_reprojection_error_px": custom_error,
                     "opencv_reprojection_error_px": opencv_error, "normalized_matrix_l2_difference": matrix_difference})
    with (output / "exp03_homography.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {"cases": cases, "seed": seed,
               "custom_mean_reprojection_error_px": float(np.mean([r["custom_reprojection_error_px"] for r in rows])),
               "opencv_mean_reprojection_error_px": float(np.mean([r["opencv_reprojection_error_px"] for r in rows])),
               "mean_normalized_matrix_l2_difference": float(np.mean([r["normalized_matrix_l2_difference"] for r in rows]))}
    (output / "exp03_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _fit_panel(image: np.ndarray, size: tuple[int, int] = (480, 640)) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    h, w = bgr.shape[:2]; scale = min(size[0] / w, size[1] / h)
    resized = cv2.resize(bgr, (max(1, int(w*scale)), max(1, int(h*scale))))
    panel = np.full((size[1], size[0], 3), 245, np.uint8)
    y, x = (size[1]-resized.shape[0])//2, (size[0]-resized.shape[1])//2
    panel[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    return panel


def create_enhancement_comparisons(dataset: str | Path, output: str | Path, limit: int = 5) -> dict:
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    created = []
    for split in ("test", "validation", "development"):
        path = dataset / split / "annotations.json"
        if not path.exists(): continue
        annotations = json.loads(path.read_text(encoding="utf-8"))
        for image_id, annotation in annotations.items():
            if len(created) >= limit: break
            image = read_image(dataset / split / "images" / f"{image_id}.jpg")
            c = annotation["corners"]
            gt = np.array([c["top_left"], c["top_right"], c["bottom_right"], c["bottom_left"]], np.float32)
            corrected, _ = rectify(image, gt, method="custom")  # explicit oracle enhancement experiment
            modes = enhance(corrected)
            panels = [_fit_panel(modes[name]) for name in ("color", "grayscale", "otsu", "binary")]
            comparison = cv2.hconcat(panels)
            for index, label in enumerate(("Color", "Grayscale", "Otsu", "Adaptive")):
                cv2.putText(comparison, label, (index*480+12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            destination = output / f"exp04_{image_id}.jpg"
            write_image(destination, comparison); created.append(str(destination))
        if len(created) >= limit: break
    report = {"comparison_count": len(created), "uses_ground_truth_for_rectification": True,
              "note": "Oracle rectification isolates enhancement; ground truth is not used by scanner inference.", "files": created}
    (output / "exp04_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_gaussian_kernel_experiment(dataset: str | Path, output: str | Path, config: str | Path | None,
                                   kernels: tuple[int, ...] = (3, 5, 9), limit: int | None = None) -> dict:
    dataset, output = Path(dataset), Path(output)
    samples = []
    for split in ("development", "validation", "test"):
        path = dataset / split / "annotations.json"
        if not path.exists(): continue
        for image_id, annotation in json.loads(path.read_text(encoding="utf-8")).items():
            samples.append((dataset / split / "images" / f"{image_id}.jpg", annotation))
    samples = samples[:limit]
    rows = []
    for kernel in kernels:
        settings = deepcopy(load_config(config)); settings["preprocessing"]["gaussian_kernel"] = kernel
        scanner = DocumentScanner(settings)
        for image_path, annotation in samples:
            image = read_image(image_path); result = scanner.scan(image, "canny")
            c = annotation["corners"]
            gt = np.array([c["top_left"], c["top_right"], c["bottom_right"], c["bottom_left"]], np.float32)
            iou = polygon_iou(result.corners, gt) if result.success else 0.0
            rows.append({"gaussian_kernel": kernel, "image_id": image_path.stem, "detected": result.success,
                         "iou": iou, "success_at_0_90": iou >= 0.90, "processing_time_ms": result.processing_time_ms})
    with (output / "exp00_gaussian_kernels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for kernel in kernels:
        selected = [row for row in rows if row["gaussian_kernel"] == kernel]
        summary[str(kernel)] = {"mean_iou": float(np.mean([row["iou"] for row in selected])),
                                "success_rate_at_0_90": float(np.mean([row["success_at_0_90"] for row in selected])),
                                "average_time_ms": float(np.mean([row["processing_time_ms"] for row in selected]))}
    (output / "exp00_gaussian_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

