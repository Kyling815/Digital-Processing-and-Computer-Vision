from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import corner_error, normalized_corner_error, polygon_iou, summarize
from ..processing.detector import ImprovedDocumentDetector
from ..utils.config import load_config
from ..utils.image_io import read_image, write_image


VARIANT_LABELS = {
    "A0": "Original baseline", "A1": "Median adaptive Canny", "A2": "Additional CLAHE + Canny",
    "A3": "Canny + stronger closing", "A4": "Multi-epsilon/hull candidates",
    "A5": "Candidate ranking + min-area recovery", "A6": "Ranked contours + Hough",
    "A7": "Frozen conservative hybrid",
}


def _ground_truth(annotation: dict) -> np.ndarray:
    c = annotation["corners"]
    return np.asarray([c["top_left"], c["top_right"], c["bottom_right"], c["bottom_left"]], np.float32)


def load_samples(dataset: str | Path) -> list[dict]:
    dataset = Path(dataset)
    manifest_path = dataset.parent / "manifest.csv"
    manifest = {row["image_id"]: row for row in csv.DictReader(manifest_path.open(encoding="utf-8"))}
    samples = []
    for split in ("development", "validation", "test"):
        annotations = json.loads((dataset / split / "annotations.json").read_text(encoding="utf-8"))
        for image_id, annotation in annotations.items():
            row = manifest[image_id]
            samples.append({"image_id": image_id, "image_path": dataset / split / "images" / f"{image_id}.jpg",
                            "annotation": annotation, "split": split, "source_video": row["source_video"],
                            "background": row["source_background"], "document_type": row["document_type"]})
    return samples


def evaluate_variant(samples: list[dict], detector: ImprovedDocumentDetector, variant: str) -> list[dict]:
    records = []
    for sample in samples:
        image = read_image(sample["image_path"]); gt = _ground_truth(sample["annotation"])
        result = detector.detect(image, variant)
        iou = polygon_iou(result.corners, gt) if result.success else 0.0
        error = corner_error(result.corners, gt)["mean"] if result.success else None
        records.append({"image_id": sample["image_id"], "split": sample["split"],
                        "source_video": sample["source_video"], "background": sample["background"],
                        "document_type": sample["document_type"], "width": image.shape[1], "height": image.shape[0],
                        "variant": variant, "variant_label": VARIANT_LABELS[variant], "valid_prediction": result.success,
                        "successful_iou_0_90": iou >= 0.90, "method": result.method, "confidence": result.confidence,
                        "candidate_count": result.candidate_count, "reason_code": result.reason_code,
                        "iou": iou, "corner_error_px": error,
                        "normalized_corner_error": normalized_corner_error(result.corners, gt, image.shape) if result.success else None,
                        "processing_time_ms": result.processing_time_ms,
                        "ground_truth_polygon": json.dumps(gt.tolist()),
                        "predicted_polygon": json.dumps(result.corners.tolist()) if result.success else "",
                        "rejection_reason_count": len(result.rejection_reasons)})
    return records


def _write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)


def baseline_audit(records: list[dict], output: Path) -> dict:
    valid = [row for row in records if row["valid_prediction"]]
    audit = {"metric_definitions": {
        "valid_prediction": "Detector returned a geometrically valid four-corner polygon.",
        "successful_detection": "Polygon IoU with ground truth is at least 0.90.",
        "mean_iou": "Arithmetic mean over every evaluated image; failures have IoU 0.",
        "corner_error": "Mean Euclidean distance across ordered corners; undefined for failures."},
        "total_images": len(records), "valid_prediction_count": len(valid),
        "valid_predictions_iou_ge_0_90": sum(row["iou"] >= 0.90 for row in valid),
        "valid_predictions_iou_lt_0_90": sum(row["iou"] < 0.90 for row in valid),
        "invalid_prediction_count": len(records) - len(valid),
        "mean_iou_including_failures": float(np.mean([row["iou"] for row in records])),
        "mean_iou_conditional_on_valid": float(np.mean([row["iou"] for row in valid])),
        "median_corner_error_valid_px": float(np.median([row["corner_error_px"] for row in valid])),
        "historical_test_data_observed": True}
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8"); return audit


def _categorize_failure(base: dict, variants: dict[str, dict]) -> tuple[str, list[str], str]:
    if base["valid_prediction"] and base["iou"] < 0.90:
        return "F6", ["F6"], "A quadrilateral was returned but its IoU is below 0.90."
    if not base["valid_prediction"]:
        flags = []
        if variants["A3"]["successful_iou_0_90"]: flags.append("F2")
        if variants["A4"]["successful_iou_0_90"] or variants["A5"]["successful_iou_0_90"]: flags.append("F4")
        if variants["A6"]["successful_iou_0_90"] and not variants["A5"]["successful_iou_0_90"]: flags.append("F1")
        if variants["A7"]["method"] == "lab_b_contour" and variants["A7"]["successful_iou_0_90"]: flags.append("F1")
        if not flags: flags.append("F8")
        explanations = {"F1": "Recovered by alternate edge/line evidence.", "F2": "Recovered by stronger closing, indicating fragmentation.",
                        "F4": "Recovered by multi-epsilon/hull polygon generation.", "F8": "Diagnostics did not isolate one reliable cause."}
        return flags[0], flags, " ".join(explanations[flag] for flag in flags)
    return "NONE", [], "Baseline success."


def failure_analysis(samples: list[dict], all_records: dict[str, list[dict]], detector: ImprovedDocumentDetector,
                     output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True); records = []
    indexed = {variant: {row["image_id"]: row for row in rows} for variant, rows in all_records.items()}
    sample_map = {sample["image_id"]: sample for sample in samples}
    for image_id, base in indexed["A0"].items():
        if base["successful_iou_0_90"]: continue
        variants = {variant: rows[image_id] for variant, rows in indexed.items()}
        primary, flags, evidence = _categorize_failure(base, variants)
        row = dict(base); row.update({"primary_failure_category": primary, "diagnostic_flags": "|".join(flags),
                                     "diagnostic_evidence": evidence, "improved_iou": variants["A7"]["iou"],
                                     "improved_method": variants["A7"]["method"]})
        records.append(row)
        sample = sample_map[image_id]; image = read_image(sample["image_path"]); gt = _ground_truth(sample["annotation"])
        baseline_result = detector.detect(image, "A0"); gray = baseline_result.debug_images["preprocessed_gray"]
        edges = baseline_result.debug_images["edge_map"]; contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidate_view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(candidate_view, sorted(contours, key=cv2.contourArea, reverse=True)[:20], -1, (0, 255, 255), 1)
        overlay = image.copy(); cv2.polylines(overlay, [gt.astype(np.int32)], True, (255, 0, 0), 4)
        if base["predicted_polygon"]:
            cv2.polylines(overlay, [np.asarray(json.loads(base["predicted_polygon"]), np.int32)], True, (0, 0, 255), 4)
        improved = variants["A7"]
        if improved["predicted_polygon"]:
            cv2.polylines(overlay, [np.asarray(json.loads(improved["predicted_polygon"]), np.int32)], True, (0, 255, 0), 4)
        panels = [_panel(image, "Original"), _panel(gray, "Grayscale"), _panel(edges, "Baseline edges"),
                  _panel(candidate_view, "Top contours"), _panel(overlay, f"{primary} | base {base['iou']:.3f} | A7 {improved['iou']:.3f}")]
        write_image(output / "visualizations" / f"{image_id}.jpg", cv2.hconcat(panels))
    _write_csv(output / "failure_analysis.csv", records)
    frame = pd.DataFrame(records)
    by_background = frame.groupby(["background", "primary_failure_category"], dropna=False).size().reset_index(name="count")
    by_document = frame.groupby(["document_type", "primary_failure_category"], dropna=False).size().reset_index(name="count")
    by_background.to_csv(output / "failure_by_background.csv", index=False)
    by_document.to_csv(output / "failure_by_document_type.csv", index=False)
    summary = {"failure_count": len(records), "category_counts": dict(Counter(row["primary_failure_category"] for row in records)),
               "diagnostic_flags_are_evidence_based_but_not_manual_ground_truth_labels": True}
    (output / "failure_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _panel(image: np.ndarray, label: str, width: int = 400, height: int = 260) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    scale = min(width / bgr.shape[1], (height - 35) / bgr.shape[0]); resized = cv2.resize(bgr, None, fx=scale, fy=scale)
    panel = np.full((height, width, 3), 245, np.uint8); y = 35 + (height-35-resized.shape[0])//2; x=(width-resized.shape[1])//2
    panel[y:y+resized.shape[0], x:x+resized.shape[1]] = resized; cv2.putText(panel, label[:52], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,0,0), 1)
    return panel


def _variant_summary(records: list[dict]) -> dict:
    core = summarize([{"iou": row["iou"], "corner_error_px": row["corner_error_px"],
                       "processing_time_ms": row["processing_time_ms"]} for row in records])
    core["valid_prediction_rate"] = sum(row["valid_prediction"] for row in records) / len(records)
    core["valid_prediction_count"] = sum(row["valid_prediction"] for row in records)
    return core


def _cluster_bootstrap(base: list[dict], improved: list[dict], iterations: int = 1000, seed: int = 42) -> dict:
    base_map = {row["image_id"]: row for row in base}; pairs = [(row, base_map[row["image_id"]]) for row in improved]
    clusters = defaultdict(list)
    for improved_row, base_row in pairs: clusters[improved_row["source_video"]].append((improved_row, base_row))
    names = list(clusters); rng = np.random.default_rng(seed); rate_diffs=[]; iou_diffs=[]
    for _ in range(iterations):
        sampled = rng.choice(names, len(names), replace=True); rows=[pair for name in sampled for pair in clusters[name]]
        rate_diffs.append(np.mean([a["successful_iou_0_90"] for a,b in rows])-np.mean([b["successful_iou_0_90"] for a,b in rows]))
        iou_diffs.append(np.mean([a["iou"] for a,b in rows])-np.mean([b["iou"] for a,b in rows]))
    def interval(values): return [float(x) for x in np.percentile(values, [2.5, 50, 97.5])]
    # Exact two-sided McNemar binomial test without a SciPy dependency.
    discordant_improved = sum(a["successful_iou_0_90"] and not b["successful_iou_0_90"] for a,b in pairs)
    discordant_base = sum(b["successful_iou_0_90"] and not a["successful_iou_0_90"] for a,b in pairs)
    n = discordant_improved + discordant_base; k = min(discordant_improved, discordant_base)
    p_value = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n)) if n else 1.0
    return {"cluster_count": len(names), "bootstrap_iterations": iterations,
            "success_rate_difference_95pct_cluster_bootstrap": interval(rate_diffs),
            "mean_iou_difference_95pct_cluster_bootstrap": interval(iou_diffs),
            "mcnemar_improved_only": discordant_improved, "mcnemar_baseline_only": discordant_base,
            "mcnemar_exact_two_sided_p": p_value,
            "caution": "The historical test split was previously observed; intervals describe this sample and are not proof of external generalization."}


def comparison_visualizations(samples: list[dict], base: list[dict], improved: list[dict], output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True); sample_map={s["image_id"]:s for s in samples}; b={r["image_id"]:r for r in base}; a={r["image_id"]:r for r in improved}
    improved_ids=[i for i in a if a[i]["iou"]>=.9 and b[i]["iou"]<.9]
    unsuccessful=[i for i in a if a[i]["iou"]<.9]
    regressions=[i for i in a if a[i]["iou"]+0.05 < b[i]["iou"]]
    selected=[("improved",x) for x in improved_ids[:10]]+[("unsuccessful",x) for x in unsuccessful[:5]]+[("regression",x) for x in regressions]
    for category,image_id in selected:
        s=sample_map[image_id]; image=read_image(s["image_path"]); gt=_ground_truth(s["annotation"])
        overlays=[]
        for title,row,color in (("Baseline",b[image_id],(0,0,255)),("Improved",a[image_id],(0,255,0))):
            view=image.copy();cv2.polylines(view,[gt.astype(np.int32)],True,(255,0,0),4)
            if row["predicted_polygon"]:cv2.polylines(view,[np.asarray(json.loads(row["predicted_polygon"]),np.int32)],True,color,4)
            overlays.append(_panel(view,f"{title}: IoU {row['iou']:.3f} | {row['method']}"))
        write_image(output/category/f"{image_id}.jpg",cv2.hconcat(overlays))
    return {"improved_available":len(improved_ids),"improved_shown":min(10,len(improved_ids)),
            "unsuccessful_available":len(unsuccessful),"unsuccessful_shown":min(5,len(unsuccessful)),
            "regressions_available":len(regressions),"regressions_shown":len(regressions)}


def run_improvement_v2(dataset: str | Path = "data/processed", output: str | Path = "results/improvement_v2",
                       config: str | Path = "configs/default.yaml") -> dict:
    output=Path(output); output.mkdir(parents=True,exist_ok=True); samples=load_samples(dataset); detector=ImprovedDocumentDetector(load_config(config))
    all_records={}
    for variant in VARIANT_LABELS:
        records=evaluate_variant(samples,detector,variant);all_records[variant]=records
        _write_csv(output/"ablations"/f"{variant.lower()}_per_image.csv",records)
    audit=baseline_audit(all_records["A0"],output/"baseline_audit.json")
    rows=[]
    for variant,records in all_records.items():
        for scope,selected in (("development_validation",[r for r in records if r["split"]!="test"]),("test",[r for r in records if r["split"]=="test"]),("all_observed",records)):
            summary=_variant_summary(selected);rows.append({"variant":variant,"label":VARIANT_LABELS[variant],"scope":scope,**summary})
    _write_csv(output/"ablations"/"ablation_summary.csv",rows)
    per_background=[]
    for variant,records in all_records.items():
        for (scope,bg),group in pd.DataFrame(records).groupby([pd.DataFrame(records)["split"].map(lambda x:"test" if x=="test" else "development_validation"),"background"]):
            items=group.to_dict("records");per_background.append({"variant":variant,"scope":scope,"background":bg,**_variant_summary(items)})
    _write_csv(output/"ablations"/"per_background.csv",per_background)
    chart=pd.DataFrame([r for r in rows if r["scope"]=="development_validation"])
    fig,axes=plt.subplots(1,3,figsize=(14,4));axes[0].bar(chart.variant,chart.success_rate);axes[0].set_title("Success @ IoU 0.90");axes[1].bar(chart.variant,chart.mean_iou);axes[1].set_title("Mean IoU");axes[2].bar(chart.variant,chart.average_time_ms);axes[2].set_title("Runtime (ms)")
    fig.tight_layout();fig.savefig(output/"ablations"/"ablation_comparison.png",dpi=160);plt.close(fig)
    failures=failure_analysis(samples,all_records,detector,output/"failure_analysis")
    visuals=comparison_visualizations(samples,all_records["A0"],all_records["A7"],output/"comparisons")
    statistics=_cluster_bootstrap(all_records["A0"],all_records["A7"]);(output/"statistical_evaluation.json").write_text(json.dumps(statistics,indent=2),encoding="utf-8")
    report={"protocol":{"tuning_splits":["development","validation"],"frozen_variant":"A7","final_split":"test","historical_test_previously_observed":True},
            "baseline_audit":audit,"failure_summary":failures,"visualization_counts":visuals,"statistics":statistics,
            "baseline_all":_variant_summary(all_records["A0"]),"improved_all":_variant_summary(all_records["A7"]),
            "baseline_test":_variant_summary([r for r in all_records["A0"] if r["split"]=="test"]),
            "improved_test":_variant_summary([r for r in all_records["A7"] if r["split"]=="test"])}
    (output/"final_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8");return report

