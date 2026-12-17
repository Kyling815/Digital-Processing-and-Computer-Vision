"""Iteration 3 paired detector and complete-scanner evaluation."""
from __future__ import annotations

import csv
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .improvement_v2 import load_samples, _ground_truth, _cluster_bootstrap
from .metrics import corner_error, normalized_corner_error, polygon_iou
from ..processing.scanner import DocumentScanner
from ..utils.image_io import read_image


VARIANTS = ("A0", "A7", "A8-Q", "A8-R")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _summary(rows: list[dict]) -> dict:
    if not rows: return {"count": 0}
    iou = np.array([r["iou"] for r in rows], float)
    accepted = [r for r in rows if r["accepted"]]
    times = np.array([r["end_to_end_runtime_ms"] for r in rows], float)
    complete = [r for r in rows if r["scan_success"]]
    return {"count": len(rows), "accepted": len(accepted), "rejected": len(rows)-len(accepted),
            "acceptance_rate": len(accepted)/len(rows), "mean_iou_all": float(iou.mean()),
            "mean_iou_accepted": float(np.mean([r["iou"] for r in accepted])) if accepted else None,
            "median_iou": float(np.median(iou)),
            **{f"success_at_{int(t*100)}": float(np.mean(iou >= t)) for t in (.75,.85,.90,.95)},
            "median_corner_error_px": float(np.median([r["corner_error_px"] for r in accepted])) if accepted else None,
            "rectification_completion_rate": len(complete)/len(accepted) if accepted else None,
            "end_to_end_completion_rate": len(complete)/len(rows),
            "verified_end_to_end_success_rate": sum(r["scan_success"] and r["iou"]>=.9 for r in rows)/len(rows),
            "runtime_mean_ms": float(times.mean()), "runtime_median_ms": float(np.median(times)),
            "runtime_p95_ms": float(np.percentile(times,95)), "runtime_max_ms": float(times.max()),
            "detection_runtime_mean_ms": float(np.mean([r["detection_runtime_ms"] for r in rows])),
            "recovery_invocation_rate": float(np.mean([r["recovery_stages"]>0 for r in rows])),
            "candidate_count_mean": float(np.mean([r["candidate_count"] for r in rows]))}


def _paired(rows: list[dict], first: str, second: str) -> dict:
    by = {(r["image_id"],r["variant"]):r for r in rows}
    pairs = [(by[(image_id,first)],row) for (image_id,variant),row in by.items()
             if variant==second and (image_id,first) in by and by[(image_id,first)]["accepted"] and row["accepted"]]
    differences = np.array([b["corner_error_px"]-a["corner_error_px"] for a,b in pairs],float)
    return {"first":first,"second":second,"paired_count":len(pairs),
            "mean_error_difference_px":float(differences.mean()) if len(pairs) else None,
            "median_error_difference_px":float(np.median(differences)) if len(pairs) else None,
            "improved":int(np.sum(differences<-.01)),"unchanged":int(np.sum(np.abs(differences)<=.01)),
            "worsened":int(np.sum(differences>.01))}


def evaluate(dataset: str | Path, output: str | Path, config: str | Path,
             splits: tuple[str,...], variants: tuple[str,...] = VARIANTS) -> dict:
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    samples = [s for s in load_samples(dataset) if s["split"] in splits]
    scanner = DocumentScanner(config)
    rows = []
    for sample in samples:
        image = read_image(sample["image_path"])
        gt = _ground_truth(sample["annotation"])
        for variant in variants:
            result = scanner.scan(image, detector="improved", variant=variant)
            detection = result.detection_result
            accepted = bool(detection and detection.success)
            predicted = detection.corners if accepted else None
            iou = polygon_iou(predicted, gt) if accepted else 0.0
            stages = detection.diagnostics.get("stages",[]) if detection else []
            rows.append({"image_id":sample["image_id"],"split":sample["split"],
                         "source_video":sample["source_video"],"background":sample["background"],
                         "variant":variant,"accepted":accepted,"detection_status":detection.reason_code if detection else result.reason_code,
                         "scan_success":result.success,"scan_status":result.reason_code or "SUCCESS",
                         "method":detection.method if detection else None,
                         "quality_score":detection.confidence if detection and variant.startswith("A8") else None,
                         "iou":iou,"corner_error_px":corner_error(predicted,gt)["mean"] if accepted else None,
                         "normalized_corner_error":normalized_corner_error(predicted,gt,image.shape) if accepted else None,
                         "candidate_count":detection.candidate_count if detection else 0,
                         "recovery_stages":max(0,len(stages)-1),
                         "detection_runtime_ms":detection.processing_time_ms if detection else result.processing_time_ms,
                         "rectification_runtime_ms":result.stage_runtimes_ms.get("rectification"),
                         "enhancement_runtime_ms":result.stage_runtimes_ms.get("enhancement"),
                         "end_to_end_runtime_ms":result.processing_time_ms,
                         "stage_runtimes_ms":json.dumps(result.stage_runtimes_ms),
                         "output_quality":json.dumps(result.output_quality),
                         "predicted_polygon":json.dumps(predicted.tolist()) if accepted else "",
                         "selected_components":json.dumps(detection.diagnostics.get("selected_candidate")) if detection and variant.startswith("A8") else ""})
    _write_csv(output/"end_to_end_per_image.csv",rows)
    summary = {split:{variant:_summary([r for r in rows if r["split"]==split and r["variant"]==variant])
                       for variant in variants} for split in splits}
    summary["per_background"] = {split:{bg:{variant:_summary([r for r in rows if r["split"]==split and r["background"]==bg and r["variant"]==variant])
                                               for variant in variants} for bg in sorted({r["background"] for r in rows if r["split"]==split})} for split in splits}
    summary["paired_corner"] = {split:[_paired([r for r in rows if r["split"]==split],a,b)
                                  for a,b in (("A0","A7"),("A7","A8-R"),("A8-Q","A8-R")) if a in variants and b in variants] for split in splits}
    summary["environment"] = {"python":sys.version.split()[0],"opencv":cv2.__version__,"numpy":np.__version__,
                              "platform":platform.platform(),"processor":platform.processor(),
                              "opencv_threads":cv2.getNumThreads(),"timing_scope":"decoded image to ScanResult; excludes disk I/O and UI"}
    summary["protocol"] = {"splits":splits,"variants":variants,"iou_correct_threshold":.9,
                           "historical_test_previously_observed":True,
                           "negative_calibration_available":False}
    if "A7" in variants and "A8-R" in variants:
        summary["paired_cluster_bootstrap"]={}
        for split in splits:
            def prepared(variant):
                return [{"image_id":r["image_id"],"source_video":r["source_video"],"iou":r["iou"],
                         "successful_iou_0_90":r["iou"]>=.9} for r in rows if r["split"]==split and r["variant"]==variant]
            summary["paired_cluster_bootstrap"][split]=_cluster_bootstrap(prepared("A7"),prepared("A8-R"),iterations=1000)
    if "validation" in splits:
        curve=[]
        for variant in variants:
            if not variant.startswith("A8"): continue
            selected=[r for r in rows if r["split"]=="validation" and r["variant"]==variant]
            for threshold in (.5,.6,.7,.8,.9):
                kept=[r for r in selected if r["accepted"] and r["quality_score"] is not None and r["quality_score"]>=threshold]
                curve.append({"variant":variant,"posthoc_quality_threshold":threshold,
                              "accepted":len(kept),"total_positive":len(selected),
                              "coverage":len(kept)/len(selected) if selected else None,
                              "selective_risk_at_iou_90":sum(r["iou"]<.9 for r in kept)/len(kept) if kept else None})
        _write_csv(output/"validation_risk_coverage.csv",curve)
    (output/"summary_metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    figures=output/"figures";figures.mkdir(exist_ok=True)
    scope="validation" if "validation" in splits else splits[-1]
    labels=list(variants)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,key,title in zip(axes,("mean_iou_all","success_at_90","runtime_mean_ms"),
                            ("Mean IoU, all positives","Success @ IoU 0.90","End-to-end runtime (ms)")):
        ax.bar(labels,[summary[scope][v][key] for v in labels]);ax.set_title(title);ax.tick_params(axis='x',rotation=35)
        if key!="runtime_mean_ms":ax.set_ylim(0,1)
    fig.suptitle(f"{scope} split; measured scans")
    fig.tight_layout();fig.savefig(figures/"scanner_comparison.png",dpi=150);plt.close(fig)
    return summary


def external_manifest_status(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists(): return {"status":"PENDING DATA","reason":f"Missing {path}"}
    with path.open(encoding="utf-8",newline="") as handle: rows=list(csv.DictReader(handle))
    if not rows: return {"status":"PENDING DATA","reason":"External manifest has no verified images"}
    required={"image_id","image_path","present","corners","source","verified_english"}
    if not required.issubset(rows[0]): return {"status":"INVALID MANIFEST","missing_columns":sorted(required-set(rows[0]))}
    errors=[]; seen=set()
    for row in rows:
        if not row["image_id"] or row["image_id"] in seen: errors.append(f"{row['image_id']}: missing or duplicate image_id")
        seen.add(row["image_id"])
        if not row["source"].strip(): errors.append(f"{row['image_id']}: missing acquisition source")
        image_path=Path(row["image_path"])
        if not image_path.is_absolute(): image_path=path.parent/image_path
        if not image_path.exists(): errors.append(f"{row['image_id']}: missing image")
        if row["present"] not in {"0","1"}: errors.append(f"{row['image_id']}: invalid present flag")
        if row["present"]=="1":
            if row["verified_english"]!="1": errors.append(f"{row['image_id']}: English scope not verified")
            try:
                corners=np.asarray(json.loads(row["corners"]),float)
                if corners.shape!=(4,2) or not np.isfinite(corners).all(): raise ValueError()
            except (ValueError,TypeError): errors.append(f"{row['image_id']}: invalid corners")
    return {"status":"READY" if not errors else "INVALID MANIFEST","count":len(rows),"errors":errors}


def evaluate_external(manifest: str | Path, output: str | Path, config: str | Path) -> dict:
    status=external_manifest_status(manifest)
    if status["status"]!="READY": return status
    manifest=Path(manifest); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    with manifest.open(encoding="utf-8",newline="") as handle: samples=list(csv.DictReader(handle))
    scanner=DocumentScanner(config); records=[]
    for sample in samples:
        image_path=Path(sample["image_path"])
        if not image_path.is_absolute(): image_path=manifest.parent/image_path
        image=read_image(image_path); present=sample["present"]=="1"
        gt=np.asarray(json.loads(sample["corners"]),np.float32) if present else None
        for variant in VARIANTS:
            result=scanner.scan(image,detector="improved",variant=variant)
            detection=result.detection_result
            accepted=bool(detection and detection.success)
            iou=polygon_iou(detection.corners,gt) if present and accepted else None
            records.append({"image_id":sample["image_id"],"present":present,"variant":variant,
                            "accepted":accepted,"scan_success":result.success,"iou":iou,
                            "correct_positive":bool(present and iou is not None and iou>=.9),
                            "false_positive":bool(not present and accepted),
                            "status":result.reason_code or "SUCCESS","runtime_ms":result.processing_time_ms})
    _write_csv(output/"external_evaluation.csv",records)
    report={}
    for variant in VARIANTS:
        pos=[r for r in records if r["variant"]==variant and r["present"]]
        neg=[r for r in records if r["variant"]==variant and not r["present"]]
        report[variant]={"positive_count":len(pos),"negative_count":len(neg),
                         "positive_success_at_90":sum(r["correct_positive"] for r in pos),
                         "false_positive_count":sum(r["false_positive"] for r in neg),
                         "correct_rejection_count":sum(not r["accepted"] for r in neg)}
    (output/"external_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
