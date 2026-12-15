from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from .frame_extractor import extract_frame
from .video_reader import inspect_video
from .xml_parser import parse_annotation


DEFAULT_TYPES = ("datasheet", "letter", "paper", "patent")


def _document_type(stem: str) -> str:
    return "".join(ch for ch in stem if not ch.isdigit())


def _allocate_groups(videos: list[Path], targets: dict[str, int], seed: int) -> dict[Path, str]:
    """Assign whole videos to splits with a deterministic greedy balance."""
    rng = random.Random(seed)
    shuffled = videos[:]
    rng.shuffle(shuffled)
    assigned: dict[Path, str] = {}
    group_counts = {name: 0 for name in targets}
    # Allocate groups in target proportions. Sampling counts are finalized later.
    total_target = max(1, sum(targets.values()))
    for video in shuffled:
        split = min(targets, key=lambda key: group_counts[key] / max(targets[key] / total_target, 1e-9))
        assigned[video] = split
        group_counts[split] += 1
    return assigned


def build_dataset(dataset: str | Path, output: str | Path, max_images: int = 150, seed: int = 42,
                  allowed_types: tuple[str, ...] = DEFAULT_TYPES) -> dict:
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    repo_root = dataset.parent
    videos = [p for p in sorted(dataset.glob("background*/*.avi")) if _document_type(p.stem) in allowed_types]
    targets = {"development": round(max_images * 80 / 150), "validation": round(max_images * 30 / 150)}
    targets["test"] = max_images - targets["development"] - targets["validation"]
    assignments = _allocate_groups(videos, targets, seed)
    by_split: dict[str, list[Path]] = defaultdict(list)
    for video, split in assignments.items():
        by_split[split].append(video)
    rng = random.Random(seed)
    rows: list[dict] = []
    annotations: dict[str, dict] = {split: {} for split in targets}
    for split, target in targets.items():
        groups = by_split[split]
        if not groups:
            continue
        base, remainder = divmod(target, len(groups))
        for group_number, video in enumerate(sorted(groups)):
            annotation = parse_annotation(video.with_suffix(".gt.xml"))
            valid = [item for item in annotation.frames if not item.rejected and item.corners]
            desired = min(len(valid), base + (1 if group_number < remainder else 0))
            if desired <= 0:
                continue
            # Stratified positions with a small deterministic jitter avoid adjacent frames.
            positions = []
            for bucket in range(desired):
                lo = bucket * len(valid) // desired
                hi = max(lo + 1, (bucket + 1) * len(valid) // desired)
                positions.append(rng.randrange(lo, hi))
            metadata = inspect_video(video)
            for pos in sorted(set(positions)):
                item = valid[pos]
                image_id = f"{video.parent.name}_{video.stem}_f{item.frame_index:04d}"
                relative_image = Path("data") / "processed" / split / "images" / f"{image_id}.jpg"
                image_path = repo_root / relative_image
                extract_frame(video, item.frame_index, image_path)
                annotations[split][image_id] = {
                    "frame_index": item.frame_index, "corners": item.corners,
                    "source_xml": video.with_suffix(".gt.xml").relative_to(repo_root).as_posix(),
                }
                rows.append({
                    "image_id": image_id, "image_path": relative_image.as_posix(),
                    "source_video": video.relative_to(repo_root).as_posix(), "source_background": video.parent.name,
                    "document_id": video.stem, "document_type": _document_type(video.stem),
                    "frame_index": item.frame_index, "width": metadata.width, "height": metadata.height,
                    "split": split, "language_status": "unverified", "annotation_valid": True,
                })
    output.mkdir(parents=True, exist_ok=True)
    for split, content in annotations.items():
        split_dir = output / split
        split_dir.mkdir(parents=True, exist_ok=True)
        with (split_dir / "annotations.json").open("w", encoding="utf-8") as handle:
            json.dump(content, handle, indent=2)
    manifest_path = output.parent / "manifest.csv"
    fields = ["image_id", "image_path", "source_video", "source_background", "document_id", "document_type",
              "frame_index", "width", "height", "split", "language_status", "annotation_valid"]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    report = {"seed": seed, "requested_images": max_images, "actual_images": len(rows),
              "allowed_document_types": list(allowed_types), "split_counts": {s: sum(r["split"] == s for r in rows) for s in targets},
              "leakage_free_by_video": len({r["source_video"] for r in rows}) == sum(len({r["source_video"] for r in rows if r["split"] == s}) for s in targets)}
    with (output.parent / "dataset_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report

