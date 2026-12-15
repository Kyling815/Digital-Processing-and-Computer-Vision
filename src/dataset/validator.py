from __future__ import annotations

from pathlib import Path

from .video_reader import count_readable_frames, inspect_video
from .xml_parser import AnnotationError, parse_annotation


def validate_pair(video_path: str | Path, xml_path: str | Path, deep: bool = False) -> dict:
    issues: list[str] = []
    metadata = inspect_video(video_path)
    if not metadata.opened:
        issues.append("VIDEO_OPEN_FAILED")
    try:
        annotation = parse_annotation(xml_path)
        indices = [item.frame_index for item in annotation.frames]
        expected = list(range(1, len(indices) + 1))
        if indices != expected:
            issues.append("NON_CONTIGUOUS_ONE_BASED_INDICES")
        if metadata.reported_frames != len(indices):
            issues.append("FRAME_COUNT_MISMATCH")
    except AnnotationError as exc:
        annotation = None
        issues.append(f"XML_ERROR: {exc}")
    readable = count_readable_frames(video_path) if deep and metadata.opened else None
    if readable is not None and annotation and readable != len(annotation.frames):
        issues.append("READABLE_FRAME_COUNT_MISMATCH")
    return {"video": metadata.to_dict(), "xml_path": str(xml_path), "annotation_frames": len(annotation.frames) if annotation else None,
            "readable_frames": readable, "valid": not issues, "issues": issues}


def inspect_dataset(dataset: str | Path, deep: bool = False) -> dict:
    dataset = Path(dataset)
    records = []
    for video in sorted(dataset.glob("background*/*.avi")):
        xml = video.with_suffix(".gt.xml")
        if not xml.exists():
            records.append({"video": {"path": str(video)}, "valid": False, "issues": ["MISSING_XML"]})
        else:
            records.append(validate_pair(video, xml, deep=deep))
    xml_without_video = [str(p) for p in dataset.glob("background*/*.gt.xml") if not p.with_suffix("").with_suffix(".avi").exists()]
    return {"dataset": str(dataset), "video_count": len(records), "valid_pair_count": sum(r["valid"] for r in records),
            "xml_without_video": xml_without_video, "records": records}

