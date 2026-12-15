from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


class AnnotationError(ValueError):
    pass


@dataclass(frozen=True)
class FrameAnnotation:
    frame_index: int
    rejected: bool
    corners: dict[str, list[float]] | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AnnotationFile:
    path: str
    root_tag: str
    version: str | None
    generated: str | None
    source_sample_file: str | None
    software: dict[str, str]
    frames: tuple[FrameAnnotation, ...]


POINT_MAP = {"tl": "top_left", "tr": "top_right", "br": "bottom_right", "bl": "bottom_left"}


def parse_annotation(path: str | Path) -> AnnotationFile:
    path = Path(path)
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise AnnotationError(f"Invalid XML {path}: {exc}") from exc
    if root.tag not in {"ground_truth", "seg_result"}:
        raise AnnotationError(f"Unsupported root tag {root.tag!r} in {path}")
    container = root.find("segmentation_results")
    if container is None:
        raise AnnotationError(f"Missing segmentation_results in {path}")
    parsed: list[FrameAnnotation] = []
    seen: set[int] = set()
    for node in container.findall("frame"):
        try:
            index = int(node.attrib["index"])
        except (KeyError, ValueError) as exc:
            raise AnnotationError(f"Invalid frame index in {path}") from exc
        if index in seen:
            raise AnnotationError(f"Duplicate frame index {index} in {path}")
        seen.add(index)
        rejected = node.get("rejected", "false").lower() == "true"
        corners: dict[str, list[float]] | None = None
        if not rejected:
            points: dict[str, list[float]] = {}
            for point in node.findall("point"):
                name = POINT_MAP.get(point.get("name", ""))
                if name is None:
                    continue
                try:
                    points[name] = [float(point.attrib["x"]), float(point.attrib["y"])]
                except (KeyError, ValueError) as exc:
                    raise AnnotationError(f"Invalid point in frame {index} of {path}") from exc
            if set(points) != set(POINT_MAP.values()):
                raise AnnotationError(f"Frame {index} in {path} does not contain four named corners")
            corners = points
        parsed.append(FrameAnnotation(index, rejected, corners))
    software = root.find("software_used")
    source = root.findtext("source_sample_file")
    return AnnotationFile(
        path=str(path), root_tag=root.tag, version=root.get("version"), generated=root.get("generated"),
        source_sample_file=source, software=dict(software.attrib) if software is not None else {},
        frames=tuple(sorted(parsed, key=lambda item: item.frame_index)),
    )

