from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    opened: bool
    width: int
    height: int
    fps: float
    reported_frames: int
    codec: str

    def to_dict(self) -> dict:
        return asdict(self)


def inspect_video(path: str | Path) -> VideoMetadata:
    cap = cv2.VideoCapture(str(path))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
    result = VideoMetadata(str(path), cap.isOpened(), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                           int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), float(cap.get(cv2.CAP_PROP_FPS)),
                           int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), codec)
    cap.release()
    return result


def read_frame(path: str | Path, frame_index: int, one_based: bool = True) -> np.ndarray:
    zero_index = frame_index - 1 if one_based else frame_index
    if zero_index < 0:
        raise ValueError("Frame index must be positive when one_based=True")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, zero_index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise IndexError(f"Frame {frame_index} is not readable in {path}")
    return frame


def count_readable_frames(path: str | Path) -> int:
    cap = cv2.VideoCapture(str(path))
    count = 0
    while cap.isOpened():
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    return count

