from __future__ import annotations

from pathlib import Path

from .video_reader import read_frame
from ..utils.image_io import write_image


def extract_frame(video_path: str | Path, frame_index: int, output_path: str | Path) -> Path:
    image = read_frame(video_path, frame_index, one_based=True)
    write_image(output_path, image)
    return Path(output_path)
