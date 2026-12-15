from pathlib import Path

import pytest

from src.dataset.validator import validate_pair


def test_real_frame_alignment_if_available():
    video = Path("testDataset/background01/datasheet001.avi")
    if not video.exists(): pytest.skip("SmartDoc dataset unavailable")
    result = validate_pair(video, video.with_suffix(".gt.xml"), deep=False)
    assert result["valid"]
    assert result["video"]["reported_frames"] == result["annotation_frames"]

