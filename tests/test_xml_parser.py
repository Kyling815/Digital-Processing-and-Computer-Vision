from pathlib import Path

import pytest

from src.dataset.xml_parser import AnnotationError, parse_annotation


def test_parse_real_schema_if_available():
    path = Path("testDataset/background01/datasheet001.gt.xml")
    if not path.exists(): pytest.skip("SmartDoc dataset unavailable")
    result = parse_annotation(path)
    assert result.root_tag == "ground_truth"
    assert result.frames[0].frame_index == 1
    assert list(result.frames[0].corners) == ["bottom_left", "top_left", "top_right", "bottom_right"]


def test_rejects_missing_corners(tmp_path):
    path = tmp_path / "bad.xml"
    path.write_text("<ground_truth><segmentation_results><frame index='1' rejected='false'/></segmentation_results></ground_truth>")
    with pytest.raises(AnnotationError): parse_annotation(path)

