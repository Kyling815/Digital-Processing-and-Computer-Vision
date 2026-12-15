import numpy as np

from src.processing.scanner import DocumentScanner


def test_blank_image_returns_structured_failure():
    result = DocumentScanner().scan(np.zeros((400, 600, 3), dtype=np.uint8))
    assert not result.success
    assert result.reason_code == "NO_DOCUMENT_FOUND"

