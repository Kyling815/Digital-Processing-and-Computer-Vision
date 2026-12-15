import numpy as np

from src.evaluation.metrics import corner_error, polygon_iou, summarize


def test_identical_polygon_metrics():
    polygon = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    assert polygon_iou(polygon, polygon) == 1.0
    assert corner_error(polygon, polygon)["mean"] == 0.0


def test_failure_is_iou_zero_and_error_undefined():
    summary = summarize([{"iou": 0.0, "corner_error_px": None, "processing_time_ms": 10.0}])
    assert summary["success_rate"] == 0.0
    assert summary["valid_prediction_count"] == 0
    assert summary["mean_corner_error_px"] is None

