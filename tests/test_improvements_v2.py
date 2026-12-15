import cv2
import numpy as np

from src.evaluation.metrics import polygon_iou, summarize
from src.processing.contour_detection import generate_document_candidates
from src.processing.edge_detection import adaptive_canny_thresholds, detect_edges
from src.processing.hough_detection import hough_document_candidates, line_intersection


def synthetic_document(fragmented=False):
    image = np.zeros((400, 600), np.uint8)
    points = np.array([[120, 80], [500, 100], [470, 330], [100, 310]], np.int32)
    if fragmented:
        for start, end in zip(points, np.roll(points, -1, axis=0)):
            for a, b in ((0.0, .42), (.58, 1.0)):
                cv2.line(image, tuple((start+(end-start)*a).astype(int)), tuple((start+(end-start)*b).astype(int)), 255, 3)
    else:
        cv2.polylines(image, [points], True, 255, 3)
    return image


def test_adaptive_median_threshold_calculation():
    gray = np.full((20, 20), 100, np.uint8)
    assert adaptive_canny_thresholds(gray, "median", sigma=.25) == (75, 125)


def test_adaptive_gradient_thresholds_are_ordered():
    gray = np.tile(np.arange(100, dtype=np.uint8), (100, 1))
    lower, upper = adaptive_canny_thresholds(gray, "gradient")
    assert 0 <= lower < upper <= 255


def test_empty_edge_map_has_no_candidates():
    candidates, reasons = generate_document_candidates(np.zeros((300, 400), np.uint8))
    assert candidates == []
    hough, diagnostics = hough_document_candidates(np.zeros((300, 400), np.uint8))
    assert hough == [] and diagnostics["line_count"] == 0


def test_multi_epsilon_recovers_synthetic_quad():
    candidates, _ = generate_document_candidates(synthetic_document(), min_area_ratio=.05,
                                                 epsilon_factors=(.005, .01, .02, .04))
    assert candidates
    expected = np.array([[120, 80], [500, 100], [470, 330], [100, 310]], np.float32)
    assert polygon_iou(candidates[0].points, expected) > .95


def test_duplicate_candidates_are_suppressed():
    candidates, _ = generate_document_candidates(synthetic_document(), min_area_ratio=.05,
                                                 epsilon_factors=(.01, .015, .02, .03))
    for index, first in enumerate(candidates):
        for second in candidates[index+1:]:
            assert np.mean(np.linalg.norm(first.points-second.points, axis=1)) >= 4


def test_candidate_ranking_is_deterministic():
    first, _ = generate_document_candidates(synthetic_document(), min_area_ratio=.05)
    second, _ = generate_document_candidates(synthetic_document(), min_area_ratio=.05)
    assert [item.score for item in first] == [item.score for item in second]
    assert np.array_equal(first[0].points, second[0].points)


def test_fragmented_boundary_repaired_by_closing():
    edges = synthetic_document(fragmented=True)
    repaired, _ = detect_edges(edges, lower=20, upper=60, morphology="closing", morph_kernel=9, morph_iterations=2)
    assert np.count_nonzero(repaired) > 0


def test_hough_line_intersection_and_parallel_rejection():
    point = line_intersection((10, 0), (20, np.pi/2))
    assert np.allclose(point, [10, 20])
    assert line_intersection((10, 0), (20, .01)) is None


def test_hough_invalid_line_combinations_do_not_crash():
    edges = np.zeros((300, 400), np.uint8)
    cv2.line(edges, (10, 50), (390, 50), 255, 2)
    candidates, _ = hough_document_candidates(edges)
    assert candidates == []


def test_metric_consistency_for_invalid_prediction():
    result = summarize([{"iou": 0.0, "corner_error_px": None, "processing_time_ms": 1.0}])
    assert result["valid_prediction_count"] == 0
    assert result["mean_iou"] == 0.0
    assert result["mean_corner_error_px"] is None

