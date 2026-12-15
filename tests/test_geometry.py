import numpy as np

from src.processing.corner_detection import order_corners, validate_quadrilateral


def test_corner_ordering_from_shuffled_points():
    points = np.array([[90, 80], [10, 10], [5, 90], [100, 20]], dtype=float)
    ordered = order_corners(points)
    assert np.allclose(ordered, [[10, 10], [100, 20], [90, 80], [5, 90]])


def test_invalid_concave_quadrilateral():
    assert not validate_quadrilateral(np.array([[0, 0], [10, 0], [5, 2], [0, 10]]))


def test_rotated_page_still_starts_at_top_left():
    points = np.array([[1175, 211], [1315, 733], [787, 778], [755, 230]], dtype=float)
    assert np.allclose(order_corners(points), [[755, 230], [1175, 211], [1315, 733], [787, 778]])

