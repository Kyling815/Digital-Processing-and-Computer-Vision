import cv2
import numpy as np

from src.processing.homography import estimate_homography_dlt, transform_points


def test_dlt_matches_known_projective_transform():
    source = np.array([[0, 0], [100, 0], [100, 80], [0, 80]], dtype=float)
    known = np.array([[1.1, 0.1, 20], [-0.05, 0.9, 30], [0.0008, -0.0003, 1]], dtype=float)
    destination = transform_points(source, known)
    estimated = estimate_homography_dlt(source, destination)
    assert np.allclose(transform_points(source, estimated), destination, atol=1e-6)


def test_dlt_agrees_with_opencv():
    source = np.float32([[10, 15], [200, 20], [180, 160], [20, 170]])
    destination = np.float32([[0, 0], [299, 0], [299, 199], [0, 199]])
    custom = estimate_homography_dlt(source, destination)
    reference = cv2.getPerspectiveTransform(source, destination)
    assert np.allclose(custom / custom[2, 2], reference / reference[2, 2], atol=1e-5)

