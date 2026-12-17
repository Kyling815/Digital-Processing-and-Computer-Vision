"""Guard the publisher-corner conversion used for external ground truth."""

import numpy as np

from scripts.acquire_mendeley_external import parse_gt


def test_mendeley_v3_pixel_corner_order():
    observed = b'543,751,504,2164,3633,2315,3680,777,"Samsung SM-J500F"\n'
    corners, camera = parse_gt(observed)
    np.testing.assert_array_equal(corners,
                                  [[543, 751], [3680, 777], [3633, 2315], [504, 2164]])
    assert camera == 'Samsung SM-J500F'
