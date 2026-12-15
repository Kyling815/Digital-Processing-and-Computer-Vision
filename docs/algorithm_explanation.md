# Classical document-scanning algorithms

## Gaussian filtering and preprocessing

The scanner first rescales the image while preserving its aspect ratio. A Gaussian kernel reduces sensor noise before differentiation. A larger kernel suppresses more texture but can also weaken thin page boundaries, so `gaussian_kernel` is configurable. Optional CLAHE improves local contrast without requiring a learned model. See Szeliski (2nd ed.), the image-processing and filtering discussion.

## Canny edge detection

Canny consists conceptually of Gaussian smoothing, gradient estimation, non-maximum suppression, double thresholding, and hysteresis edge tracking. OpenCV executes these stages in `cv2.Canny`; this project exposes the lower and upper thresholds and performs morphological closing only after Canny. The threshold baseline instead uses Otsu foreground segmentation and must still pass the same contour/polygon detector.

## Contours and polygon approximation

Closed boundaries are recovered with `findContours`. Candidates are ranked deterministically by area, simplified with Douglas–Peucker (`approxPolyDP`), and accepted only when they have four distinct vertices, are convex, cover a configurable fraction of the image, and have non-degenerate edges. A failed search is reported; the image rectangle is never substituted silently.

## Corner localization

The four polygon vertices are sorted by polar angle around their centroid, rotated to begin at the top-most vertex, and oriented toward the right side. This avoids depending solely on sum/difference coordinate heuristics. Convexity and image-bound checks reject invalid quadrilaterals. The internal order is TL, TR, BR, BL; SmartDoc's XML order BL, TL, TR, BR is mapped by its point names.

## Homography and perspective warping

A planar point is mapped as `x' ~ Hx`. The custom implementation normalizes both point sets, constructs the homogeneous DLT system, solves it using SVD, then denormalizes the matrix. Normalization improves numerical stability. The result is compared with OpenCV's four-point reference transform. `warpPerspective` performs inverse resampling into a rectangle whose dimensions come from opposing side lengths. See Szeliski's chapters on feature-based alignment and image warping.

## Enhancement

The rectified color image is retained. Grayscale, CLAHE, global Otsu thresholding, and local adaptive Gaussian thresholding produce alternative scans. Adaptive thresholding is often more tolerant of uneven illumination, while Otsu is simpler and can work well for a clean, bimodal intensity distribution. Neither method is universally superior, and visual comparisons are not a substitute for a reference-based quality metric.

