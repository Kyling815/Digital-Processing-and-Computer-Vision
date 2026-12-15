# Algorithm improvements — iteration 2

## Design principle

The baseline is retained unchanged. The final A7 detector is a conservative cascade: a successful baseline contour is returned immediately; recovery methods run only after baseline failure. Confidence values are heuristic candidate scores, not calibrated probabilities. Ground truth is never read during detection.

## Adaptive edges and morphology

Median-intensity and Sobel-gradient percentile Canny thresholds were implemented as configurable modes. Both regressed on development/validation and were not selected. Stronger 7×7 closing for two iterations recovered fragmented outlines and increased development/validation success from 55.5% to 64.5%. This follows Chapter 3 of Szeliski: filtering and morphology alter the evidence supplied to later geometric stages.

## Candidate generation and ranking

The detector retains the top 50 contours, evaluates epsilon ratios `[0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07]`, optionally approximates convex hulls, suppresses near-duplicate quadrilaterals, and validates uniqueness, convexity, bounds, area, and non-degenerate sides. It does not impose a fixed input aspect ratio.

Candidates use the explainable score

```text
0.20 area + 0.45 edge support + 0.20 approximation agreement + 0.15 geometry
```

Edge support samples the distance to the binary edge map along each side. Approximation agreement compares contour and polygon area. Geometry rewards non-degenerate angles and balanced opposite sides without demanding a fronto-parallel rectangle. This is classical model fitting and hypothesis ranking related to Szeliski Chapters 4 and 7.

## Lab chroma fallback

Failure analysis showed that background04 is separable mainly in color, not luminance. The fallback applies Otsu thresholding to the inverse blurred Lab `b` channel, followed by a 9×9 closing and a small opening. It then runs the same quadrilateral validation. On validation, placing this fallback before permissive ranked contours was substantially more reliable. This is an unsupervised, local classical segmentation method; it has no learned parameters and uses no GT during inference.

## Hough fallback

The optional standard-Hough stage keeps at most 35 lines and 40 approximately parallel pairs, tests at most 800 hypotheses, and has a 150 ms budget. Non-parallel pair intersections form quadrilaterals ranked by side edge support, relative area, and centrality. Parallel and invalid line combinations are rejected. This bounded search relates line features (Chapter 7), model fitting (Chapter 4), and the homography-based alignment that follows (Chapter 8).

## Frozen hybrid

```text
Baseline fixed Canny + contour
  ├─ valid → output unchanged
  └─ failure → Lab-b segmentation
                  ├─ valid → output
                  └─ failure → repaired/ranked contours → bounded Hough → failure
```

Parameters live in `configs/default.yaml`. The cascade was selected using development and validation results. The historical test images had already been viewed in iteration 1, so the current test split is disclosed as not fully untouched.

