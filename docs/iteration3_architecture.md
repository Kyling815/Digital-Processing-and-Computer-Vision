# Iteration 3 architecture

The historical A0--A7 detector paths remain in `src/processing/detector.py`.
The A8-Q and A8-R paths enter `src/processing/quality_aware.py`. Their common
`ImageContext` stores the resized image, preprocessing grayscale image, raw grayscale
image, a common Canny edge map, its distance transform, and independent x/y scale
factors. Candidate generation masks do not contribute directly to the quality score.

Each A8 candidate has a generator method, stage, working-image corners, geometry
validity, component scores, and a rejection reason. Baseline contours, both Lab-b
Otsu polarities, ranked repaired contours (including hull and min-area rectangle),
and Hough hypotheses enter the same scoring function. Lab, ranked, and Hough stages
run lazily. A8-Q preserves the A7 stage stopping point and then applies A8 scoring
and rejection. A8-R runs recovery when the current best quality is below the early
acceptance threshold. It keeps the incumbent unless a challenger exceeds its score
by the configured replacement margin. Near duplicates are collapsed by polygon IoU;
the highest-score duplicate wins, with candidate identifier breaking exact ties.

`DocumentScanner` supplies a common rectification and enhancement path for the
improved detector variants. A8 alone uses the stricter normalized DLT checks. A0/A7
retain the historical homography behavior. The scanner records detection,
rectification, enhancement, and overall times; overall timing begins with an already
decoded image and ends when `ScanResult` is returned.

## Quality score

The fixed, uncalibrated score is

`clip(0.40 E + 0.25 C + 0.20 G + 0.15 A - B, 0, 1)`.

- `E`: 60% mean and 40% weakest-side share of perimeter samples within a
  scale-aware distance of common Canny edges.
- `C`: 60% mean and 40% weakest-side absolute inside/outside grayscale contrast,
  normalized by 50 intensity levels. Brightness polarity is irrelevant.
- `G`: shortest edge length relative to 8% of the shorter image dimension.
- `A`: polygon area relative to 15% of image area, capped at one. Large documents
  receive no additional area bonus.
- `B`: small penalty for corners within two pixels of the image border.

These are heuristic scores in `[0,1]`, not probabilities. The acceptance thresholds
are initial engineering choices, not calibrated false-positive guarantees. Classical
boundary evidence cannot distinguish every sheet of paper from a similarly shaped
non-document object. In a controlled synthetic example, a bright blank rectangle
was accepted with score 1.0 by A7 and both A8 variants. A real negative set is
required before making claims about false-positive reduction.

## Statuses and scope

A8 returns `INVALID_INPUT`, `NO_CANDIDATE`, `LOW_QUALITY_CANDIDATE`, or
`AMBIGUOUS_CANDIDATES` when detection fails. Scanner failure can additionally be
`DEGENERATE_HOMOGRAPHY`, `RECTIFICATION_FAILED`, or `ENHANCEMENT_FAILED`.
`SUCCESS` is represented by `success=True` and no reason code. A8-F corner
refinement was not implemented because the core A8 variants did not establish a
clear enough validation benefit to justify adding another variant.

Hough's `time_budget_ms` limits the hypothesis loop after line extraction. It is
not an end-to-end timeout. A8-R disables this clock limit and relies on the fixed
`max_hypotheses` cap so candidate sets do not depend on machine load. A8-R uses
axial angle averaging and aligned rho separation; A7 keeps the historical Hough
settings.
