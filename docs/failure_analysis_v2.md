# Failure analysis — improvement iteration 2

## Baseline consistency audit

The historical baseline was reproduced exactly on all 150 extracted frames: 89 valid quadrilaterals, 85 with IoU at least 0.90, four valid but inaccurate polygons, and 61 detection failures. Mean IoU including failures is 0.562; conditional mean IoU for valid predictions is 0.946. Thus the dominant issue was candidate recall, not corner precision after a correct candidate had been found.

The audit is saved in `results/improvement_v2/baseline_audit.json`. A valid prediction means a geometrically valid four-corner output. A successful prediction additionally requires IoU ≥ 0.90. Failure IoU is zero; corner error is undefined for failures.

## Evidence-based categories

The 65 unsuccessful baseline cases comprise 61 invalid predictions and four inaccurate valid predictions. Diagnostic counterfactuals assign the following primary categories:

| Category | Count | Evidence |
|---|---:|---|
| F1 edge/line evidence failure | 27 | Recovered by Lab chroma or Hough evidence unavailable to grayscale Canny. |
| F2 contour fragmentation | 10 | Recovered by stronger morphological closing. |
| F4 polygon approximation failure | 6 | Recovered by multi-epsilon or convex-hull candidate generation. |
| F6 corner localization failure | 4 | Baseline returned a polygon, but IoU was below 0.90. |
| F8 uncertain | 18 | Available automated diagnostics did not isolate one reliable cause. |

These are diagnostic flags, not manually curated ground-truth cause labels. Ambiguous cases retain multiple flags in `failure_analysis.csv` rather than receiving an invented cause.

## Observed image conditions

Background04 places a slightly blue-white page on a bright warm/pink surface. Luminance contrast is weak, so grayscale Canny frequently loses the outline even though the Lab `b` chroma difference is consistent. Background05 contains motion blur, cables, markers, a mouse, mugs, and other objects crossing the paper boundary. Its visible paper-color region is often recoverable, but the true hidden border cannot be localized accurately from a single image.

The baseline had no valid prediction on any of the 20 background04 images. The frozen hybrid recovers all 20 with IoU ≥ 0.90. On background05, mean IoU improves from 0.046 to 0.707, but none of the 20 images reaches 0.90. This is the remaining dominant weakness.

## Artifacts

- `results/improvement_v2/failure_analysis/failure_analysis.csv`: per-image status, polygons, metrics, flags, and evidence.
- `failure_by_background.csv` and `failure_by_document_type.csv`: grouped counts.
- `failure_summary.json`: category totals.
- `failure_analysis/visualizations/`: original, grayscale, baseline edges, top contours, GT, baseline and improved polygons for every unsuccessful baseline case.

