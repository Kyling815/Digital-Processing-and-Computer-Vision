# Iteration 3 experimental protocol

The existing `data/processed` split and annotations are reused unchanged. Source
videos are the independent clusters for bootstrap uncertainty. The 40-image
historical test split has been observed previously and is not an independent
external test. The 80-image development and 30-image validation splits are used
for implementation review and variant selection. The final A8 weights and thresholds
in `configs/final_a8.yaml` were frozen before the 40-image benchmark evaluation.
No negative development or validation set was available; rejection thresholds have
not been calibrated against real non-document images.

Each variant receives the same decoded source image. `accepted` means the detector
returned corners. Rejected positives receive IoU zero. `scan_success` means the
pipeline produced color, grayscale, and binary outputs; it does not prove that the
correct document was found. `verified_end_to_end_success_rate` requires both scan
completion and polygon IoU at least 0.90. Mean IoU over all images includes rejected
positives as zero. Mean IoU over accepted images is reported separately. Paired
corner comparisons include only images accepted by both variants. Corner error is
the historical mean Euclidean error across ordered corresponding corners.

Timing begins after image decoding and excludes disk I/O, artifact saving, and UI
rendering. Failed scans retain their measured runtime. All variants are run in the
same experiment process. Single-run times are descriptive and should not be treated
as stable hardware benchmarks. The number of OpenCV threads is recorded in the
summary. The positive-image risk-coverage CSV applies post hoc quality filters to
the frozen A8 predictions; it is descriptive, not a complete rerun of the cascade
at each threshold.

The `external/` folder contains an annotation template and evaluator. No real
external images were supplied, so this experiment remains PENDING DATA. The
synthetic oracle-corner experiment tests numerical rectification with known
geometry and aligned references; it makes no real-world detector claim.
