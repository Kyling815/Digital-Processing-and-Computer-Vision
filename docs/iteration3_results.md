# Iteration 3 measured results

Executed on 16 December 2026 with Python 3.11.9, OpenCV 4.13.0, NumPy 2.4.2,
Windows, Intel Family 6 Model 154, and OpenCV configured for 20 threads. The 150
processed SmartDoc images and annotations were present: 80 development, 30
validation, 40 historical test. All 34 tests passed. The baseline source commit
was `02b03a8c2bc3775651c91782f3ece875226e54bc`.

The original A0/A7 detector paths reproduced the historical IoU and acceptance
figures exactly: over 150 images, A0 had 89 valid predictions and Mean IoU 0.5616;
A7 had 150 valid predictions and Mean IoU 0.8868. Detection times differed from
old reports because of the current environment and single-run timing variability.
The baseline measurements are preserved in `results/iteration3/baseline_freeze.json`;
older files in `results/improvement_v2/` were not overwritten.

## Complete scanner benchmark

All numbers below use the same decoded images and downstream scan pipeline. Rejected
positives count as IoU zero. `Success@.90` also equals verified end-to-end success
here because every accepted detection completed rectification and enhancement.

| Split | Variant | Accepted | Mean IoU, all | Mean IoU, accepted | Success@.90 | End-to-end mean ms |
|---|---|---:|---:|---:|---:|---:|
| Development (80) | A0 | 43 | 0.5267 | 0.9799 | 53.75% | 13.2 |
| Development (80) | A7 | 80 | 0.9124 | 0.9124 | 83.75% | 25.1 |
| Development (80) | A8-Q | 54 | 0.6631 | 0.9824 | 67.50% | 25.4 |
| Development (80) | A8-R | 64 | 0.7376 | 0.9220 | 70.00% | 68.5 |
| Validation (30) | A0 | 19 | 0.5984 | 0.9448 | 60.00% | 15.9 |
| Validation (30) | A7 | 30 | 0.8222 | 0.8222 | 73.33% | 28.7 |
| Validation (30) | A8-Q | 21 | 0.6548 | 0.9354 | 66.67% | 25.0 |
| Validation (30) | A8-R | 26 | 0.8123 | 0.9373 | 80.00% | 58.4 |
| Historical test (40) | A0 | 27 | 0.6037 | 0.8944 | 60.00% | 17.9 |
| Historical test (40) | A7 | 40 | 0.8840 | 0.8840 | 77.50% | 24.4 |
| Historical test (40) | A8-Q | 27 | 0.6635 | 0.9830 | 67.50% | 23.3 |
| Historical test (40) | A8-R | 32 | 0.7227 | 0.9034 | 70.00% | 63.0 |

On validation, A8-R corrected four A7 failures at IoU 0.90 and introduced two
losses. On historical test it corrected one and introduced four. Among the 32
historical-test images accepted by both, A8-R had lower corner error in 25 and
higher error in seven; the median paired difference was -0.31 px. These paired
localization gains do not compensate for the eight positive test images A8-R
rejected. A0 and A7 have identical corners on the 27 test images accepted by both.

The video-cluster bootstrap 95% interval for A8-R minus A7 Success@.90 on the
historical test is approximately [-20.0, +2.5] percentage points. The mean-IoU
difference interval is [-0.287, -0.045]. These intervals describe this observed
sample and do not establish external generalization. The validation success
interval includes zero. A8-R's historical-test mean detection time was 53.7 ms
and end-to-end mean was 63.0 ms; its p95 end-to-end time was 226.0 ms. The
suggested 20 ms detection target was not met.

## False detections and output quality

No independent negative dataset was available. An explicitly synthetic bright
non-document rectangle was accepted by A7, A8-Q, and A8-R, with A8 heuristic score
1.0. Therefore false-positive reduction is **not demonstrated** and the rejection
thresholds remain uncalibrated. A8 does reject some low-score positive candidates,
which improves accepted-only IoU while reducing coverage. The validation risk-
coverage table is descriptive and must not be used as evidence of negative-image
performance.

In three synthetic oracle-corner cases, control-point round-trip error was below
`2e-13` px, interior PSNR was 21.9--24.1 dB, and aligned grayscale SSIM was
0.920--0.950. These figures validate the numerical rectification check under the
constructed transforms. They do not validate document detection or real-world
readability. No human readability study was conducted.

## Release decision and remaining work

A7 remains the recommended default. A8-R is an experimental alternative that
improves validation Success@.90 in this sample but loses historical-test coverage,
overall IoU, and runtime. A8-F was not executed. External evaluation is PENDING DATA.
Before final submission, collect and annotate independent positive and negative
images, calibrate rejection using development/validation negatives, rerun external
evaluation once with a frozen configuration, and review qualitative failed scans.
The project is suitable for demonstrating the current classical-CV pipeline, but
the proposed false-positive claim is not ready for defense as an established result.
