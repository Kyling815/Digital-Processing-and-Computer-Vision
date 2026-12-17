# Iteration 4 measured results and release decision

Executed 16 December 2026 on the existing 80 development, 30 validation, and 40
historical-test SmartDoc positives. The existing Iteration 3 artifacts were checked
before modification: A0/A7/A8 historical-test results match the prior report,
and the 34 pre-change tests passed. The final suite contains 40 passing tests.
No real negative development, negative validation, or independent external test
images were present. Those evaluations are **BLOCKED / PENDING DATA**.

## Verified root causes

- In A8's selected candidates, `geometry_score` was 1.0 for every accepted and
  rejected development/validation image. Across all ranked candidates it was
  near saturation in 96.4% of development and 100% of validation rows. The score
  adds little discrimination after geometric validation.
- A synthetic bright non-document rectangle saturated Q_b at 1.0 because its
  boundary, contrast, geometry, and area all received high scores. A9 gives it
  Q_d=0.0 and `REVIEW_REQUIRED`; this is controlled synthetic behavior only.
- A8-R rejected 16 development and four validation positives. Seven development
  and two validation rejected images nevertheless contained a generated candidate
  with IoU at least 0.90. Boundary evidence and thresholds therefore caused some
  false rejections; generator failure alone does not explain them.
- On accepted images, selected Q_b versus IoU Pearson correlation was 0.729 on
  development and 0.522 on validation. Candidate-level Q_b versus IoU correlation
  was 0.710 and 0.786, respectively. Correlation does not imply correct ranking
  in every image: 18 development and three validation images had a generated
  candidate whose IoU exceeded the top-ranked candidate by more than 0.05.
- The diagnostic oracle mean IoU was 0.958 development and 0.962 validation,
  versus selected automatic IoU 0.738 and 0.812. Ground truth was used only for
  this retrospective diagnostic, never for inference.

## Positive-image complete-scanner comparison

Review outcomes count as automatic failures and have IoU zero. All automatically
accepted predictions in this run completed rectification and enhancement; verified
automatic scan success at IoU 0.90 therefore equals Success@0.90 below.

| Split | Variant | Auto accept | Review | Mean IoU all | Success@0.90 | Mean end-to-end ms |
|---|---|---:|---:|---:|---:|---:|
| Development (80) | A0 | 43 | 0 | 0.527 | 53.8% | 12.4 |
| Development (80) | A7 | 80 | 0 | 0.912 | 83.8% | 23.8 |
| Development (80) | A8-Q | 54 | 0 | 0.663 | 67.5% | 24.3 |
| Development (80) | A8-R | 64 | 0 | 0.738 | 70.0% | 66.2 |
| Development (80) | A9-D | 64 | 16 | 0.738 | 70.0% | 70.9 |
| Development (80) | A9-S | 64 | 16 | 0.741 | 70.0% | 79.1 |
| Development (80) | A9-E | 64 | 16 | 0.741 | 70.0% | 77.3 |
| Validation (30) | A0 | 19 | 0 | 0.598 | 60.0% | 15.3 |
| Validation (30) | A7 | 30 | 0 | 0.822 | 73.3% | 26.6 |
| Validation (30) | A8-Q | 21 | 0 | 0.655 | 66.7% | 24.2 |
| Validation (30) | A8-R | 26 | 0 | 0.812 | 80.0% | 55.8 |
| Validation (30) | A9-D | 25 | 5 | 0.812 | 80.0% | 61.3 |
| Validation (30) | A9-S | 26 | 4 | 0.812 | 80.0% | 67.4 |
| Validation (30) | A9-E | 26 | 4 | 0.812 | 80.0% | 66.3 |
| Historical test (40) | A0 | 27 | 0 | 0.604 | 60.0% | 18.7 |
| Historical test (40) | A7 | 40 | 0 | 0.884 | 77.5% | 27.3 |
| Historical test (40) | A8-Q | 27 | 0 | 0.663 | 67.5% | 23.7 |
| Historical test (40) | A8-R | 32 | 0 | 0.723 | 70.0% | 62.0 |
| Historical test (40) | A9-D | 32 | 8 | 0.726 | 70.0% | 68.6 |
| Historical test (40) | A9-S | 32 | 8 | 0.723 | 70.0% | 76.4 |
| Historical test (40) | A9-E | 32 | 8 | 0.723 | 70.0% | 76.6 |

A9-S and A9-E made identical decisions and predictions on every evaluated image.
Their small mean runtime differences are not stable evidence of an efficiency win.
Relative to A7, A9-S corrected four validation failures and lost two successes;
on historical test it corrected one and lost four. The historical-test video-level
bootstrap 95% interval for A9-D minus A7 Success@0.90 was approximately
[-20.0, +2.5] percentage points. The historical split is not independent.

Among A9-D's review outcomes, the *selected review candidate* had IoU at least
0.90 for one development, one validation, and one historical-test image. The
all-candidate A8 diagnostic oracle found more good candidates in rejected images;
top-K and selection can therefore still miss them. Blank or sparse genuine pages
may also be routed to review. No real-negative false-positive rate, correct
rejection rate, or false-review rate can be reported.

## Runtime profile and synthetic checks

A representative difficult development image spent about 129/203 ms under cProfile
in two Lab-b computations, including repeated color conversion; Hough candidate
generation took about 22 ms. Profiling overhead means these figures are not
comparable with ordinary latency. On the 80-image development set, A8-R's mean
end-to-end time was 66.2 ms; A9-E was 77.3 ms because document evidence and extra
review logic outweighed the cached Lab saving. A9-E is retained as an ablation,
not a recommended speed optimization.

In controlled synthetic tests, A7/A8-R automatically accepted a blank bright
rectangle while A9-D/S/E required review. All variants accepted a printed page.
No synthetic result is presented as independent real-world evidence. The earlier
oracle-corner synthetic rectification experiment remains in Iteration 3 artifacts.

## Release gate

**Default: A7.** It has the strongest overall positive coverage and historical
mean IoU, with substantially lower latency than A8-R/A9. A9 is an experimental
demonstration of explicit document evidence and review states, not a validated
false-positive solution. Before final submission, obtain and annotate the planned
real negative and external sets, validate split disjointness, calibrate on negative
development/validation only, then run the frozen external test once. A negative
result is preferable to claiming an unsupported improvement.
