# CO3057 final validation and release decision

This document consolidates the measured work from Iterations 1--4. The code is a
local, uncommitted release candidate. Public external candidates have been
acquired, but none have human-confirmed labels. A real-world false-positive
claim remains blocked.
The release stack is pinned in `requirements-release.txt`; the broader
`requirements.txt` remains available for development. The generated release
manifest records the exact working-tree hashes because these changes have not
been committed or pushed.

## Source audit and confirmed engineering fixes

The detector and scanner interfaces were checked for original-image versus
working-image coordinates, `Q_b` boundary score versus `Q_d` interior evidence,
decision propagation, corner validation, homography failure, and scan output
creation. No algorithm decision rule was changed in this final pass.

| Confirmed defect | Correction | Affected variants and regression check |
|---|---|---|
| CLI and Streamlit loaded the broad default configuration even for A8/A9 | Resolve the frozen configuration from the selected variant unless an explicit configuration is supplied | A8/A9 thresholds and A7 default; CLI and AppTest smoke checks passed |
| Streamlit reused a stale result when a different image had the same filename, and displayed review as a generic failure | Key upload by content hash and dataset image by modification time; display `REVIEW_REQUIRED` separately and show Qb/Qd separately | All variants; success, review, rejection AppTest cases passed |
| A9 labeled the entire A8 detector cost as candidate generation | Report boundary preprocessing, scoring, selection, generation, and document evidence separately | A9 diagnostics only; A0/A7 all-150-image regression remained exact |
| External validator did not check scene/object split identity, exact processed-image copies, or near duplicates | Add required IDs, exact hash rejection, and perceptual-hash warnings | External data intake only; validator tests passed |

The pinned Python 3.11 environment completed 41 unit/integration tests. A0/A7
matched all frozen acceptance, mean-IoU, and Success@0.90 benchmarks on all 150
images. CLI and Streamlit state checks passed. See `historical_regression.json`,
`cli_smoke.json`, and `streamlit_smoke.json` in `results/final_validation`.

## Experimental history

| Stage | Contribution | Evidence and release interpretation |
|---|---|---|
| A0 / early project | Classical contour baseline and scanner | 89/150 valid detections; mean IoU 0.5616 on the observed SmartDoc set. |
| Iteration 2, A1--A7 | Conservative contour, chroma, ranked contour, and Hough recovery | A7 reached 150/150 accepted and mean IoU 0.8868. It remains the default. |
| Iteration 3, A8-Q/A8-R | Common boundary score and explicit low-quality rejection | Historical-test A8-R mean IoU 0.7227 and Success@0.90 70%; lower coverage than A7. The synthetic blank rectangle still scored 1.0. |
| Iteration 4, A9-D/A9-S/A9-E | Separate classical interior document evidence and review state | Synthetic blank rectangle routed to review, but no real negative validation. Historical-test A9-S Success@0.90 remained 70%. |

The 40-image historical test split was observed in previous iterations and is
descriptive, not an independent external test. The Iteration 1--4 reports and
measured artifacts remain separate; no historical result files were overwritten.

## Final architecture

```mermaid
flowchart LR
    I[Decoded BGR image] --> P[Preprocess and shared evidence]
    P --> V{Frozen detector variant}
    V --> A7[A0 or A7 legacy cascade]
    V --> A8[A8 boundary candidates and Qb]
    V --> A9[A9: Qb plus interior Qd]
    A7 --> D{Detection decision}
    A8 --> D
    A9 --> D
    D -->|ACCEPT| H[Corner validation and homography]
    D -->|REVIEW_REQUIRED or REJECT| N[No automatic scan]
    H --> W[Perspective warp]
    W --> E[Color, grayscale and binary outputs]
    E --> R[ScanResult and diagnostics]
```

The score `Q_b` is boundary support, not a probability of document presence.
The A9 `Q_d` score uses connected components, horizontal grouping, and occupancy
inside a small preliminary warp. A blank or sparse valid document can be sent to
review; a printed screen or package can still look document-like. `REVIEW_REQUIRED`
is neither automatic success nor correct automatic rejection.

## Candidate generation--selection failure decomposition

The diagnostic oracle uses only the *retained, deduplicated* candidate set, so
its maximum IoU is a lower bound on the maximum over all raw hypotheses. It is
computed after inference and never participates in runtime selection.

| Development / validation category | Development, n=80 | Validation, n=30 |
|---|---:|---:|
| Correct automatic A8-R detection at IoU 0.90 | 56 | 24 |
| Incorrect automatic A8-R detection | 8 | 2 |
| Rejected, accurate lower-ranked candidate present | 6 | 1 |
| Rejected, accurate top candidate present | 1 | 1 |
| Rejected, no accurate retained candidate | 9 | 2 |

For all nine rejected images with an accurate retained candidate, every accurate
candidate's Q_b was below the frozen 0.50 minimum. Thus threshold failure is
verified for all nine; seven also show incorrect ranking of the accurate candidate.
The two images with accurate top candidates isolate the threshold problem more
directly. A lower threshold would also affect false-positive risk and therefore
must not be chosen without real negative validation data.

On accepted positive images, Q_b versus IoU correlation was 0.729 development and
0.522 validation. Q_d versus the candidate IoU was approximately -0.018 on
development and 0.291 on validation. These descriptive correlations do not show
that document evidence reliably finds the correct boundary. See the per-image
decomposition CSV and the Iteration 4 candidate diagnostics for exact cases.

## Positive-image and end-to-end results

| Historical test, 40 positives | A0 | A7 | A8-Q | A8-R | A9-D | A9-S | A9-E |
|---|---:|---:|---:|---:|---:|---:|---:|
| Automatic accept | 27 | 40 | 27 | 32 | 32 | 32 | 32 |
| Review required | 0 | 0 | 0 | 0 | 8 | 8 | 8 |
| Mean IoU over all positives | 0.604 | **0.884** | 0.663 | 0.723 | 0.726 | 0.723 | 0.723 |
| Success@IoU 0.90 | 60.0% | **77.5%** | 67.5% | 70.0% | 70.0% | 70.0% | 70.0% |

| Historical test, 40 positives | A0 | A7 | A8-Q | A8-R | A9-D | A9-S | A9-E |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conditional mean IoU, accepted | .894 | .884 | .983 | .903 | .907 | .903 | .903 |
| Success@0.75 / 0.85 / 0.95 | 60/60/60% | 90/82.5/77.5% | 67.5/67.5/67.5% | 70/70/70% | 70/70/70% | 70/70/70% | 70/70/70% |
| Correct / incorrect automatic accept at IoU .90 | 24 / 3 | 31 / 9 | 27 / 0 | 28 / 4 | 28 / 4 | 28 / 4 | 28 / 4 |
| Selective risk among automatic accepts | 11.1% | 22.5% | 0% | 12.5% | 12.5% | 12.5% | 12.5% |
| Median corner error among accepted, original pixels | 4.02 | 4.35 | 3.55 | 3.78 | 3.78 | 3.78 | 3.78 |

The corner error metric is undefined for rejected or review images. On common
accepted historical images, the paired mean A8-R minus A7 corner error was
-12.40 pixels, but A8-R accepted eight fewer images. Development A8-R versus A7
corrected four IoU failures and lost 15 IoU successes; validation corrected four
and lost two. These are paired positive-image counts, not a negative-image
false-acceptance estimate.

All accepted detections in the measured batch completed rectification and
enhancement. This makes verified automatic end-to-end success numerically equal
to Success@IoU 0.90 for this batch. It does not prove readability or semantic
upright orientation. The success@0.75/0.85/0.95, conditional mean IoU, per-image
status, stage times, and video-cluster bootstrap intervals are in the Iteration 4
CSV and JSON artifacts.

The qualitative development examples include a successful document where all
variants produce a similar color scan, and an A7-correct image that A8-R rejects
and A9-S sends to review. One A7 output is geometrically rectified but rotated
sideways for reading, illustrating the limit of geometric corner ordering. The
panels are visual evidence; no human readability rating was performed. The
Iteration 3 synthetic oracle-corner experiment has aligned reference images and
reported PSNR/SSIM separately from real-image qualitative assessment.

## Runtime and efficiency

A controlled repeated benchmark used 20 fixed development/validation images,
three repeats, two warm-ups per variant, predecoded inputs, and one OpenCV thread.

| Variant | Mean / median / P95 end-to-end ms | Mean detection ms | Mean document evidence ms |
|---|---:|---:|---:|
| A7 | 30.2 / 27.4 / 41.0 | 14.0 | 0 |
| A8-R | 51.2 / 38.7 / 149.7 | 42.8 | 0 |
| A9-D | 54.8 / 41.6 / 157.6 | 47.0 | 3.3 |
| A9-S | 64.5 / 41.4 / 159.1 | 56.5 | 3.3 |
| A9-E | 61.8 / 38.9 / 162.1 | 53.7 | 3.2 |

A9-E minus A9-S had a paired mean of -2.7 ms, but individual paired differences
spanned both directions (observed 2.5th--97.5th percentiles -13.4 to +5.1 ms).
The speed benefit is inconclusive. The earlier 20-thread benchmarks used a
different timing environment and should not be numerically merged with this table.
Profiler-instrumented time is kept only for identifying function costs. The
repeated summary also records mean rectification, enhancement, output assessment,
boundary stages, recovery frequency, candidate counts, and preliminary warps.
For example, A7 averaged 1.4 candidates and invoked recovery in 55% of scans;
A9-S averaged 4.9 candidates, invoked recovery in 60%, and spent 3.3 ms on
document evidence. Means include review/rejected cases where rectification and
enhancement are correctly skipped.

## Dataset and release gate

The following paragraph records the original English-only sourcing gate; the
authorized public-only multilingual gate is specified below.

The processed SmartDoc data contains 80 development, 30 validation and 40
historical-test images; no image or annotation is missing. Source-video sets are
disjoint across splits. The external protocol requires 30 real negative
development, 20 real negative validation, and an independent test with 50 real
English paper-document positives plus 15 real negatives. All three manifests
and their verified images are currently missing. The validator checks labels,
corners, provenance, exact duplicates, scene/object IDs across splits, and warns
about visually near duplicate images. Human review is still needed to verify
physical independence and ambiguous labels.
The historical manifest marks language status as unverified; English-language
scope therefore requires separate human verification for external positives.

The release criterion was fixed before any external test result: promote a
variant only if development/validation evidence shows at least A7's verified
automatic Success@0.90, positive automatic coverage within five percentage points
of A7, no higher real-negative automatic false-acceptance rate, no material
increase in harmful replacements, and mean end-to-end latency at most twice A7
under the same runtime protocol. A9 fails the positive coverage and latency
conditions. With no negative validation data, the false-acceptance condition is
also unverified. **A7 is the frozen default; A8 and A9 remain experimental.**

The release candidate is suitable for a classical-CV project demonstration and
for reporting negative experimental findings. A claim of calibrated false-
positive rejection or independent generalization is **BLOCKED** until real data
are collected, validated, and evaluated once with a frozen configuration.

## Reproduction

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-release.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/final_historical_regression.py
.venv\Scripts\python.exe scripts/final_corner_localization.py
.venv\Scripts\python.exe scripts/final_cli_smoke.py
.venv\Scripts\python.exe scripts/iteration4_diagnose.py
.venv\Scripts\python.exe scripts/run_iteration4.py --phase development --config configs/final_a9.yaml
.venv\Scripts\python.exe scripts/run_iteration4.py --phase historical --config configs/final_a9.yaml
.venv\Scripts\python.exe scripts/final_candidate_decomposition.py
.venv\Scripts\python.exe scripts/final_runtime_benchmark.py
.venv\Scripts\python.exe scripts/final_visual_examples.py
.venv\Scripts\python.exe scripts/final_streamlit_smoke.py
.venv\Scripts\python.exe scripts/validate_iteration4_data.py
.venv\Scripts\python.exe scripts/run_iteration4_external.py --split external_test --config configs/final_a9.yaml
.venv\Scripts\python.exe scripts/create_release_manifest.py
.venv\Scripts\python.exe -m streamlit run app.py
```

The external evaluator deliberately exits with `PENDING DATA` until all verified
manifests and target image counts are present. File I/O is excluded from scanner
runtime measurements, and review outcomes count as automatic failures.

## Public-only external dataset update (2026-12-16)

The student authorized a public-dataset-only protocol: 50 real planar positive
external-test photos, 30/20 public negative development/validation photos,
and 15 public negative external-test photos. No self-collected quota remains.
The active protocol is in `docs/external_public_only_protocol.md`; earlier
sourcing tables are retained as historical records. Multilingual geometric
results must identify the confirmed English subgroup separately and cannot
be presented as English-only evaluation.

Current acquisition contains 77 machine-valid Mendeley positive pairs and
126 Open Images negative candidates. AI visual triage recommends 73 negatives
across the needed split-condition cells, with 43 exclusions and 10 uncertain
cases. All figures are candidate counts, not human-verified results.
The review ledger contains zero human decisions; all three verified manifests
contain zero rows. The validator reports `PENDING DATA` with no integrity
errors. Calibration, external evaluation, end-to-end external results, and
final release artifacts are therefore pending. A7 remains the default.
