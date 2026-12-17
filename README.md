# Automatic English Document Scanner Using Classical Computer Vision

The program detects a planar document with classical image processing, orders its four corners, estimates a homography, rectifies the page, and produces color, grayscale, and black-and-white scans. It uses no deep learning, OCR, cloud service, or ground truth during inference.

## Course submission quick start

This CO3057 course project scans approximately planar paper documents using
classical computer vision. The default **A7** workflow preprocesses the image,
tests Canny/contour candidates, uses Lab and line-based recovery when needed,
orders four corners, estimates a homography with normalized DLT, warps the
document, and produces color, grayscale, and binary scans. A0 is the baseline;
A8/A9 are experimental. OCR and curved-page rectification are outside scope.

On Windows with Python 3.11, from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-release.txt
.\.venv\Scripts\python.exe scripts/run_scanner.py --input data/processed/development/images/background01_datasheet001_f0082.jpg --output demo_output
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m pytest -q
```

The CLI's default detector and variant are A7. Successful output contains
`result.json`, `scan_color.png`, `scan_grayscale.png`, and `scan_bw.png`; failure
states are recorded in `result.json`. See [DEMO_GUIDE.md](DEMO_GUIDE.md) for a
five-minute demonstration. Main directories: `src/processing/` (pipeline),
`src/dataset/` (SmartDoc import), `src/evaluation/` (metrics), `scripts/` (CLI
and experiments), `configs/` (frozen settings), `data/processed/` (internal
samples), `external/` (public acquisition and manifests), `results/`
(experimental evidence), and `docs/` (protocol and analysis).

The internal SmartDoc test has 40 images. To reproduce the existing internal
evaluation in a **separate copy** of the project, consult the historical
commands below; dataset preparation and experiment scripts write output files.
The AI-audited public dataset has 115 images and 0 independent human
confirmations. Its frozen results can be inspected in
`docs/ai_audited_external_results.md`; the human-verification validator still
returns `PENDING DATA`. To check that gate without running a benchmark:

```powershell
.\.venv\Scripts\python.exe scripts/validate_iteration4_data.py
```

The final course report is `Report.pdf` with editable source `Report.md`.
`FINAL_SUBMISSION_CHECKLIST.md` records the current submission status and
limitations.

## AI-audited public external benchmark (2026-12-17)

The separate [AI audit protocol](docs/ai_audited_public_dataset_protocol.md)
and [measured results](docs/ai_audited_external_results.md) cover 50 public
paper positives and 65 public negatives. The AI validator reports
`AI_AUDITED_READY`; the original human-confirmation validator still reports
`PENDING DATA` (0 human confirmations). A7 remains the default. The external
experiment found limited generalization and must be described as AI-audited,
not independently human-verified.

## Final release validation

**A7 is the frozen default.** The final audit, candidate failure decomposition,
repeated runtime measurements, UI/CLI checks, dataset status, and release decision
are in [docs/final_release.md](docs/final_release.md). Use
`requirements-release.txt` for the tested Python 3.11 release stack; the original
`requirements.txt` remains the broad development dependency list. A8/A9 are
experimental. The independently human-verified external result remains pending data.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-release.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/final_candidate_decomposition.py
.venv\Scripts\python.exe scripts/final_runtime_benchmark.py
.venv\Scripts\python.exe scripts/final_visual_examples.py
.venv\Scripts\python.exe scripts/final_streamlit_smoke.py
.venv\Scripts\python.exe scripts/validate_iteration4_data.py
.venv\Scripts\python.exe scripts/create_release_manifest.py
```

## Iteration 4: document-aware experimental selection

A9-D separates boundary quality (`Q_b`, the frozen A8 score) from classical
interior document evidence (`Q_d`). A9-S adds a conservative replacement decision
and bounded extra recovery. A9-E caches the two Lab polarity masks as a separate
efficiency ablation. `REVIEW_REQUIRED` does not produce a successful automatic scan.

**A7 remains the recommended default.** A9 did not improve verified automatic
scanning on the historical test and no real negative calibration set was supplied.
The synthetic blank rectangle test demonstrates review behavior only; it is not a
real-world false-positive estimate. See [Iteration 4 results](docs/iteration4_results.md),
[algorithm](docs/iteration4_algorithm.md), and [data protocol](external/iteration4_protocol.md).

```powershell
py -3.11 scripts/iteration4_diagnose.py
py -3.11 scripts/run_iteration4.py --phase development --config configs/final_a9.yaml
py -3.11 scripts/run_iteration4.py --phase historical --config configs/final_a9.yaml
py -3.11 scripts/iteration4_analysis.py
py -3.11 scripts/profile_iteration4.py
py -3.11 scripts/iteration4_synthetic_controls.py
py -3.11 scripts/validate_iteration4_data.py
py -3.11 scripts/run_iteration4_external.py --split external_test --config configs/final_a9.yaml
py -3.11 -m pytest -q
```

## Iteration 3: quality-aware experimental detector

The frozen A0 and A7 variants remain available. A8-Q adds common image-evidence
scoring and quality rejection at the historical cascade stopping point. A8-R also
recovers from low-quality candidates and compares candidates across methods.
Validation results did not establish a consistent overall benefit, so **A7 remains
the recommended default**. A8 scores are heuristics, not calibrated probabilities.
Real external negative images are still needed to evaluate false-positive rejection.

The local SmartDoc data is ignored by Git. With `data/processed` prepared, reproduce
the iteration 3 checks using:

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 -m pytest -q
py -3.11 scripts/run_improvement_v2.py --dataset data/processed --output results/improvement_v2_recheck --config configs/frozen_a7.yaml
py -3.11 scripts/run_iteration3.py --phase calibration --config configs/final_a8.yaml
py -3.11 scripts/run_iteration3.py --phase benchmark --config configs/final_a8.yaml
py -3.11 scripts/run_iteration3.py --phase external --external-manifest external/manifest.csv
py -3.11 scripts/synthetic_rectification.py
py -3.11 scripts/run_scanner.py --input data/processed/test/images/IMAGE.jpg --detector improved --variant A8-R --output results/a8_example
py -3.11 -m streamlit run app.py
```

The external command reports `PENDING DATA` until independently acquired images
and a verified manifest are supplied; see [external/README.md](external/README.md).
The benchmark records detection acceptance, IoU, paired corner error, full scanner
completion, and measured runtime. A rejected positive image has IoU zero. Verified
end-to-end success requires IoU at least 0.90 and completed scan output. The
historical SmartDoc test split was observed in earlier iterations and is not an
independent external test. See [protocol](docs/iteration3_experimental_protocol.md),
[architecture](docs/iteration3_architecture.md), and
[results](docs/iteration3_results.md).

Course project for CO3057 — Digital Image Processing and Computer Vision, HCMUT. The program detects a planar document with classical image processing, orders its four corners, estimates a homography, rectifies the page, and produces color, grayscale, and black-and-white scans. It uses no deep learning, OCR, cloud service, or ground truth during inference.

## Scope and limitations

The implementation covers SmartDoc AVI/XML inspection, leakage-free frame extraction, Canny and threshold boundary detectors, contour filtering, corner localization, custom normalized DLT, OpenCV homography comparison, enhancement, evaluation, plots, and an offline Streamlit demo. It targets flat documents. Curved-page dewarping, OCR, content classification, and real-time video inference are outside scope. Strong shadows, boundary occlusion, low contrast, and contours touching the image border remain difficult.

## Verified dataset conventions

The local `testDataset` directory contains the SmartDoc 2015 Challenge 1 test set: 150 XVID AVI videos under five backgrounds and matching `.gt.xml` files. The dataset is excluded from Git; place it at `testDataset/` before running dataset commands. Inspection of all pairs found 1920×1080 frames, clip-dependent FPS, and equal XML/video frame counts. SmartDoc indices start at 1; OpenCV indices start at 0, so the reader subtracts one. Coordinates are pixel values in an upper-left-origin image coordinate system. XML points occur as BL, TL, TR, BR and are mapped by their names to the canonical TL, TR, BR, BL representation. XML `source_sample_file` values retain historical `.mp4` names although the distributed files are `.avi`.

Original files are read only. `output_examples` documents the competition result format and is not treated as ground truth.

## Architecture

```text
src/dataset/       XML parsing, video reading, validation, frame extraction, split builder
src/processing/    preprocessing, edges, contours, corners, DLT/warp, enhancement, scanner
src/evaluation/    metrics, benchmark, result visualization
scripts/           dataset, scanner, experiment, and visualization CLIs
tests/             unit and optional dataset integration tests
configs/           reproducible YAML parameters
docs/              academic algorithm explanation
data/processed/    generated images and JSON annotations (ignored by Git)
results/           generated scans, CSV, summaries, plots, and failure cases
app.py             local Streamlit demo
```

## Installation

Python 3.10+ is recommended. On Windows, use `py` if `python` is not registered on PATH.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The current machine already has Python 3.11 as `py -3.11`.

## Dataset inspection and preparation

Inspect metadata and validate frame alignment:

```powershell
py -3.11 scripts/inspect_dataset.py --dataset testDataset
```

Add `--deep` to decode and count every frame. Create approximately 80/30/40 development/validation/test images:

```powershell
py -3.11 scripts/prepare_dataset.py --dataset testDataset --output data/processed --max-images 150 --seed 42
```

Splits are assigned by source video before frames are sampled, preventing frames from one clip entering multiple splits. The default allowlist includes `datasheet`, `letter`, `paper`, and `patent`. Language is recorded as `unverified` because automatic language recognition would require forbidden OCR; manually verified document IDs can be passed through `--document-types` and the manifest edited only with documented human verification.

Generated files include `data/manifest.csv`, `data/dataset_report.json`, per-split `annotations.json`, and extracted JPEGs. Paths in the manifest are repository-relative.

## Run the scanner

```powershell
py -3.11 scripts/run_scanner.py --input data/processed/test/images/IMAGE.jpg --output results/example
```

The output directory receives JSON metadata, intermediate images, and color/grayscale/BW scans. Detection failure is an expected structured result such as `NO_DOCUMENT_FOUND`, `INVALID_QUADRILATERAL`, or `HOMOGRAPHY_FAILED`; the code does not silently use the full image boundary.

Python API:

```python
from src.processing.scanner import DocumentScanner

scanner = DocumentScanner("configs/default.yaml")
result = scanner.scan(image)
if result.success:
    cv2.imwrite("scan.png", result.binary_image)
```

## Algorithms

The default path applies grayscale conversion, aspect-preserving resize, CLAHE, Gaussian blur, Canny, morphological closing, contour ranking, Douglas–Peucker approximation, geometric validation, centroid-angle corner ordering, normalized DLT, perspective warping, and adaptive thresholding. A foreground-threshold baseline uses the same contour detector. Details and connections to Richard Szeliski's *Computer Vision: Algorithms and Applications*, 2nd edition, are in [docs/algorithm_explanation.md](docs/algorithm_explanation.md).

## Evaluation and experiments

Prepare the dataset first, then run:

```powershell
py -3.11 scripts/run_experiments.py --dataset data/processed --output results/experiments
```

Evaluation reports polygon IoU, detection success at configurable IoU 0.90, mean/median pixel corner error for valid predictions only, normalized error by image diagonal, average/median/P95 runtime, and effective FPS. Failed detections receive IoU 0 and undefined corner error.

- EXP-01 compares Canny+contours with threshold+contours and writes CSV, JSON, a plot, and representative cases.
- EXP-02 is represented by per-image corner errors with background/document metadata available through the manifest for grouped analysis.
- EXP-03 is covered by custom DLT vs OpenCV synthetic reprojection tests; both use identical correspondences.
- EXP-04 outputs grayscale, CLAHE, Otsu, and adaptive-threshold images for side-by-side visual analysis. PSNR/SSIM are deliberately omitted because there is no suitable clean reference scan.

Metrics are never fabricated: generated summary files contain results from the actual run.

The measured results from the reproducible run on this workspace, including an honest discussion of missed performance targets, are documented in [docs/experimental_results.md](docs/experimental_results.md).

Iteration 2 adds a preserved-baseline/improved detector comparison, adaptive-edge ablations, morphology, explainable candidate ranking, Lab chroma recovery, and bounded Hough fallback. The frozen hybrid reaches mean IoU 0.887 and 80.0% success on all observed frames. See [failure analysis v2](docs/failure_analysis_v2.md), [algorithm improvements v2](docs/algorithm_improvements_v2.md), and [experimental results v2](docs/experimental_results_v2.md).

```powershell
py -3.11 scripts/run_scanner.py --input sample.jpg --detector baseline --output results/baseline_sample
py -3.11 scripts/run_scanner.py --input sample.jpg --detector improved --output results/improved_sample
py -3.11 scripts/run_experiments.py --dataset data/processed --experiment improvement_v2
```

## Local demo

```powershell
py -3.11 -m streamlit run app.py
```

Upload JPEG/PNG or choose an extracted frame, select a detector, inspect intermediate stages, and download the final scan. No internet connection is required.

The final release validation includes Streamlit AppTest smoke checks for automatic success, review, and rejection. See `results/final_validation/streamlit_smoke.json` and `docs/final_release.md`.

## Tests

```powershell
py -3.11 -m pytest -q
```

Geometry and metric tests use synthetic data and do not need SmartDoc. Dataset integration tests skip cleanly if raw files are unavailable.

## Reproducibility

The data seed, preprocessing parameters, thresholds, geometric limits, and output-size cap are explicit in `configs/default.yaml` or CLI arguments. Dataset reports preserve actual split counts and verify video-level isolation. Runtime depends on CPU, OpenCV build, and input resolution, so system information is saved with experiment summaries.

