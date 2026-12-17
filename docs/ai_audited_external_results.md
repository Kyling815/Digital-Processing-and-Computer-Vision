# AI-audited public external experiment — 2026-12-17

This result is based on 115 AI-audited public images. It is **not** an
independently human-verified benchmark. The original human validator remains
`PENDING DATA`; the separate AI validator reports `AI_AUDITED_READY`.
The external test contains 50 multilingual physical-paper positives and 15
non-document negatives. Three positives are verified English-only.

## Calibration and freeze

The search used SmartDoc development/validation positives and AI-audited
negative development/validation samples only. A grid raised existing A8
quality and A9 boundary/document cutoffs. The objective retained at least
95% of baseline development Success@IoU 0.90, then minimized development
negative false acceptance. Validation was diagnostic, not used to pick a
threshold. The selected A8-Q minimum quality was 0.70; A8-R was 0.75; A9
minimum boundary quality was 0.75 and minimum document evidence was 0.45.
The score-based development false-acceptance proxies changed from 63.3% to
20% (A8-Q), 90% to 40% (A8-R), and 86.7% to 36.7% (A9 variants). These are
post-inference threshold estimates; `calibrated_validation` contains direct
scanner runs on the 20 negative validation images. Frozen YAML and manifest
SHA-256 values are in `results/iteration4/ai_audited/calibration/config_freeze.json`.
The historical configurations were preserved, and A7 remains the CLI and UI
default.

## External measurements

Mean IoU includes zero for rejected/reviewed positive images. Coverage is the
fraction of positives automatically accepted. `Verified` is the number of
completed automatic scans with IoU ≥ 0.90. False accepts and review counts
use the 15 negatives. Runtime is end to end across all 65 images, in ms.

| Variant | Mean IoU | Success@.90 | Coverage | Verified /50 | False accepts /15 | Negative review /15 | Correct reject /15 | Median ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 0.350 | 18% | 56% | 9 | 10 | 0 | 5 | 19.6 | 168.8 |
| A7 | 0.566 | 26% | 100% | 13 | 15 | 0 | 0 | 120.8 | 186.5 |
| A8-Q | 0.380 | 28% | 48% | 14 | 6 | 0 | 9 | 34.0 | 171.5 |
| A8-R | 0.000 | 0% | 0% | 0 | 0 | 0 | 15 | 15.3 | 18.6 |
| A9-D | 0.451 | 30% | 60% | 15 | 5 | 10 | 0 | 123.6 | 485.7 |
| A9-S | 0.459 | 30% | 62% | 15 | 5 | 10 | 0 | 149.2 | 510.2 |
| A9-E | 0.459 | 30% | 62% | 15 | 5 | 10 | 0 | 151.2 | 512.1 |

Success@.75/.85/.90/.95, mean corner error on accepted positives, and mean
runtime are recorded per variant in `external/external_test_summary.json`.
The A9-S English-only subgroup has mean IoU 0.578 and Success@.90 of 1/3;
its size is too small for a stable English-specific conclusion. The complete
multilingual result is the primary geometry measurement.

The chosen development thresholds did not generalize reliably: A8-R accepted
no external positive, and A9-S still falsely accepted 5/15 negatives. This
is a negative experimental finding, so no external-set retuning was performed.
The metric plot and four success/failure overlays are in
`results/iteration4/ai_audited/external/`. Green denotes publisher ground
truth; red denotes predicted paper boundaries.

## Reproduction

From the project root, using the existing Python virtual environment:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_ai_audited_manifests
.\.venv\Scripts\python.exe scripts/validate_iteration4_data.py --root external
.\.venv\Scripts\python.exe scripts/validate_iteration4_data.py --root external/ai_audited
.\.venv\Scripts\python.exe scripts/run_iteration4_external.py --root external/ai_audited --split negative_validation --config-map results/iteration4/ai_audited/calibration/config_map.json --output results/iteration4/ai_audited/calibrated_validation
.\.venv\Scripts\python.exe scripts/run_iteration4_external.py --root external/ai_audited --split external_test --config-map results/iteration4/ai_audited/calibration/config_map.json --output results/iteration4/ai_audited/external
.\.venv\Scripts\python.exe -m scripts.create_ai_audited_outputs
.\.venv\Scripts\python.exe -m pytest -q
```

The external command checks the frozen manifest and config hashes before
processing. The separately recorded audit method and limitations are in
`docs/ai_audited_public_dataset_protocol.md` and the per-image ledger.
