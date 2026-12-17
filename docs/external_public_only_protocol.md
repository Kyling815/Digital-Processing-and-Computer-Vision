# CO3057 external validation: public dataset only (authorized 2026-12-16)

This supersedes the self-collected quota in the historical
`external/acquisition/README.md`. The original sourcing record and all earlier
candidate/review artifacts remain intact. The project title remains
**Automatic English Document Scanner Using Classical Computer Vision**.

## Frozen sample targets

| Split | Public planar document | Public non-document | Total |
|---|---:|---:|---:|
| Negative development | 0 | 30 | 30 |
| Negative validation | 0 | 20 | 20 |
| Independent external test | 50 | 15 | 65 |
| **Total** | **50** | **65** | **115** |

No self-collected images are required. The five negative condition categories
are screen, packaging box, framed rectangle, wall sign, and table surface,
with 6/4/3 images of each in development/validation/external test. Positive
external-test categories are normal document (15), complex background (10),
perspective distortion (10), uneven illumination or shadow (10), and partial
occlusion (5). A positive category is assigned by visual review of the actual
photograph, not inferred from Mendeley's historical size category.

The primary benchmark measures planar document geometry across the languages
actually present. Record language/script for each positive and report the
confirmed English subgroup separately, alongside the non-English subgroup.
No unverified language is counted as English. If official course instructions
require English-only external evaluation, this multilingual benchmark does
not by itself satisfy that requirement; report the confirmed English subset
and the remaining shortfall explicitly.

## Eligibility and independence

- Positive: real photograph of a physical, approximately planar paper document,
  four visible or justifiably annotated TL/TR/BR/BL corners in original-image
  pixels, human-confirmed object type, condition, language/script, physical
  document group, and publisher-corner accuracy. Record actual English status.
- Negative: real image with no target physical paper document anywhere in the
  scene, human-confirmed category and full-scene check. Open Images object
  labels only nominate candidates.
- Preserve source image ID, direct source URL, photographer/author information,
  per-image license, SHA-256, original annotation, converted annotation,
  and review provenance. Do not combine synthetic images or SmartDoc-derived
  data with the independent real-image external test.
- Prevent exact/near image duplicates and shared physical document, scene,
  capture, author/source group across splits. Mechanical similarity checks are
  warnings; a human adjudicates physical identity. All views of one source
  document must stay together, and only one view is used unless independence
  can be defended.
- Keep three provenance layers distinct: publisher annotation, AI-assisted
  visual recommendation, and explicit human confirmation. Only the last may
  enter a verified manifest. AI proposals never satisfy a quota.

## Gates

Build manifests from individually saved human decisions, filling primary
candidates before compatible reserves. The manifest builder and validator
require the target counts and category cells above, valid files and corners,
source-group independence, and human review records. `READY` is mandatory
before calibration or external evaluation. Calibration may use only SmartDoc
development/validation positives and verified negative development/validation
images. Freeze configuration hashes before independent test evaluation; do
not inspect external test outcomes while tuning.

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run external/review_app.py
.\.venv\Scripts\python.exe scripts/prepare_external_manifests.py
.\.venv\Scripts\python.exe scripts/audit_external_candidates.py
.\.venv\Scripts\python.exe scripts/validate_iteration4_data.py
```

The historical README records the original 40 public/10 self positive and
50 public/15 self negative sourcing plan for traceability; it is not the
active quota under this authorized protocol.

## Acquisition snapshot, 2026-12-16

The intake holds 77 machine-valid Mendeley image/coordinate pairs and 126
Open Images negatives. The Open Images rows each retain a CC BY 2.0 URL;
Mendeley rows retain CC BY 4.0. Original source URLs, authors where supplied,
license links, SHA-256 hashes, and publisher coordinates remain in the
candidate files. The separate DocScanner, DocCornerDataset, and DocUNet
eligibility pilot is recorded in `external/acquisition/positive_source_pilot.json`.
Those pilot files are not promoted into the external manifest.

AI triage recommends 73 of the 126 Open Images candidates for acceptance;
every negative split-condition cell has enough proposed candidates. This is
only a review queue. The human ledger has zero decisions and the three verified
manifests have zero image rows. The candidate audit found no unreadable file,
hash mismatch, exact/near candidate duplication, or exact/near SmartDoc match;
all 203 physical identities still require review. The validator returns
`PENDING DATA` for every split.

In the review app, enter a reviewer name, start with the primary pending queue,
select an AI batch of about ten, inspect each full image and its corner overlay,
correct the proposed decision and metadata, then check the individual visual
and physical-group confirmations before submitting. Review reserve batches to
replace excluded primary images. The student must confirm 50 eligible planar
positives, 30/20/15 negatives by split, and every condition cell. If Mendeley
review cannot fill a positive condition cell, acquire only the needed additional
licensed real-image candidates, then repeat the integrity audit and review.

## Focused confirmation queue, 2026-12-16

`scripts/prepare_positive_inspection.py` generated original-resolution overlays
and native-pixel corner crops for all 77 Mendeley candidates. Individual AI
visual notes are in `external/acquisition/positive_visual_assessment.csv`.
`scripts/prepare_confirmation_queue.py` generated the 115-image primary queue
in `external/acquisition/confirmation_queue.csv`: 50 positives (15 normal,
10 complex background, 10 perspective, 10 uneven illumination, 5 partial
occlusion) and 65 negatives (30 development, 20 validation, 15 external test).
There are 13 positive and 8 negative reserve or uncertain queue entries.
These counts are proposals, not verified dataset counts. Some positive condition
assignments and publisher corners remain uncertain; the reviewer must correct
them in the batch app. The earliest batch is `POS-01` (10 positives).

No negative cell currently lacks primary candidates. Eight split-condition
cells have no reserve, listed in
`external/acquisition/confirmation_queue_report.json`; replacements will need
focused acquisition only if a primary is excluded. The historical three
Mendeley images once sidelined for language are pending human recheck; the
multilingual protocol does not treat language alone as an exclusion.
