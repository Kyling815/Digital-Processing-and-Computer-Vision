# AI-audited public-dataset external benchmark (2026-12-17)

This is an alternative research benchmark authorized by the project owner. It
does **not** satisfy independent human verification. The original human ledger,
manifest builder, and `READY` validator retain their prior meaning. No student
name was entered as a reviewer. The human-confirmed count is zero.

## Audit and eligibility

The 115 primary images (50 Mendeley document positives, 65 Open Images
negatives) were each inspected visually from original-image renderings in
`external/acquisition/ai_audit_panels/panel_01.jpg` through `panel_29.jpg`.
Every positive rendering includes the publisher's TL/TR/BR/BL corner overlay.
The originals of `mendeley_386` and `mendeley_429` were revisited at full
resolution because the first has strong reflection and the second is small.
The ledger records the image hash, scene and physical group, observed object,
category, script/language where identifiable, corner check or whole-scene
negative check, panel evidence, and AI reviewer designation for each image.
Publisher corner annotation and AI visual inspection are distinct provenance
layers. All `human_confirmed` values are false.

The target is a loose, planar paper document, card, ticket, or brochure that a
flatbed-like scanner could geometrically rectify. Packaging, furniture labels,
fixed metal signs, framed artwork, digital displays, and large billboards are
negative distractors. Negatives were inspected in their full image extent.
The language field is descriptive; the geometry benchmark includes all scripts.
Only unambiguously English-only positives enter the English subgroup. This
selection yields three English positives, so that subgroup has wide sampling
uncertainty and does not establish English-only benchmark sufficiency.

## Gates and quotas

`external/acquisition/ai_reviews.json` is the separate AI audit ledger.
`scripts/prepare_ai_audited_manifests.py` checks every record, image/panel
existence and SHA-256, license and landing URL, corners, review provenance,
source groups, all 115 primary IDs, and the category quotas. It additionally
runs the original mechanical integrity validator against the *separate*
`external/ai_audited` manifest root. Any exact duplicate, SmartDoc overlap,
cross-split group conflict, invalid corner, unmet quota, or near-duplicate
warning blocks `AI_AUDITED_READY`. It records all manifest and ledger hashes
in `external/ai_audited/validation_report.json`.

The positive external-test quotas are 15 normal, 10 complex background,
10 perspective distortion, 10 uneven illumination/shadow, and 5 partial
occlusion. Each negative category (screen, packaging box, framed rectangle,
wall sign, table surface) contributes 6 development, 4 validation, and 3
external-test images. No reserve was needed in this audit. The related
`mendeley_903` and `mendeley_904` candidates were inspected again: their
visible ticket serials differ (`G415113` and `G414312`), supporting two
physical items. Both remain in the external split.

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_ai_audited_manifests
.\.venv\Scripts\python.exe scripts/validate_iteration4_data.py --root external/ai_audited
.\.venv\Scripts\python.exe scripts/validate_iteration4_data.py --root external
```

The first command must report `AI_AUDITED_READY` before calibration. The
second reports the mechanical `READY` for the separate AI manifest root. The
third is the human protocol; it remains `PENDING DATA` until actual human
reviews are recorded.

## Limits

The AI judgments are fallible, particularly the paper boundary under glass,
partial occlusions, and tiny targets. The publisher's corner annotations have
not been independently redrawn. Source-group independence uses Open Images
author/source grouping and conservative visual grouping of Mendeley views;
unseen alternative photos of the same physical item cannot be ruled out.
Course rules must be checked separately if they explicitly require human
annotation verification or an English-only external test.
