# Iteration 4 external data protocol

Target class: a single, physically flat English paper document whose visible
boundary can be annotated as a quadrilateral. Blank or sparsely printed sheets
are positive when the document boundary is verifiable. A screen displaying text,
printed packaging, a sign, a tabletop rectangle, or a textured surface is negative
unless the task's physical-paper definition is met. Partially occluded documents
whose four corners cannot be reliably inferred are `ambiguous` and excluded from
automatic detection rates; report their count separately. Decide labels before
running any detector.

Prepare three *independent* manifests from the supplied examples:

- `negative_development.csv`: target 30 non-document images, for feature design.
- `negative_validation.csv`: target 20 non-document images, for threshold calibration.
- `external_test.csv`: target 50 positive English paper documents and 15 negatives.

The acquisition allocation is 40 Mendeley positives plus 10 self-collected
positives; 25/15/10 Open Images negatives in development/validation/external
test plus 5 self-collected negatives in each split. Public candidates have
been downloaded, but their human verification flags remain 0. See
`acquisition/README.md` and `acquisition/manifest_build_report.json` for exact
status. The Mendeley source includes visibly non-English documents, so the
40-English-positive quota is not guaranteed by download count alone.

Every image needs acquisition source, category, and a manually verified label.
Assign stable `scene_id`, `object_id`, and `source_group_id` values. The same physical scene, object, or capture group
must not appear across splits, even when photographed again. The validator checks
these IDs, exact image hashes, and a simple perceptual near-duplicate warning;
visually inspect warnings because perceptual hashes cannot prove independence.
Positive rows require a manually checked TL, TR, BR, BL polygon as JSON and
`verified_english=1`. Negative rows have empty corners. Images must be distinct
across splits and must not come from SmartDoc or its processed split. Include
challenging negatives such as rectangular objects, screens with text, packaging,
and textured backgrounds. Do not use external test results for parameter choice.

Run `py -3.11 scripts/validate_iteration4_data.py`. The command reports
`PENDING DATA` until the manifests and verified images exist. The repository
contains downloaded candidates but no verified benchmark rows; synthetic
examples are separate controlled tests.
Once all three manifests pass validation, run
`py -3.11 scripts/run_iteration4_external.py --split external_test --config configs/final_a9.yaml`.
