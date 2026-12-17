# CO3057 external data acquisition and review

> Historical sourcing record. The authorized active protocol is
> [external_public_only_protocol.md](../../docs/external_public_only_protocol.md):
> 50 public positive and 65 public negative images, with no self-collected
> quota. Counts and commands below describe the earlier acquisition snapshot.

## Current acquisition

| Source | Physical downloads | Candidate rows | Planned primary rows | Human verified |
|---|---:|---:|---:|---:|
| Mendeley v3 | 80 JPEG + 80 GT CSV | 77 valid candidate pairs | 40 external positive | 0 |
| Open Images V7 | 60 JPEG | 60 | 25 negative development, 15 negative validation, 10 negative external test | 0 |
| Self collected | 0 | 0 | 10 positive + 15 negative | 0 |

The Mendeley metadata API returned 2,896 file entries. A filename pair of
`(number).jpg` and `(number).csv` was recognized for 1,094 items. The sampled
80 pairs yielded 77 valid decoded images and quadrilaterals. Three publisher
CSV pairs (36, 329, 1066) had coordinates outside their decoded images and
were excluded. The 77 valid candidates include 40 proposed primary, 34
reserve, and three visibly non-English exclusions. The actual Mendeley CSV contains eight pixel coordinates followed
by a camera model; inspected rows use TL, BL, BR, TR. The acquisition utility
converts them to project order TL, TR, BR, BL in original-image pixels. A visual
check of this conversion is still required for each candidate.

The Mendeley dataset is [A New Image Dataset for Document Corner Localization,
version 3](https://data.mendeley.com/datasets/x3nm4cxr83/3), DOI
`10.17632/x3nm4cxr83.3`, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Cite S. Baniadamdizaj, M. Soheili, and A. Mansouri, *A New Image Dataset for
Document Corner Localization*, MVIP 2020, DOI `10.1109/MVIP49855.2020.9116896`.
Three visually inspected candidate images (1000, 274, 580) contained Persian
text. Their publisher coordinates were retained as proposals, but none is
counted as a verified English target. The suitability of this dataset for the
required 40 English positives is unresolved.

Open Images candidates were selected from the [official V7 download
page](https://storage.googleapis.com/openimages/web/download_v7.html) using
the official validation/test box CSV and image metadata. The fixed five
conditions are screen, packaging box, framed rectangle, wall sign, and table
surface. Each condition contributes five primary development, three primary
validation, and two external test candidates; development and validation have
one additional reserve per condition. IDs are ordered by a fixed SHA-256 rule.
The images are downloaded individually from the public CVDF S3 bucket, using
only selected IDs. All 60 selected images carry a per-image
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) license URL, original
photo landing URL, and author profile. Source authors are disjoint across the
proposed project splits. Open Images object boxes nominate candidates but do
not prove that the entire image lacks a paper document. All 60 need whole-image
visual review before receiving a negative label.

[DocUNet](https://www3.cs.stonybrook.edu/~cvl/docunet.html) was not acquired:
it is an optional rectification benchmark, and its page does not provide a
clear reuse license for the image bundle. It is not needed for this corner
localization intake.

## Integrity and independence

`candidate_integrity_report.json` compares all 137 candidate images to each
other and to 150 processed SmartDoc images. It found no unreadable or
hash-mismatched candidates, duplicate IDs, exact duplicate files, exact
SmartDoc copies, dHash near matches at Hamming distance <=3, or recorded
cross-split scene/object ID conflicts. This does not establish physical object
independence: Mendeley scene/object IDs are provisional, and a person must
check whether the same physical document or scene appears more than once.
Mendeley source images have no proposed development/validation use; all are
reserved for external test. No A0-A9 predictions were used to choose images.

## Review and annotation workflow

1. Start the review app with the command below. Its default queue contains the
   90 primary public candidates. The static `review_gallery.html` is a quick
   overview; red outlines on Mendeley images show
   proposed publisher corners. Inspect each entire image and the original
   photo/source metadata. Reject Persian or other non-English positives,
   screens, books with ambiguous target boundaries, occluded corners, and
   negative candidates that contain any target paper document.
2. In the app, choose Accept or Exclude and enter the true physical scene,
   object, and capture/source group IDs, confirmed label, condition, reviewer,
   exclusion reason when needed, and explanatory note. Positive
   rows require verified English text and four visually checked corners.
   Negative rows require a visual check of the whole image. Exclude ambiguous
   cases. Each Save writes an atomic record to `reviews.json`; reopening the app
   resumes from the next pending image. Review primary candidates first. Only
   review reserves for a category and split with an excluded or missing primary.
3. For 25 self-collected photos, fill
   `self_collected_import.example.csv`: ten positive rows in `external_test`
   and five negative rows in each of `negative_development`,
   `negative_validation`, and `external_test`. Capture different scenes and
   physical objects and capture groups across splits. Add `source_group_id` to
   every row. Run the importer, then review those rows in the app. Import can
   be repeated with new photos; existing candidate rows and reviews persist.
4. Build the three benchmark manifests. The builder admits only explicit
   acceptances with a recorded reviewer, review time, checked label, and required
   annotation. It fills each split and condition quota from primary candidates
   first, then same-category reviewed reserves. Run the independent
   validator; inspect any near-duplicate warning manually. Do not run the
   external benchmark until status is `READY`.

Example review command for one Mendeley image, after actually inspecting it:

```powershell
.venv\Scripts\python.exe scripts/review_external_candidate.py --help
```

The CLI is an alternative for one image at a time. It requires an explicit
`--decision`, checked label/category, reviewer, physical group IDs, note, and
visual-check flags. Use the app for the main review queue. Do not mark every
Open Images candidate negative from its class box alone.

## Reproduction commands

Run from the project root. The existing release environment contains the
needed `requests`, OpenCV, and NumPy packages. FiftyOne is not required.

```powershell
.venv\Scripts\python.exe scripts/acquire_openimages_external.py
.venv\Scripts\python.exe scripts/acquire_mendeley_external.py
.venv\Scripts\python.exe scripts/build_external_review_gallery.py
.venv\Scripts\python.exe -m streamlit run external/review_app.py
.venv\Scripts\python.exe scripts/audit_external_candidates.py
.venv\Scripts\python.exe scripts/import_self_collected_external.py --source-dir C:\path\to\photos --sheet external\acquisition\self_collected_import.csv
.venv\Scripts\python.exe scripts/prepare_external_manifests.py
.venv\Scripts\python.exe scripts/validate_iteration4_data.py
```

The final benchmark command remains intentionally unrun while validation
reports `PENDING DATA`. Public image pixels and metadata cache are ignored by
Git; candidate CSVs preserve IDs, hashes, source URLs, and license URLs.
Human decisions live in the separate `reviews.json` ledger, which is retained
when acquisition refreshes candidate CSVs. Back up this ledger during review.
If fewer than 40 eligible Mendeley positives remain after reviewing the 34
reserves, fetch a limited new batch with
`.venv\Scripts\python.exe scripts/acquire_more_mendeley_external.py --batch-size 10`.
The optional [DocUNet benchmark](https://www3.cs.stonybrook.edu/~cvl/docunet.html)
needs a reuse-license check, planar-image screening, and manual four-corner
annotations before it can contribute any eligible positive.
