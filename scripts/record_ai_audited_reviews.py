"""Record the completed visual inspection of the 115 primary contact-sheet entries.

This is a one-time audit record, not a classifier or a human-review writer. The
images were inspected individually in panels 01-29, with originals revisited
for 386 and 429. Edit an entry to UNRESOLVED or EXCLUDED if later inspection
finds a defect; never infer a review from candidate metadata alone.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.external_review_store import ROOT, read_candidates


POSITIVE_OBSERVATIONS = [
    'Printed Persian form lying flat on dark fabric; four outer corners visible.',
    'Small printed card on patterned fabric; four outer corners visible.',
    'Persian form fixed to a board beside another page; target edges distinct.',
    'Russian printed form on a contrasting surface; outer sheet visible.',
    'Handwritten tabular paper; page boundary distinct from the background.',
    'Persian table sheet; four paper corners visible.',
    'Single pinned Persian page; surrounding board distinct.',
    'Persian form on patterned carpet; flat rectangular sheet.',
    'Printed flyer on fabric; outer paper boundary visible.',
    'Small printed business card; outer card boundary visible.',
    'Printed Book City card against decorative metal; four corners visible.',
    'Printed course sheet; outer page visible.',
    'Orange notice fixed to a wall; page boundary visible.',
    'Bilingual travel flyer; outer page visible.',
    'Handwritten Persian sheet; outer page visible.',
    'Persian printed page on patterned carpet; four corners visible.',
    'Turkish printed flyer; page outline distinct.',
    'Orange card overlapping other cards; annotated target outline visible.',
    'Large bilingual printed flyer; target sheet visible.',
    'Handwritten mathematics page adjacent to another page; target boundary visible.',
    'Long printed ticket or leaflet; four outer corners visible.',
    'Persian sheet fixed to wall; page boundary visible.',
    'Small yellow printed leaflet on paving; original inspected at full resolution.',
    'Printed ticket on contrasting surface; four corners visible.',
    'Conference flyer on display surface; outer paper boundary visible.',
    'Persian appliance flyer on patterned fabric; outer sheet visible.',
    'Persian sport notice against dark background; four corners visible.',
    'Red printed leaflet on floor; four paper corners visible.',
    'Turkish transit pass overlapping another pass; annotated front card visible.',
    'Printed ticket card on textured surface; four corners visible.',
    'Upside-down business card against patterned metal; four corners visible.',
    'Persian business card on dark wood; four corners visible.',
    'Turkish museum ticket on floor; four corners visible.',
    'English printed design card against a screen; physical card edge visible.',
    'Printed brochure cover over another brochure; outer cover boundary visible.',
    'Persian page under strong reflection and shadow; original inspected at full resolution.',
    'Persian paper against reflective glass; outer sheet visible.',
    'Ruled Persian sheet on dark background; four corners visible.',
    'Blue printed poster behind glass; outer sheet distinct despite reflection.',
    'Persian typed notice behind glass; outer sheet visible.',
    'Persian notice behind reflective glass; four corners visible.',
    'Persian sheet in transparent sleeve; outer page boundary visible.',
    'Printed diagram page on dark surface; edges visible.',
    'Blue printed brochure on bright surface; four corners visible.',
    'Yellow taxi flyer beneath keyboard; uneven illumination visible.',
    'English printed sheet held by hand; upper corner partly occluded.',
    'Printed Persian food flyer held at lower edge; local edge occlusion.',
    'Turkish transit map leaflet held by hand; lower edge partly occluded.',
    'Persian notice behind display glass; reflections obscure part of page.',
    'Persian typed page overlapped by another sheet at lower left.',
]

NEGATIVE_CUES = {
    'screen': 'Electronic display dominates; no loose paper page in the full scene.',
    'packaging_box': 'Three-dimensional container or package; no loose paper page in the full scene.',
    'framed_rectangle': 'Framed art, photo, mirror, or display; no scannable loose paper page.',
    'wall_sign': 'Fixed sign, graffiti, or billboard; no scannable loose paper page.',
    'table_surface': 'Furniture or table surface; no scannable loose paper page.',
}


def main() -> None:
    queue = [r for r in csv.DictReader((ROOT / 'acquisition/confirmation_queue.csv').open(
        encoding='utf-8-sig', newline='')) if r['queue_role'] == 'primary']
    assert len(queue) == 115 and sum(r['proposed_label'] == 'document' for r in queue) == 50
    assert len(POSITIVE_OBSERVATIONS) == 50
    candidates = {r['image_id']: r for r in read_candidates(ROOT)}
    records = []
    now = datetime.now(timezone.utc).isoformat()
    for index, q in enumerate(queue, 1):
        c = candidates[q['image_id']]
        positive = index <= 50
        category = q['proposed_condition']
        related = q['possible_related_photo_ids'].strip()
        physical_group = f"physical_{q['image_id']}" if positive else c['source_group_id']
        language = q['proposed_language_script'].replace('?', ' (likely)')
        if language == 'Uncertain Latin script':
            language = 'Latin script; language undetermined'
        if language == 'Diagrams and uncertain script':
            language = 'Diagrams; text language undetermined'
        records.append({
            'image_id': q['image_id'], 'status': 'AI_AUDITED',
            'verification_provenance': ['PUBLISHER_ANNOTATED', 'AI_AUDITED'] if positive else ['AI_AUDITED'],
            'human_confirmed': False, 'reviewer': 'AI-assisted audit agent',
            'reviewed_at': now, 'candidate_sha256': c['sha256'],
            'split': q['proposed_split'], 'label': q['proposed_label'],
            'category': category, 'language_script': language if positive else '',
            'verified_english': positive and language == 'English',
            'scene_id': c['scene_id'], 'object_id': c['object_id'],
            'source_group_id': physical_group,
            'related_photo_ids': related.split() if related else [],
            'physical_identity_basis': ('Distinct printed ticket serial G415113 versus G414312.'
                                        if q['image_id'] in {'mendeley_903', 'mendeley_904'} else
                                        'Unique visible document design among selected images.' if positive else
                                        'Open Images author/source grouping and distinct scene inspection.'),
            'corner_verified': positive, 'whole_image_negative_checked': not positive,
            'corners': json.loads(c['corners']) if positive else [],
            'observation': POSITIVE_OBSERVATIONS[index - 1] if positive else NEGATIVE_CUES[category],
            'audit_method': ('Original-image contact panel with publisher corner overlay; '
                             'individual image inspected, whole scene checked; '
                             'original full-resolution revisit for mendeley_386 and mendeley_429.'),
            'evidence_panel': f'acquisition/ai_audit_panels/panel_{(index - 1)//4 + 1:02}.jpg',
            'limitations': ('Paper extent inferred through glass/reflection.' if q['image_id'] in
                            {'mendeley_386', 'mendeley_490', 'mendeley_226', 'mendeley_274', 'mendeley_1101'} else ''),
        })
    out = ROOT / 'acquisition/ai_reviews.json'
    out.write_text(json.dumps({'protocol': 'AI_AUDITED_PUBLIC_DATASET_V1',
                               'reviewer': 'AI-assisted audit agent',
                               'human_confirmed_count': 0, 'records': records},
                              indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Wrote {len(records)} AI review records')


if __name__ == '__main__':
    main()
