"""Record contact-sheet triage separately from human review decisions."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.external_review_store import ROOT, read_candidates


NON_ENGLISH = {
    'mendeley_386', 'mendeley_641', 'mendeley_204', 'mendeley_692',
    'mendeley_164', 'mendeley_1021', 'mendeley_542', 'mendeley_801',
    'mendeley_269', 'mendeley_102', 'mendeley_544', 'mendeley_643',
    'mendeley_807', 'mendeley_585', 'mendeley_377', 'mendeley_490',
    'mendeley_199', 'mendeley_1086', 'mendeley_797', 'mendeley_816',
    'mendeley_481', 'mendeley_401', 'mendeley_263', 'mendeley_483',
    'mendeley_640', 'mendeley_127', 'mendeley_766',
    'mendeley_1078',
}
UNCERTAIN_POSITIVE = {
    'mendeley_1011': 'Printed retail flyer; English words visible, but predominant document language and scope need full-size review.',
    'mendeley_61': 'Physical board has a circuit graphic and little readable text; English scope uncertain.',
    'mendeley_857': 'Turkish brochure; English scope requires adjudication.',
    'mendeley_1013': 'Lined sheet with no reliably readable English text.',
    'mendeley_970': 'Retail flyer with English product words; primary language and document scope uncertain.',
    'mendeley_262': 'Table form; language too small to establish from contact sheet.',
    'mendeley_856': 'Card with English-looking small print; full-size language and scope check needed.',
    'mendeley_942': 'Bilingual travel flyer; English content visible but target-language rule needs adjudication.',
    'mendeley_919': 'Retail flyer with English product words; primary language and paper scope uncertain.',
    'mendeley_442': 'Form text too small to establish English scope from contact sheet.',
    'mendeley_903': 'Bilingual Turkish/English ticket brochure; English-language scope requires adjudication.',
}
LIKELY_ENGLISH = {
    'mendeley_121': 'English printed instruction sheet; proposed quadrilateral appears to follow paper boundary.',
}
NEGATIVE_FLAGS = {
    'oi_validation_d8fbeafad402da5b': 'A physical newspaper is visible on the wall; inspect target-paper rule.',
    'oi_validation_6063972a8e6fd41f': 'Rooster image does not match proposed wall_sign category.',
    'oi_validation_aafb7abc9ff8126e': 'Printed game case rather than wall sign; category mismatch.',
    'oi_validation_356ee35811299b3e': 'Person holds a printed poster or record sleeve; possible target paper.',
    'oi_validation_805c7d693fd2f5ba': 'Printed booklet and shipping label visible beside box; possible target paper.',
    'oi_validation_120aa891935c39e0': 'Printed CD cover rather than wall sign; category mismatch.',
    'oi_test_134197013273c8e5': 'Physical book cover is the main subject; possible target document and category mismatch.',
    'oi_test_92c1cc1cb09fb643': 'Framed printed artwork rather than wall sign; category mismatch.',
    'oi_test_3c02f16f6567141c': 'Digital illustration, not a photographed framed object; category needs review.',
}

rows = []
for row in read_candidates(ROOT):
    if row['candidate_role'] != 'primary':
        continue
    image_id = row['image_id']
    if row['_source_key'] == 'mendeley':
        if image_id in NON_ENGLISH:
            status, reason = 'EXCLUDE_RECOMMENDED', 'Predominantly Persian/Arabic-script or Turkish text is visible; outside English-document scope.'
            if image_id == 'mendeley_1078':
                reason += ' Publisher corner overlay also appears to miss a corner.'
        elif image_id in UNCERTAIN_POSITIVE:
            status, reason = 'HUMAN_CONFIRMATION_REQUIRED', UNCERTAIN_POSITIVE[image_id]
        elif image_id in LIKELY_ENGLISH:
            status, reason = 'ACCEPT_RECOMMENDED', LIKELY_ENGLISH[image_id]
        else:
            status, reason = 'HUMAN_CONFIRMATION_REQUIRED', 'Full-resolution language and corner review still needed.'
        assessment = 'Proposed GT overlaid in contact sheet; original-resolution corner check pending.'
    else:
        if image_id in NEGATIVE_FLAGS:
            status, reason = 'HUMAN_CONFIRMATION_REQUIRED', NEGATIVE_FLAGS[image_id]
        else:
            status, reason = 'ACCEPT_RECOMMENDED', 'No target paper document apparent in contact-sheet whole-scene view; inspect original resolution before confirmation.'
        assessment = 'No positive corner annotation applies.'
    rows.append({
        'image_id': image_id, 'proposed_label': row['proposed_label'],
        'proposed_decision': status, 'reason': reason,
        'annotation_assessment': assessment, 'proposed_category': row['category'],
        'proposed_split': row['proposed_split'],
        'proposed_source_group': row.get('source_group_id') or row.get('author_profile_url') or 'PHYSICAL_GROUP_PENDING',
        'human_confirmation_required': '1',
        'verification_method': 'AI visual triage of EXIF-corrected contact sheet with GT overlay; original-resolution individual review pending',
    })
path = ROOT / 'acquisition' / 'ai_primary_recommendations.csv'
with path.open('w', encoding='utf-8', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f'Wrote {len(rows)} preliminary recommendations')
