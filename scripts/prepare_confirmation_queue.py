"""Prepare an AI-proposed 115-image review queue without creating human decisions."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.external_review_store import ROOT, read_candidates, read_reviews
from scripts.prepare_external_manifests import NEGATIVE_CATEGORIES, POSITIVE_TARGETS


FIELDS = ('image_id', 'queue_role', 'confirmation_batch', 'proposed_split',
          'proposed_label', 'proposed_condition', 'proposed_language_script',
          'ai_recommendation', 'ai_observation', 'annotation_concern',
          'possible_related_photo_ids', 'proposed_source_group',
          'source_group_basis', 'source', 'license_url', 'original_landing_url')
NEGATIVE_PER_CATEGORY = {'negative_development': 6,
                         'negative_validation': 4, 'external_test': 3}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def build(root: Path = ROOT) -> dict:
    candidates = read_candidates(root)
    by_id = {row['image_id']: row for row in candidates}
    positive = read_csv(root / 'acquisition/positive_visual_assessment.csv')
    negative_ai = {row['image_id']: row for row in
                   read_csv(root / 'acquisition/ai_recovery_recommendations.csv')}
    expected_positive = {row['source_image_id'] for row in candidates
                         if row['_source_key'] == 'mendeley'}
    if {row['source_image_id'] for row in positive} != expected_positive:
        raise ValueError('Positive assessment must cover every Mendeley candidate once')
    shortlist = [row for row in positive if row['ai_status'] == 'SHORTLIST']
    if Counter(row['proposed_condition'] for row in shortlist) != Counter(POSITIVE_TARGETS):
        raise ValueError('Positive shortlist does not meet fixed condition targets')
    entries = []
    for index, item in enumerate(shortlist):
        image_id = f"mendeley_{item['source_image_id']}"
        candidate = by_id[image_id]
        entries.append({
            'image_id': image_id, 'queue_role': 'primary',
            'confirmation_batch': f'POS-{index // 10 + 1:02d}',
            'proposed_split': 'external_test', 'proposed_label': 'document',
            'proposed_condition': item['proposed_condition'],
            'proposed_language_script': item['proposed_language_script'],
            'ai_recommendation': 'ACCEPT_RECOMMENDED',
            'ai_observation': item['visual_observation'],
            'annotation_concern': item['concern'],
            'possible_related_photo_ids': item['possible_related_photo_ids'],
            'proposed_source_group': '',
            'source_group_basis': 'Physical identity unresolved; reviewer must identify group',
            'source': candidate['source'], 'license_url': candidate['license_url'],
            'original_landing_url': candidate['original_landing_url'],
        })
    positive_reserves = []
    for item in positive:
        if item['ai_status'] not in {'RESERVE', 'UNCERTAIN'}:
            continue
        image_id = f"mendeley_{item['source_image_id']}"
        candidate = by_id[image_id]
        positive_reserves.append({
            'image_id': image_id, 'queue_role': 'reserve',
            'confirmation_batch': 'POS-RESERVE',
            'proposed_split': 'external_test', 'proposed_label': 'document',
            'proposed_condition': item['proposed_condition'],
            'proposed_language_script': item['proposed_language_script'],
            'ai_recommendation': ('ACCEPT_RESERVE' if item['ai_status'] == 'RESERVE'
                                  else 'UNCERTAIN'),
            'ai_observation': item['visual_observation'],
            'annotation_concern': item['concern'],
            'possible_related_photo_ids': item['possible_related_photo_ids'],
            'proposed_source_group': '',
            'source_group_basis': 'Physical identity unresolved; reviewer must identify group',
            'source': candidate['source'], 'license_url': candidate['license_url'],
            'original_landing_url': candidate['original_landing_url'],
        })
    negatives = [row for row in candidates if row['_source_key'] == 'openimages']
    selected_negative = []
    negative_reserves = []
    reserve_by_cell = {}
    for split, target in NEGATIVE_PER_CATEGORY.items():
        for condition in NEGATIVE_CATEGORIES:
            proposed = [row for row in negatives if row['proposed_split'] == split
                        and row['category'] == condition and
                        negative_ai[row['image_id']]['ai_recommendation'] == 'ACCEPT_RECOMMENDED']
            proposed.sort(key=lambda row: (row['candidate_role'] != 'primary',
                                           row['_selection_order']))
            if len(proposed) < target:
                raise ValueError(f'Insufficient negative AI proposals: {split}:{condition}')
            selected_negative.extend(proposed[:target])
            negative_reserves.extend(proposed[target:])
            reserve_by_cell[f'{split}:{condition}'] = len(proposed) - target
    selected_groups = defaultdict(set)
    for row in selected_negative:
        selected_groups[row['source_group_id']].add(row['proposed_split'])
    conflicts = {group: sorted(splits) for group, splits in selected_groups.items()
                 if len(splits) > 1}
    if conflicts:
        raise ValueError(f'Proposed negative source group overlap: {conflicts}')
    split_prefix = {'negative_development': 'NEG-DEV',
                    'negative_validation': 'NEG-VAL', 'external_test': 'NEG-TEST'}
    split_indices = Counter()
    for row in selected_negative:
        split = row['proposed_split']
        index = split_indices[split]
        split_indices[split] += 1
        ai = negative_ai[row['image_id']]
        entries.append({
            'image_id': row['image_id'], 'queue_role': 'primary',
            'confirmation_batch': f'{split_prefix[split]}-{index // 10 + 1:02d}',
            'proposed_split': split, 'proposed_label': 'non_document',
            'proposed_condition': row['category'], 'proposed_language_script': '',
            'ai_recommendation': ai['ai_recommendation'],
            'ai_observation': ai['ai_observation'],
            'annotation_concern': 'Inspect entire original image for any target paper',
            'possible_related_photo_ids': '',
            'proposed_source_group': row['source_group_id'],
            'source_group_basis': 'Open Images author profile; physical scene still unverified',
            'source': row['source'], 'license_url': row['license_url'],
            'original_landing_url': row['original_landing_url'],
        })
    for row in negative_reserves:
        split = row['proposed_split']
        ai = negative_ai[row['image_id']]
        negative_reserve = {
            'image_id': row['image_id'], 'queue_role': 'reserve',
            'confirmation_batch': f'{split_prefix[split]}-RESERVE',
            'proposed_split': split, 'proposed_label': 'non_document',
            'proposed_condition': row['category'], 'proposed_language_script': '',
            'ai_recommendation': ai['ai_recommendation'],
            'ai_observation': ai['ai_observation'],
            'annotation_concern': 'Inspect entire original image for any target paper',
            'possible_related_photo_ids': '',
            'proposed_source_group': row['source_group_id'],
            'source_group_basis': 'Open Images author profile; physical scene still unverified',
            'source': row['source'], 'license_url': row['license_url'],
            'original_landing_url': row['original_landing_url'],
        }
        entries.append(negative_reserve)
    entries.extend(positive_reserves)
    with (root / 'acquisition/confirmation_queue.csv').open(
            'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(entries)
    selected = [row for row in entries if row['queue_role'] == 'primary']
    reviews = read_reviews(root)
    batch_counts = dict(Counter(row['confirmation_batch'] for row in selected))
    next_batch = next((row['confirmation_batch'] for row in selected
                       if reviews.get(row['image_id'], {}).get('status') not in
                       {'accepted', 'excluded'}), None)
    report = {
        'status': 'AI SHORTLIST; HUMAN CONFIRMATION PENDING',
        'shortlist_positive': sum(row['proposed_label'] == 'document' for row in selected),
        'shortlist_negative_by_split': dict(Counter(
            row['proposed_split'] for row in selected if row['proposed_label'] == 'non_document')),
        'shortlist_positive_conditions': dict(Counter(
            row['proposed_condition'] for row in selected if row['proposed_label'] == 'document')),
        'negative_reserve_by_cell': reserve_by_cell,
        'negative_cells_without_reserves': sorted(cell for cell, count in reserve_by_cell.items()
                                                  if count == 0),
        'positive_reserve_candidates': len(positive_reserves),
        'negative_reserve_candidates': len(negative_reserves),
        'physical_source_group_conflicts': conflicts,
        'human_confirmed_shortlist_decisions': sum(
            reviews.get(row['image_id'], {}).get('status') in {'accepted', 'excluded'}
            for row in selected),
        'batch_counts': batch_counts,
        'next_batch': next_batch,
        'note': 'AI-only shortlist. Some proposed positive conditions need human adjudication; '
                'no review ledger or verified manifest is changed.',
    }
    (root / 'acquisition/confirmation_queue_report.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
