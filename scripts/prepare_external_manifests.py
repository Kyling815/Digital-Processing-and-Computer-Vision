"""Build benchmark manifests only from recorded, explicit human acceptances."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.external_review_store import ROOT, read_candidates, read_reviews


SPLITS = ('negative_development', 'negative_validation', 'external_test')
HEADERS = ('image_id', 'image_path', 'label', 'source', 'category', 'scene_id',
           'object_id', 'source_group_id', 'annotation_verified',
           'verified_english', 'language_script', 'language_reviewed',
           'corners', 'reviewer', 'reviewed_at',
           'image_sha256', 'license_url', 'original_landing_url')
QUOTAS = {
    ('negative_development', 'openimages', 'non_document'): 30,
    ('negative_validation', 'openimages', 'non_document'): 20,
    ('external_test', 'openimages', 'non_document'): 15,
    ('external_test', 'mendeley', 'document'): 50,
}
NEGATIVE_CATEGORIES = ('screen', 'packaging_box', 'framed_rectangle', 'wall_sign', 'table_surface')
POSITIVE_TARGETS = {'normal_document': 15, 'complex_background': 10,
                    'perspective_distortion': 10, 'uneven_illumination_shadow': 10,
                    'partial_occlusion': 5}


def category_targets(candidates: list[dict]) -> Counter:
    """Authorized public-only target counts, independent of candidate availability."""
    targets = Counter({('external_test', 'mendeley', key): value
                       for key, value in POSITIVE_TARGETS.items()})
    for split, count in (('negative_development', 6), ('negative_validation', 4),
                         ('external_test', 3)):
        for category in NEGATIVE_CATEGORIES:
            targets[(split, 'openimages', category)] = count
    return targets


def accepted_record(candidate: dict, review: dict, root: Path) -> tuple[dict | None, str | None]:
    if review.get('status') != 'accepted':
        return None, None
    image_id = candidate['image_id']
    if (review.get('image_id') != image_id or
        review.get('candidate_sha256') != candidate['sha256'] or
        review.get('label') != candidate['proposed_label'] or
        not review.get('reviewer') or not review.get('reviewed_at') or
        not review.get('visual_check') or not review.get('note')):
        return None, f'{image_id}: incomplete or stale human review record'
    if not all(review.get(key) for key in ('scene_id', 'object_id', 'source_group_id', 'category')):
        return None, f'{image_id}: missing physical group or condition category'
    label = review['label']
    if label == 'document':
        if not (review.get('language_reviewed') and review.get('language_script')
                and review.get('corner_verified')
                and review.get('corners')):
            return None, f'{image_id}: language/script or four corners unverified'
    elif label == 'non_document':
        if not review.get('whole_image_negative_checked') or review.get('corners'):
            return None, f'{image_id}: whole-image negative check incomplete'
    else:
        return None, f'{image_id}: ambiguous label cannot be promoted'
    path = root / candidate['image_path']
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != candidate['sha256']:
        return None, f'{image_id}: image missing or changed since review'
    return {
        'image_id': image_id, 'image_path': candidate['image_path'],
        'label': label, 'source': candidate['source'], 'category': review['category'],
        'scene_id': review['scene_id'], 'object_id': review['object_id'],
        'source_group_id': review['source_group_id'], 'annotation_verified': '1',
        'verified_english': '1' if review.get('verified_english') else '0',
        'language_script': review.get('language_script', '') if label == 'document' else '',
        'language_reviewed': '1' if review.get('language_reviewed') else '0',
        'corners': json.dumps(review['corners']) if label == 'document' else '',
        'reviewer': review['reviewer'], 'reviewed_at': review['reviewed_at'],
        'image_sha256': candidate['sha256'], 'license_url': candidate['license_url'],
        'original_landing_url': candidate['original_landing_url'],
    }, None


def build(root: Path = ROOT) -> dict:
    candidates = read_candidates(root)
    reviews = read_reviews(root)
    targets = category_targets(candidates)
    selected = {split: [] for split in SPLITS}
    counts, condition_counts = Counter(), Counter()
    errors, excluded, historical_triage_pending = [], [], []
    known = {row['image_id'] for row in candidates}
    errors.extend(f'{image_id}: review without candidate' for image_id in reviews if image_id not in known)
    for row in candidates:
        review = reviews.get(row['image_id'], {})
        if review.get('status') == 'excluded':
            excluded.append({'image_id': row['image_id'], 'reason': review.get('exclusion_reason'),
                             'source': row['_source_key'], 'role': row['candidate_role']})
        elif row['candidate_role'] == 'excluded_visual_triage' and not review:
            historical_triage_pending.append(row['image_id'])
    priority = {'primary': 0, 'reserve': 1, 'excluded_visual_triage': 2}
    ordered = sorted(candidates, key=lambda row: (priority.get(row['candidate_role'], 3),
                                                  row['_source_key'], row['_selection_order']))
    selected_roles = Counter()
    for candidate in ordered:
        review = reviews.get(candidate['image_id'], {})
        manifest_row, error = accepted_record(candidate, review, root)
        if error:
            errors.append(error)
        if manifest_row is None:
            continue
        split, source, label = (candidate['proposed_split'], candidate['_source_key'],
                                manifest_row['label'])
        key = (split, source, label)
        condition_key = (split, source, manifest_row['category'])
        if key not in QUOTAS or counts[key] >= QUOTAS[key]:
            continue
        if source in {'openimages', 'mendeley'} and condition_counts[condition_key] >= targets[condition_key]:
            continue
        selected[split].append(manifest_row)
        counts[key] += 1
        condition_counts[condition_key] += 1
        selected_roles[candidate['candidate_role']] += 1
    source_groups = defaultdict(set)
    scenes = defaultdict(set)
    objects = defaultdict(set)
    for split, rows in selected.items():
        for row in rows:
            source_groups[row['source_group_id']].add(split)
            scenes[row['scene_id']].add(split)
            objects[row['object_id']].add(split)
    group_conflicts = {kind: {group: sorted(splits) for group, splits in groups.items()
                              if len(splits) > 1}
                       for kind, groups in (('source_group_id', source_groups),
                                            ('scene_id', scenes), ('object_id', objects))}
    for split, rows in selected.items():
        path = root / f'{split}.csv'
        with path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=HEADERS)
            writer.writeheader()
            writer.writerows(rows)
    quota_progress = {f'{split}:{source}:{label}': {
        'selected': counts[split, source, label], 'target': target,
        'missing': target - counts[split, source, label]}
        for (split, source, label), target in QUOTAS.items()}
    category_progress = {f'{split}:{source}:{category}': {
        'selected': condition_counts[split, source, category], 'target': target,
        'missing': target - condition_counts[split, source, category]}
        for (split, source, category), target in sorted(targets.items())}
    complete = all(value['missing'] == 0 for value in quota_progress.values())
    report = {
        'status': ('INVALID' if errors or any(group_conflicts.values()) else
                   'READY_FOR_VALIDATOR' if complete else 'PENDING HUMAN REVIEW OR IMAGES'),
        'candidate_count': len(candidates),
        'human_reviewed_candidate_count': sum(
            reviews.get(row['image_id'], {}).get('status') in {'accepted', 'excluded'}
            for row in candidates),
        'human_accepted_candidate_count': sum(
            reviews.get(row['image_id'], {}).get('status') == 'accepted' for row in candidates),
        'verified_positive_count': sum(row['label'] == 'document' for rows in selected.values() for row in rows),
        'verified_negative_count_by_split': {
            split: sum(row['label'] == 'non_document' for row in rows)
            for split, rows in selected.items()},
        'selected_count_by_split': {split: len(rows) for split, rows in selected.items()},
        'selected_primary_and_reserve': dict(selected_roles),
        'excluded_candidates': excluded,
        'exclusion_reason_counts': dict(Counter(row['reason'] for row in excluded)),
        'historical_english_only_triage_pending_recheck': historical_triage_pending,
        'quota_progress': quota_progress,
        'condition_category_progress': category_progress,
        'physical_group_cross_split_conflicts': group_conflicts,
        'errors': errors,
        'note': 'Run validate_iteration4_data.py; no benchmark may run unless it returns READY.',
    }
    output = root / 'acquisition/manifest_build_report.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main() -> None:
    print(json.dumps(build(ROOT), indent=2))


if __name__ == '__main__':
    main()
