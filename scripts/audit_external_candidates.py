"""Audit acquired candidates against each other and processed SmartDoc photos."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
try:
    from scripts.external_review_store import read_reviews
except ModuleNotFoundError:  # direct script execution from scripts/
    from external_review_store import read_reviews


ROOT = Path('external')
CANDIDATES = (ROOT / 'acquisition/openimages_candidates.csv',
              ROOT / 'acquisition/mendeley_candidates.csv',
              ROOT / 'acquisition/self_collected_candidates.csv')


def dhash(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unreadable image: {path}')
    gray = cv2.cvtColor(cv2.resize(image, (9, 8)), cv2.COLOR_BGR2GRAY)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def main() -> None:
    reviews = read_reviews()
    rows = []
    for path in CANDIDATES:
        if path.exists():
            with path.open(encoding='utf-8', newline='') as handle:
                rows.extend(csv.DictReader(handle))
    project = list(Path('data/processed').glob('*/images/*.jpg'))
    project_hashes = {hashlib.sha256(path.read_bytes()).hexdigest(): str(path) for path in project}
    project_dhashes = [(str(path), dhash(path)) for path in project]
    hashes, ids, scenes, objects = defaultdict(list), Counter(), defaultdict(set), defaultdict(set)
    proposed_sources = defaultdict(set)
    reviewed_scenes, reviewed_objects, reviewed_sources = (defaultdict(set) for _ in range(3))
    image_fingerprints = []
    exact_project, near_project, near_candidates, unreadable = [], [], [], []
    for row in rows:
        path = ROOT / row['image_path']
        ids[row['image_id']] += 1
        scenes[row['scene_id']].add(row['proposed_split'])
        objects[row['object_id']].add(row['proposed_split'])
        if row.get('source_group_id'):
            proposed_sources[row['source_group_id']].add(row['proposed_split'])
        review = reviews.get(row['image_id'], {})
        if review.get('status') == 'accepted':
            for field, groups in (('scene_id', reviewed_scenes),
                                  ('object_id', reviewed_objects),
                                  ('source_group_id', reviewed_sources)):
                if review.get(field):
                    groups[review[field]].add(row['proposed_split'])
        if not path.exists():
            unreadable.append(row['image_id'])
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[digest].append(row['image_id'])
        if digest != row['sha256']:
            unreadable.append(f"{row['image_id']}: manifest hash mismatch")
        if digest in project_hashes:
            exact_project.append({'candidate': row['image_id'], 'smartdoc': project_hashes[digest]})
        try:
            fingerprint = dhash(path)
        except ValueError:
            unreadable.append(row['image_id'])
            continue
        for previous_id, previous_hash in image_fingerprints:
            distance = int(np.count_nonzero(fingerprint != previous_hash))
            if distance <= 3:
                near_candidates.append({'a': row['image_id'], 'b': previous_id, 'distance': distance})
        for project_id, project_hash in project_dhashes:
            distance = int(np.count_nonzero(fingerprint != project_hash))
            if distance <= 3:
                near_project.append({'candidate': row['image_id'], 'smartdoc': project_id,
                                     'distance': distance})
        image_fingerprints.append((row['image_id'], fingerprint))
    report = {'candidate_count': len(rows), 'smartdoc_comparison_count': len(project),
              'source_counts': dict(Counter(row['source'] for row in rows)),
              'split_counts': dict(Counter(row['proposed_split'] for row in rows)),
              'human_verified_count': sum(reviews.get(row['image_id'], {}).get('status') == 'accepted'
                                          for row in rows),
              'human_excluded_count': sum(reviews.get(row['image_id'], {}).get('status') == 'excluded'
                                          for row in rows),
              'unreadable_or_hash_mismatch': unreadable,
              'duplicate_image_ids': [key for key, count in ids.items() if count > 1],
              'exact_duplicate_groups': [members for members in hashes.values() if len(members) > 1],
              'exact_smartdoc_overlap': exact_project,
              'near_duplicate_candidate_pairs': near_candidates,
              'near_smartdoc_pairs': near_project,
              'scene_id_cross_split_conflicts': {key: sorted(splits) for key, splits in scenes.items()
                                                 if key and len(splits) > 1},
              'object_id_cross_split_conflicts': {key: sorted(splits) for key, splits in objects.items()
                                                  if key and len(splits) > 1},
              'proposed_source_group_cross_split_conflicts': {
                  key: sorted(splits) for key, splits in proposed_sources.items() if len(splits) > 1},
              'reviewed_scene_cross_split_conflicts': {
                  key: sorted(splits) for key, splits in reviewed_scenes.items() if len(splits) > 1},
              'reviewed_object_cross_split_conflicts': {
                  key: sorted(splits) for key, splits in reviewed_objects.items() if len(splits) > 1},
              'reviewed_source_group_cross_split_conflicts': {
                  key: sorted(splits) for key, splits in reviewed_sources.items() if len(splits) > 1},
              'physical_identity_review_pending': sum(
                  reviews.get(row['image_id'], {}).get('status') not in {'accepted', 'excluded'}
                  for row in rows),
              'method_note': '64-bit dHash Hamming<=3 is a warning, not proof of identity.'}
    output = ROOT / 'acquisition/candidate_integrity_report.json'
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: len(value) if isinstance(value, list) else value
                      for key, value in report.items()}, indent=2))


if __name__ == '__main__':
    main()
