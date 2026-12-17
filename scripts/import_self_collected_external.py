"""Import user-supplied photos as unverified external candidates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.acquire_openimages_external import FIELDS
from scripts.external_review_store import NEGATIVE_CATEGORIES, POSITIVE_CATEGORIES, read_reviews


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', required=True, type=Path)
    parser.add_argument('--sheet', required=True, type=Path,
                        help='CSV with filename,proposed_split,proposed_label,category,scene_id,object_id,source_group_id')
    args = parser.parse_args()
    with args.sheet.open(encoding='utf-8', newline='') as handle:
        entries = list(csv.DictReader(handle))
    required = {'filename', 'proposed_split', 'proposed_label', 'category', 'scene_id', 'object_id',
                'source_group_id'}
    if not entries or not required.issubset(entries[0]):
        raise SystemExit('Import sheet missing rows or required columns')
    output = Path('external/acquisition/self_collected_candidates.csv')
    if output.exists():
        with output.open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = []
    group_splits = {'scene_id': {}, 'object_id': {}, 'source_group_id': {}}
    digests = {row['sha256'] for row in rows}
    for row in rows:
        for field, seen in group_splits.items():
            seen[row[field]] = row['proposed_split']
    project_hashes = {hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in Path('data/processed').glob('*/images/*.jpg')}
    public_hashes = set()
    reviewed = read_reviews()
    for source_name in ('openimages_candidates.csv', 'mendeley_candidates.csv'):
        candidate_path = Path('external/acquisition') / source_name
        if candidate_path.exists():
            with candidate_path.open(encoding='utf-8', newline='') as handle:
                for row in csv.DictReader(handle):
                    public_hashes.add(row['sha256'])
                    review = reviewed.get(row['image_id'], {})
                    if review.get('status') != 'accepted':
                        continue
                    for field, seen in group_splits.items():
                        value = review.get(field, '').strip()
                        if value:
                            seen[value] = row['proposed_split']
    pending_copies = []
    for entry in entries:
        filename = Path(entry['filename'])
        if filename.name != str(filename) or filename.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            raise ValueError(f"Unsafe or unsupported filename: {entry['filename']}")
        source = args.source_dir / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        split = entry['proposed_split']
        label = entry['proposed_label']
        if split not in {'negative_development', 'negative_validation', 'external_test'}:
            raise ValueError(f'Invalid split: {split}')
        if label not in {'document', 'non_document'}:
            raise ValueError(f'Invalid proposed label: {label}')
        if label == 'document' and split != 'external_test':
            raise ValueError('Self-collected positives belong only to external_test')
        allowed = POSITIVE_CATEGORIES if label == 'document' else NEGATIVE_CATEGORIES
        if entry['category'] not in allowed:
            raise ValueError(f"Condition category must be one of {allowed}")
        for field, seen in group_splits.items():
            value = entry[field].strip()
            if not value:
                raise ValueError(f'{field} is required')
            if value in seen and seen[value] != split:
                raise ValueError(f'{field} {value} overlaps splits {seen[value]} and {split}')
            seen[value] = split
        raw = source.read_bytes()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Unreadable photo: {source}')
        digest = hashlib.sha256(raw).hexdigest()
        if digest in digests or digest in project_hashes or digest in public_hashes:
            raise ValueError(f'Duplicate photo or SmartDoc/public source overlap: {filename}')
        digests.add(digest)
        destination = Path('external/images/self_collected') / f'{digest[:16]}{filename.suffix.lower()}'
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Hash conflict at {destination}')
        pending_copies.append((source, destination))
        rows.append({'image_id': f'self_{digest[:16]}',
                     'image_path': str(destination.relative_to('external')).replace('\\', '/'),
                     'proposed_split': split, 'candidate_role': 'primary',
                     'proposed_label': label, 'source': 'self_collected',
                     'source_subset': 'user_import', 'source_image_id': filename.name,
                     'category': entry['category'], 'scene_id': entry['scene_id'],
                     'object_id': entry['object_id'],
                     'source_group_id': entry['source_group_id'],
                     'license_url': 'creator_owned_pending_confirmation',
                     'original_landing_url': '', 'author_profile_url': '',
                     'original_title': filename.name, 'sha256': digest,
                     'width': image.shape[1], 'height': image.shape[0],
                     'download_url': '', 'source_file_id': filename.name,
                     'annotation_verified': '0', 'verified_english': '0',
                     'corners': '', 'reviewer': '', 'reviewed_at': '', 'review_note': ''})
    counts = Counter((r['proposed_split'], r['proposed_label']) for r in rows)
    targets = {('external_test', 'document'): 10,
               ('negative_development', 'non_document'): 5,
               ('negative_validation', 'non_document'): 5,
               ('external_test', 'non_document'): 5}
    if any(counts[key] > target for key, target in targets.items()):
        raise ValueError('Import exceeds the predefined self-collected split quota')
    for source, destination in pending_copies:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {'imported_images': len(rows),
              'counts': {f'{split}:{label}': n for (split, label), n in counts.items()},
              'missing_to_plan': {
                  'external_test:document': max(0, 10 - counts['external_test', 'document']),
                  'negative_development:non_document': max(0, 5 - counts['negative_development', 'non_document']),
                  'negative_validation:non_document': max(0, 5 - counts['negative_validation', 'non_document']),
                  'external_test:non_document': max(0, 5 - counts['external_test', 'non_document'])},
              'human_verified_count': sum(
                  reviewed.get(row['image_id'], {}).get('status') == 'accepted' for row in rows)}
    (output.parent / 'self_collected_import_report.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
