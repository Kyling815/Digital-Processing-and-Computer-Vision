"""Select and download Open Images negatives without using scanner predictions.

Candidates remain unverified until a person checks the whole image for paper.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests


ROOT = Path('external')
CACHE = ROOT / 'acquisition' / 'cache'
BASE = 'https://storage.googleapis.com/openimages'
META_URLS = {
    'validation_boxes': f'{BASE}/v5/validation-annotations-bbox.csv',
    'test_boxes': f'{BASE}/v5/test-annotations-bbox.csv',
    'validation_images': f'{BASE}/2018_04/validation/validation-images-with-rotation.csv',
    'test_images': f'{BASE}/2018_04/test/test-images-with-rotation.csv',
}
# Predeclared visual conditions; Open Images boxes only nominate candidates.
CATEGORIES = {
    'screen': {'/m/02522', '/m/0bh9flk', '/m/07c52'},
    'packaging_box': {'/m/025dyy'},
    'framed_rectangle': {'/m/06z37_'},
    'wall_sign': {'/m/01knjb', '/m/01n5jq', '/m/02pv19', '/m/01mqdt'},
    'table_surface': {'/m/04bcr3', '/m/078n6m'},
}
COUNTS = {'negative_development': 6, 'negative_validation': 4, 'external_test': 2}
PRIMARY = {'negative_development': 5, 'negative_validation': 3, 'external_test': 2}
FIELDS = ('image_id', 'image_path', 'proposed_split', 'candidate_role', 'proposed_label',
          'source', 'source_subset', 'source_image_id', 'category', 'scene_id', 'object_id',
          'source_group_id',
          'license_url', 'original_landing_url', 'author_profile_url', 'original_title',
          'sha256', 'width', 'height', 'download_url', 'source_file_id',
          'annotation_verified', 'verified_english',
          'corners', 'reviewer', 'reviewed_at', 'review_note')


def download_metadata(name: str) -> Path:
    path = CACHE / f'{name}.csv'
    if path.exists() and path.stat().st_size > 1000:
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.part')
    with requests.get(META_URLS[name], stream=True, timeout=60) as response:
        response.raise_for_status()
        with temporary.open('wb') as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temporary.replace(path)
    return path


def eligible_ids(path: Path) -> dict[str, set[str]]:
    results = defaultdict(set)
    mid_category = {mid: category for category, mids in CATEGORIES.items() for mid in mids}
    with path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            category = mid_category.get(row['LabelName'])
            if category is None or row['IsOccluded'] != '0' or row['IsTruncated'] != '0':
                continue
            area = (float(row['XMax']) - float(row['XMin'])) * (float(row['YMax']) - float(row['YMin']))
            if 0.05 <= area <= 0.9:
                results[category].add(row['ImageID'])
    return results


def metadata_rows(path: Path, ids: set[str]) -> dict[str, dict]:
    selected = {}
    with path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['ImageID'] in ids:
                selected[row['ImageID']] = row
    return selected


def rank(category: str, image_id: str) -> str:
    return hashlib.sha256(f'co3057-external-v1:{category}:{image_id}'.encode()).hexdigest()


def choose(eligible: dict[str, set[str]], metadata: dict[str, dict], split: str,
           used_ids: set[str], used_authors: set[str]) -> list[dict]:
    chosen = []
    for category in CATEGORIES:
        count = 0
        for image_id in sorted(eligible[category], key=lambda x: rank(category, x)):
            info = metadata.get(image_id)
            if not info or not info['License'].startswith('https://creativecommons.org/licenses/'):
                continue
            author = info['AuthorProfileURL'].strip() or info['OriginalLandingURL'].strip()
            if not author or image_id in used_ids or author in used_authors:
                continue
            used_ids.add(image_id)
            used_authors.add(author)
            chosen.append({'source_image_id': image_id, 'source_subset': info['Subset'],
                           'category': category, 'proposed_split': split,
                           'candidate_role': 'primary' if count < PRIMARY[split] else 'reserve',
                           'license_url': info['License'],
                           'original_landing_url': info['OriginalLandingURL'],
                           'author_profile_url': info['AuthorProfileURL'],
                           'original_title': info['Title']})
            count += 1
            if count == COUNTS[split]:
                break
    return chosen


def download_image(row: dict) -> dict:
    image_id = row['source_image_id']
    subset = row['source_subset']
    path = ROOT / 'images' / 'openimages' / subset / f'{image_id}.jpg'
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://open-images-dataset.s3.amazonaws.com/{subset}/{image_id}.jpg'
    if not path.exists():
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=45)
                response.raise_for_status()
                path.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 2:
                    return {'source_image_id': image_id, 'error': f'download failed: {url}'}
                time.sleep(1 + attempt)
    raw = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {'source_image_id': image_id, 'error': 'unreadable image'}
    result = dict(row)
    result.update({'image_id': f'oi_{subset}_{image_id}',
                   'image_path': str(path.relative_to(ROOT)).replace('\\', '/'),
                   'proposed_label': 'non_document', 'source': 'Open Images V7',
                   'scene_id': f'oi_{image_id}', 'object_id': f'oi_{image_id}',
                   'source_group_id': row['author_profile_url'],
                   'sha256': hashlib.sha256(raw).hexdigest(),
                   'width': image.shape[1], 'height': image.shape[0],
                   'download_url': url, 'source_file_id': f'{subset}/{image_id}',
                   'annotation_verified': '0', 'verified_english': '0',
                   'corners': '', 'reviewer': '', 'reviewed_at': '', 'review_note': ''})
    return result


def integrity(rows: list[dict]) -> dict:
    project = {hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path('data/processed').glob('*/images/*.jpg')}
    hashes = Counter(row['sha256'] for row in rows)
    author_splits = defaultdict(set)
    for row in rows:
        author_splits[row['author_profile_url']].add(row['proposed_split'])
    near = []
    fingerprints = []
    for row in rows:
        image = cv2.imdecode(np.fromfile(str(ROOT / row['image_path']), np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(cv2.resize(image, (9, 8)), cv2.COLOR_BGR2GRAY)
        dhash = (gray[:, 1:] > gray[:, :-1]).flatten()
        for other_id, other_hash in fingerprints:
            distance = int(np.count_nonzero(dhash != other_hash))
            if distance <= 3:
                near.append({'a': row['image_id'], 'b': other_id, 'hamming_distance': distance})
        fingerprints.append((row['image_id'], dhash))
    return {'unreadable_count': 0,
            'exact_duplicate_hashes': [h for h, n in hashes.items() if n > 1],
            'exact_smartdoc_overlap_count': sum(row['sha256'] in project for row in rows),
            'author_cross_split_conflicts': {a: sorted(s) for a, s in author_splits.items() if len(s) > 1},
            'near_duplicate_pairs_to_review': near,
            'manual_label_verification_pending': len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    paths = {name: download_metadata(name) for name in META_URLS}
    eligible = {subset: eligible_ids(paths[f'{subset}_boxes']) for subset in ('validation', 'test')}
    metadata = {subset: metadata_rows(paths[f'{subset}_images'],
                                      set().union(*eligible[subset].values()))
                for subset in ('validation', 'test')}
    used_ids, used_authors = set(), set()
    selected = []
    for split in COUNTS:
        subset = 'test' if split == 'external_test' else 'validation'
        selected.extend(choose(eligible[subset], metadata[subset], split, used_ids, used_authors))
    if args.metadata_only:
        print(json.dumps({'selected': len(selected), 'by_split_category': dict(Counter(
            f"{r['proposed_split']}:{r['category']}" for r in selected))}, indent=2))
        return
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(download_image, selected))
    rows = [r for r in results if 'error' not in r]
    failures = [r for r in results if 'error' in r]
    output = ROOT / 'acquisition' / 'openimages_candidates.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {'source': 'Open Images V7 official metadata and CVDF public S3 image bucket',
              'selection_policy': 'fixed five visual conditions; deterministic SHA256 ordering; no scanner predictions',
              'candidate_count': len(rows), 'download_failures': failures,
              'primary_count_by_split': dict(Counter(r['proposed_split'] for r in rows
                                                     if r['candidate_role'] == 'primary')),
              'reserve_count_by_split': dict(Counter(r['proposed_split'] for r in rows
                                                     if r['candidate_role'] == 'reserve')),
              'count_by_category': dict(Counter(r['category'] for r in rows)),
              'metadata_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for name, path in paths.items()},
              'metadata_urls': META_URLS,
              'integrity': integrity(rows),
              'negative_labels_verified': 0,
              'warning': 'Open Images object boxes do not establish absence of a physical paper document.'}
    path = ROOT / 'acquisition' / 'provenance_integrity.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
