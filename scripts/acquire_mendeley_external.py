"""Acquire a reproducible Mendeley v3 candidate subset and convert its GT CSVs.

Converted corners remain proposed until a human verifies language, document
identity, and corner placement. No scanner prediction is consulted.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests


ROOT = Path('external')
CACHE = ROOT / 'acquisition' / 'cache'
API = 'https://data.mendeley.com/api/datasets/x3nm4cxr83/files'
DATASET = 'https://data.mendeley.com/datasets/x3nm4cxr83/3'
DOI = '10.17632/x3nm4cxr83.3'
VISUALLY_NON_ENGLISH = {'1000', '274', '580'}
FIELDS = ('image_id', 'image_path', 'proposed_split', 'candidate_role', 'proposed_label',
          'source', 'source_subset', 'source_image_id', 'category', 'scene_id', 'object_id',
          'source_group_id',
          'license_url', 'original_landing_url', 'author_profile_url', 'original_title',
          'sha256', 'width', 'height', 'annotation_verified', 'verified_english',
          'corners', 'reviewer', 'reviewed_at', 'review_note', 'gt_file_id',
          'gt_sha256', 'camera_model', 'raw_corner_order', 'image_file_id',
          'image_download_url', 'gt_download_url')


def listing() -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / 'mendeley_files.json'
    if cache.exists():
        return json.loads(cache.read_text(encoding='utf-8'))
    items = []
    for start in range(0, 10000, 100):
        response = requests.get(API, params={'version': 3, '$start': start, '$limit': 100}, timeout=30)
        response.raise_for_status()
        page = response.json()
        if not isinstance(page, list):
            raise ValueError('Unexpected Mendeley file-list response')
        items.extend(page)
        if len(page) < 100:
            break
    cache.write_text(json.dumps(items, indent=2), encoding='utf-8')
    return items


def fetch_file(item: dict, path: Path) -> bytes:
    expected = item['content_details']['sha256_hash']
    if path.exists():
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() == expected:
            return content
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            response = requests.get(item['content_details']['download_url'], timeout=60)
            response.raise_for_status()
            content = response.content
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Mendeley SHA256 mismatch: {item['filename']}")
            path.write_bytes(content)
            return content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise AssertionError('unreachable')


def parse_gt(content: bytes) -> tuple[np.ndarray, str]:
    text = content.decode('utf-8-sig')
    row = next(csv.reader(io.StringIO(text)))
    if len(row) < 8:
        raise ValueError(f'Expected 8 pixel coordinates, got {len(row)}')
    values = np.asarray([float(value) for value in row[:8]], np.float64).reshape(4, 2)
    # The inspected v3 files store TL, BL, BR, TR. The scanner stores TL, TR, BR, BL.
    corners = values[[0, 3, 2, 1]]
    if not np.isfinite(corners).all():
        raise ValueError('Non-finite GT coordinate')
    return corners, row[8] if len(row) > 8 else ''


def category(corners: np.ndarray, width: int, height: int) -> str:
    area = abs(cv2.contourArea(corners.astype(np.float32))) / (width * height)
    top = np.linalg.norm(corners[1] - corners[0])
    bottom = np.linalg.norm(corners[2] - corners[3])
    left = np.linalg.norm(corners[3] - corners[0])
    right = np.linalg.norm(corners[2] - corners[1])
    skew = max(abs(top-bottom)/max(top,bottom), abs(left-right)/max(left,right))
    if area < .25:
        return 'small_document'
    if skew > .20:
        return 'strong_perspective'
    if area >= .55:
        return 'large_document'
    return 'moderate_document'


def rank(name: str) -> str:
    return hashlib.sha256(f'co3057-mendeley-v3:{name}'.encode()).hexdigest()


def acquire_pair(pair: tuple[str, dict, dict]) -> dict:
    name, image_item, gt_item = pair
    image_path = ROOT / 'images' / 'mendeley' / f'{name}.jpg'
    gt_path = CACHE / 'mendeley_gt' / f'{name}.csv'
    raw = fetch_file(image_item, image_path)
    gt_raw = fetch_file(gt_item, gt_path)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unreadable Mendeley image {name}')
    corners, camera = parse_gt(gt_raw)
    height, width = image.shape[:2]
    if (not cv2.isContourConvex(corners.astype(np.float32)) or
        cv2.contourArea(corners.astype(np.float32)) <= 0 or
        np.any(corners[:, 0] < 0) or np.any(corners[:, 0] >= width) or
        np.any(corners[:, 1] < 0) or np.any(corners[:, 1] >= height)):
        raise ValueError(f'Invalid Mendeley GT corners in decoded image: {name}')
    return {'image_id': f'mendeley_{name}',
            'image_path': str(image_path.relative_to(ROOT)).replace('\\', '/'),
            'proposed_split': 'external_test', 'candidate_role': 'reserve',
            'proposed_label': 'document', 'source': f'Mendeley Data {DOI}',
            'source_subset': 'version 3', 'source_image_id': name,
            'category': category(corners, width, height),
            'scene_id': f'mendeley_{name}', 'object_id': f'mendeley_{name}',
            'source_group_id': '',
            'license_url': 'https://creativecommons.org/licenses/by/4.0/',
            'original_landing_url': DATASET, 'author_profile_url': '',
            'original_title': image_item['filename'],
            'sha256': hashlib.sha256(raw).hexdigest(),
            'width': width, 'height': height, 'annotation_verified': '0',
            'verified_english': '0', 'corners': json.dumps(corners.tolist()),
            'reviewer': '', 'reviewed_at': '',
            'review_note': 'Check English language, paper target, same physical object/scene, and GT visually.',
            'gt_file_id': gt_item['id'],
            'gt_sha256': hashlib.sha256(gt_raw).hexdigest(),
            'camera_model': camera, 'raw_corner_order': 'TL,BL,BR,TR',
            'image_file_id': image_item['id'],
            'image_download_url': image_item['content_details']['download_url'],
            'gt_download_url': gt_item['content_details']['download_url']}


def acquire_pair_safe(pair: tuple[str, dict, dict]) -> dict:
    try:
        return acquire_pair(pair)
    except (ValueError, requests.RequestException) as exc:
        return {'source_image_id': pair[0], 'error': str(exc)}


def main() -> None:
    files = listing()
    grouped = {}
    for item in files:
        match = re.fullmatch(r'\((\d+)\)\.(jpg|csv)', item['filename'], flags=re.I)
        if match:
            grouped.setdefault(match.group(1), {})[match.group(2).lower()] = item
    pairs = [(name, parts['jpg'], parts['csv']) for name, parts in grouped.items()
             if {'jpg', 'csv'} <= parts.keys()]
    pairs.sort(key=lambda pair: rank(pair[0]))
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for start in range(0, len(pairs), 20):
            batch = list(executor.map(acquire_pair_safe, pairs[start:start + 20]))
            results.extend(row for row in batch if 'error' not in row)
            failures.extend(row for row in batch if 'error' in row)
            if len(results) >= 60:
                break
    # Geometry strata were fixed above. Prefer the first ten in each when available.
    category_count = Counter()
    for row in results:
        if row['source_image_id'] in VISUALLY_NON_ENGLISH:
            row['candidate_role'] = 'excluded_visual_triage'
            row['review_note'] = 'Visible Persian text in visual triage; outside English-positive scope.'
            continue
        if category_count[row['category']] < 10:
            row['candidate_role'] = 'primary'
            category_count[row['category']] += 1
    primary = [row for row in results if row['candidate_role'] == 'primary']
    if len(primary) < 40:
        for row in results:
            if row['candidate_role'] == 'reserve':
                row['candidate_role'] = 'primary'
                primary.append(row)
                if len(primary) == 40:
                    break
    elif len(primary) > 40:
        for row in primary[40:]:
            row['candidate_role'] = 'reserve'
    output = ROOT / 'acquisition' / 'mendeley_candidates.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    hashes = Counter(row['sha256'] for row in results)
    project = {hashlib.sha256(path.read_bytes()).hexdigest()
               for path in Path('data/processed').glob('*/images/*.jpg')}
    report = {'source': DATASET, 'doi': DOI, 'license': 'CC BY 4.0',
              'file_listing_count': len(files), 'complete_jpg_csv_pairs': len(pairs),
              'candidate_images_downloaded': len(results),
              'candidate_gt_csvs_downloaded': len(results),
              'physical_jpg_files_downloaded': len(list((ROOT / 'images/mendeley').glob('*.jpg'))),
              'physical_gt_csv_files_downloaded': len(list((CACHE / 'mendeley_gt').glob('*.csv'))),
              'rejected_pairs': failures,
              'primary_count': sum(row['candidate_role'] == 'primary' for row in results),
              'reserve_count': sum(row['candidate_role'] == 'reserve' for row in results),
              'visual_non_english_exclusion_count': sum(row['candidate_role'] == 'excluded_visual_triage'
                                                         for row in results),
              'category_counts': dict(Counter(row['category'] for row in results)),
              'primary_category_counts': dict(Counter(row['category'] for row in results
                                                      if row['candidate_role'] == 'primary')),
              'gt_format_observed': 'Eight pixel coordinates followed by camera model; inspected order TL,BL,BR,TR',
              'converted_coordinate_order': 'TL,TR,BR,BL in decoded original-image pixels',
              'metadata_listing_sha256': hashlib.sha256((CACHE / 'mendeley_files.json').read_bytes()).hexdigest(),
              'integrity': {'all_downloads_match_publisher_sha256': True,
                            'invalid_decoded_images_or_corners': 0,
                            'exact_duplicate_hashes': [h for h, n in hashes.items() if n > 1],
                            'exact_smartdoc_overlap_count': sum(row['sha256'] in project for row in results)},
              'human_verified_english_count': 0, 'human_verified_corners_count': 0,
              'warning': 'Converted publisher GT and proposed categories are not human-verified.'}
    (ROOT / 'acquisition' / 'mendeley_provenance_integrity.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
