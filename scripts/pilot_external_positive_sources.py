"""Small, read-only eligibility pilots; never promotes images to benchmark manifests."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import requests


PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / 'external/images/pilots'
REPORT = PROJECT / 'external/acquisition/positive_source_pilot.json'
DOCSCANNER = 'https://huggingface.co/datasets/Prj2-DocScanner/DocScanner/resolve/main/'
MAPO_ROWS = ('https://datasets-server.huggingface.co/rows?dataset=mapo80/DocCornerDataset'
             '&config=default&split=test_reviewed&offset=0&length=30')


def fetch(session: requests.Session, url: str) -> bytes:
    last_error = None
    for attempt in range(4):
        try:
            response = session.get(url, timeout=45)
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(attempt + 1)
    raise RuntimeError(f'Pilot download failed: {url}: {last_error}')


def image_info(raw: bytes, corners: list[list[float]] | None) -> dict:
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {'decoded': False}
    height, width = image.shape[:2]
    info = {'decoded': True, 'width': width, 'height': height,
            'sha256': hashlib.sha256(raw).hexdigest()}
    if corners is not None:
        points = np.asarray(corners, dtype=np.float32)
        info['corner_shape_valid'] = bool(points.shape == (4, 2))
        if points.shape == (4, 2):
            info['corners_in_bounds'] = bool(
                np.all(points[:, 0] >= 0) and np.all(points[:, 0] < width) and
                np.all(points[:, 1] >= 0) and np.all(points[:, 1] < height))
            info['corners_convex'] = bool(cv2.isContourConvex(points))
    return info


def known_hashes() -> set[str]:
    hashes = {hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (PROJECT / 'data/processed').glob('*/images/*.jpg')}
    for name in ('mendeley_candidates.csv', 'openimages_candidates.csv'):
        path = PROJECT / 'external/acquisition' / name
        if path.exists():
            import csv
            with path.open(encoding='utf-8', newline='') as handle:
                hashes.update(row['sha256'] for row in csv.DictReader(handle))
    return hashes


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    known = known_hashes()
    metadata = [json.loads(line) for line in fetch(session, DOCSCANNER + 'test/metadata.jsonl').splitlines()]
    # One S1 view per physical document, up to eight groups, selected before image inspection.
    doc_rows = [row for row in metadata if row['level'] == 'S1'][:8]
    doc_results = []
    for row in doc_rows:
        url = DOCSCANNER + 'test/' + row['file_name']
        raw = fetch(session, url)
        path = OUT / 'docscanner' / row['file_name']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        info = image_info(raw, row['corners'])
        info.update({'source_file': row['file_name'], 'document_group': row['doc'],
                     'category': row['category'], 'url': url,
                     'known_exact_overlap': info.get('sha256') in known,
                     'human_verified': False, 'language_verified': False,
                     'planarity_verified': False})
        doc_results.append(info)

    mapo_response = session.get(MAPO_ROWS, timeout=45)
    mapo_results = []
    if mapo_response.ok:
        for item in mapo_response.json()['rows']:
            row = item['row']
            name = row['filename']
            if row['is_negative'] or name.startswith(('smartdoc_', 'synth', 'midv', 'card_', 'id_')):
                continue
            if len(mapo_results) >= 5:
                break
            url = row['image']['src']
            raw = fetch(session, url)
            path = OUT / 'doccorner' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                info = {'decoded': False}
            else:
                h, w = decoded.shape[:2]
                corners = [[row[f'corner_{key}_x'] * w, row[f'corner_{key}_y'] * h]
                           for key in ('tl', 'tr', 'br', 'bl')]
                info = image_info(raw, corners)
                info['corners_px'] = corners
            info.update({'filename': name, 'row_index': item['row_idx'],
                         'asset_url': url.split('?')[0],
                         'known_exact_overlap': info.get('sha256') in known,
                         'source_license_verified': False,
                         'human_verified': False, 'language_verified': False,
                         'planarity_verified': False})
            mapo_results.append(info)
    report = {
        'purpose': 'Source eligibility pilots only; no manifest or review-ledger promotion',
        'docscanner': {'dataset_url': DOCSCANNER.split('/resolve/')[0],
                       'declared_license': 'CC BY-NC 4.0', 'rows': doc_results},
        'doccorner': {'dataset_url': 'https://huggingface.co/datasets/mapo80/DocCornerDataset',
                      'declared_license': 'other; original-source licenses vary',
                      'rows': mapo_results,
                      'server_status': mapo_response.status_code},
        'docunet': {'dataset_url': 'https://www3.cs.stonybrook.edu/~cvl/docunet.html',
                    'pilot_downloaded': 0,
                    'reason': 'Original-photo bundle is 328 MB, license unclear, and main task excludes folded/curved pages'},
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'docscanner_downloaded': len(doc_results),
                      'doccorner_downloaded': len(mapo_results),
                      'docunet_downloaded': 0}, indent=2))


if __name__ == '__main__':
    main()
