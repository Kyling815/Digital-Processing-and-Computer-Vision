"""Attach explicit AI visual notes and perceptual-overlap flags to pilot report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'external/acquisition/positive_source_pilot.json'
DOC_NOTES = {
    'D02': ('reject', 'Handwritten text is predominantly Vietnamese.'),
    'D07': ('reject', 'Handwritten text is predominantly Vietnamese.'),
    'D10': ('uncertain', 'Mixed handwritten Vietnamese and English; English scope needs adjudication.'),
    'D35': ('reject', 'Printed A4 text is Vietnamese.'),
    'D37': ('reject', 'Printed A4 text is Vietnamese.'),
    'D38': ('reject', 'Printed A4 text is Vietnamese.'),
    'D17': ('possible', 'English receipt on apparently flat paper; manually check content and corners.'),
    'D18': ('possible', 'English receipt on apparently flat paper; manually check content and corners.'),
}
MAPO_NOTES = {
    0: ('reject', 'Open book spread; not a single planar paper sheet.'),
    1: ('reject', 'Physical identity card; wrong target object.'),
    2: ('reject', 'Open book spread; not a single planar paper sheet.'),
    4: ('reject', 'Physical identity card; wrong target object.'),
    5: ('reject', 'Chinese book page; not an English planar paper sample.'),
}


def dhash(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    gray = cv2.cvtColor(cv2.resize(image, (9, 8)), cv2.COLOR_BGR2GRAY)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def main() -> None:
    report = json.loads(REPORT.read_text(encoding='utf-8'))
    known_paths = list((ROOT / 'data/processed').glob('*/images/*.jpg'))
    for name in ('mendeley_candidates.csv', 'openimages_candidates.csv'):
        path = ROOT / 'external/acquisition' / name
        with path.open(encoding='utf-8', newline='') as handle:
            known_paths.extend(ROOT / 'external' / row['image_path'] for row in csv.DictReader(handle))
    known = [(str(p.relative_to(ROOT)), h) for p in known_paths if (h := dhash(p)) is not None]
    for row in report['docscanner']['rows']:
        status, reason = DOC_NOTES[row['document_group']]
        path = ROOT / 'external/images/pilots/docscanner' / row['source_file']
        row.update({'ai_eligibility': status, 'ai_visual_observation': reason,
                    'inspection_method': 'AI opened individual downloaded original JPEG',
                    'annotation_status': 'machine geometry only; human corner check pending'})
        row['near_known_dhash_le3'] = nearest(dhash(path), known)
    for row in report['doccorner']['rows']:
        status, reason = MAPO_NOTES[row['row_index']]
        path = ROOT / 'external/images/pilots/doccorner' / row['filename']
        row.update({'ai_eligibility': status, 'ai_visual_observation': reason,
                    'inspection_method': 'AI opened individual downloaded dataset-server image asset',
                    'annotation_status': 'machine geometry only; human corner check pending'})
        row['near_known_dhash_le3'] = nearest(dhash(path), known)
    report['doccorner']['resolution_note'] = (
        'Widths and heights are those of full dataset-server assets; original source-photo '
        'resolution has not been established.')
    report['doccorner']['provenance_note'] = (
        'Mixed underlying sources and licenses; no pilot row may enter the independent '
        'benchmark without tracing its original source and ruling out SmartDoc lineage.')
    report['docscanner']['group_note'] = 'One S1 view per distinct physical document in this pilot.'
    report['all_human_verified'] = 0
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'docscanner_possible': sum(r['ai_eligibility'] == 'possible' for r in report['docscanner']['rows']),
                      'doccorner_possible': sum(r['ai_eligibility'] == 'possible' for r in report['doccorner']['rows']),
                      'near_overlap_flags': sum(bool(r['near_known_dhash_le3']) for source in ('docscanner', 'doccorner')
                                                for r in report[source]['rows'])}))


def nearest(fingerprint: np.ndarray | None, known: list[tuple[str, np.ndarray]]) -> list[dict]:
    if fingerprint is None:
        return []
    matches = []
    for name, other in known:
        distance = int(np.count_nonzero(fingerprint != other))
        if distance <= 3:
            matches.append({'path': name, 'hamming_distance': distance})
    return matches


if __name__ == '__main__':
    main()
