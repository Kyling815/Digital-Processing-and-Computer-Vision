"""Append one bounded, deterministic reserve batch without touching reviews."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acquire_mendeley_external import (CACHE, FIELDS, ROOT, VISUALLY_NON_ENGLISH,
                                       acquire_pair_safe, listing, rank)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 20:
        raise ValueError('Batch size must be 1–20 images')
    path = ROOT / 'acquisition/mendeley_candidates.csv'
    with path.open(encoding='utf-8', newline='') as handle:
        existing = list(csv.DictReader(handle))
    known = {row['source_image_id'] for row in existing}
    attempted = {p.stem for p in (ROOT / 'images/mendeley').glob('*.jpg')}
    grouped = {}
    for item in listing():
        match = re.fullmatch(r'\((\d+)\)\.(jpg|csv)', item['filename'], flags=re.I)
        if match:
            grouped.setdefault(match.group(1), {})[match.group(2).lower()] = item
    pairs = [(name, parts['jpg'], parts['csv']) for name, parts in grouped.items()
             if {'jpg', 'csv'} <= parts.keys() and name not in attempted]
    pairs.sort(key=lambda pair: rank(pair[0]))
    batch = pairs[:args.batch_size]
    with ThreadPoolExecutor(max_workers=6) as executor:
        outcomes = list(executor.map(acquire_pair_safe, batch))
    added, failures = [], []
    for row in outcomes:
        if 'error' in row:
            failures.append(row)
            continue
        if row['source_image_id'] in known:
            continue
        if row['source_image_id'] in VISUALLY_NON_ENGLISH:
            row['candidate_role'] = 'excluded_visual_triage'
        else:
            row['candidate_role'] = 'reserve'
        added.append(row)
    with path.open('a', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writerows(added)
    report_path = ROOT / 'acquisition/mendeley_provenance_integrity.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    report.setdefault('supplemental_batches', []).append({
        'requested': args.batch_size, 'attempted': len(batch),
        'valid_added': len(added), 'rejected_pairs': failures,
        'category_counts_added': dict(Counter(row['category'] for row in added))})
    report['candidate_images_downloaded'] = len(existing) + len(added)
    report['candidate_gt_csvs_downloaded'] = len(existing) + len(added)
    report['physical_jpg_files_downloaded'] = len(list((ROOT / 'images/mendeley').glob('*.jpg')))
    report['physical_gt_csv_files_downloaded'] = len(list((CACHE / 'mendeley_gt').glob('*.csv')))
    report['reserve_count'] += sum(row['candidate_role'] == 'reserve' for row in added)
    report['visual_non_english_exclusion_count'] += sum(
        row['candidate_role'] == 'excluded_visual_triage' for row in added)
    counts = Counter(row['category'] for row in existing + added)
    report['category_counts'] = dict(counts)
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['supplemental_batches'][-1], indent=2))


if __name__ == '__main__':
    main()
