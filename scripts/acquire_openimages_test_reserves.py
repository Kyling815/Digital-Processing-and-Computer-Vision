"""Append a bounded, deterministic external-test reserve set without rewriting intake."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from scripts.acquire_openimages_external import (
    CACHE, CATEGORIES, FIELDS, ROOT, download_image, eligible_ids, metadata_rows, rank,
)


def main() -> None:
    intake = ROOT / 'acquisition/openimages_candidates.csv'
    with intake.open(encoding='utf-8', newline='') as handle:
        existing = list(csv.DictReader(handle))
    used_ids = {row['source_image_id'] for row in existing}
    used_authors = {row['author_profile_url'] for row in existing}
    eligible = eligible_ids(CACHE / 'test_boxes.csv')
    metadata = metadata_rows(CACHE / 'test_images.csv', set().union(*eligible.values()))
    selected = []
    # Two new test reserves per predefined condition, after the frozen primary order.
    for category in CATEGORIES:
        for image_id in sorted(eligible[category], key=lambda x: rank(category, x)):
            info = metadata.get(image_id)
            if not info or not info['License'].startswith('https://creativecommons.org/licenses/'):
                continue
            author = info['AuthorProfileURL'].strip() or info['OriginalLandingURL'].strip()
            if not author or image_id in used_ids or author in used_authors:
                continue
            selected.append({
                'source_image_id': image_id, 'source_subset': info['Subset'],
                'category': category, 'proposed_split': 'external_test',
                'candidate_role': 'reserve', 'license_url': info['License'],
                'original_landing_url': info['OriginalLandingURL'],
                'author_profile_url': info['AuthorProfileURL'],
                'original_title': info['Title'],
            })
            used_ids.add(image_id)
            used_authors.add(author)
            if sum(row['category'] == category for row in selected) == 2:
                break
    downloaded = [download_image(row) for row in selected]
    good = [row for row in downloaded if 'error' not in row]
    # Preserve original rows and never silently overwrite an earlier acquisition.
    existing_ids = {row['image_id'] for row in existing}
    good = [row for row in good if row['image_id'] not in existing_ids]
    if good:
        with intake.open('a', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writerows(good)
    report = {
        'policy': 'next deterministic ranked test candidates, 2 per predefined category',
        'selection_independent_of_scanner': True,
        'new_candidates': [
            {'image_id': r['image_id'], 'category': r['category'],
             'source_group_id': r['source_group_id'], 'license_url': r['license_url'],
             'sha256': r['sha256']} for r in good
        ],
        'download_errors': [r for r in downloaded if 'error' in r],
        'count_by_category': dict(Counter(r['category'] for r in good)),
        'human_verified': 0,
    }
    path = ROOT / 'acquisition/openimages_test_reserve_addendum.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'downloaded': len(good), 'errors': len(report['download_errors'])}))


if __name__ == '__main__':
    main()
