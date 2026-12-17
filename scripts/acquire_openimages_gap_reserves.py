"""Append a small deterministic reserve batch for still-unfilled condition cells."""
from __future__ import annotations

import csv
import json
from collections import Counter

from scripts.acquire_openimages_external import (
    CACHE, CATEGORIES, FIELDS, ROOT, download_image, eligible_ids, metadata_rows, rank,
)


TARGET = {
    ('negative_development', 'framed_rectangle'): 2,
    ('negative_development', 'table_surface'): 4,
    ('negative_development', 'wall_sign'): 4,
    ('negative_validation', 'packaging_box'): 2,
    ('negative_validation', 'wall_sign'): 2,
    ('external_test', 'framed_rectangle'): 2,
    ('external_test', 'table_surface'): 2,
    ('external_test', 'wall_sign'): 2,
}


def main() -> None:
    intake = ROOT / 'acquisition/openimages_candidates.csv'
    with intake.open(encoding='utf-8', newline='') as handle:
        existing = list(csv.DictReader(handle))
    used_ids = {row['source_image_id'] for row in existing}
    used_authors = {row['author_profile_url'] for row in existing}
    selected = []
    for subset in ('validation', 'test'):
        eligible = eligible_ids(CACHE / f'{subset}_boxes.csv')
        metadata = metadata_rows(CACHE / f'{subset}_images.csv', set().union(*eligible.values()))
        for (split, category), count in TARGET.items():
            if (split == 'external_test') != (subset == 'test'):
                continue
            taken = 0
            for image_id in sorted(eligible[category], key=lambda x: rank(category, x)):
                info = metadata.get(image_id)
                if not info or not info['License'].startswith('https://creativecommons.org/licenses/'):
                    continue
                author = info['AuthorProfileURL'].strip() or info['OriginalLandingURL'].strip()
                if not author or image_id in used_ids or author in used_authors:
                    continue
                selected.append({
                    'source_image_id': image_id, 'source_subset': info['Subset'],
                    'category': category, 'proposed_split': split, 'candidate_role': 'reserve',
                    'license_url': info['License'],
                    'original_landing_url': info['OriginalLandingURL'],
                    'author_profile_url': info['AuthorProfileURL'],
                    'original_title': info['Title'],
                })
                used_ids.add(image_id)
                used_authors.add(author)
                taken += 1
                if taken >= count:
                    break
    results = [download_image(row) for row in selected]
    good = [row for row in results if 'error' not in row]
    if good:
        with intake.open('a', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writerows(good)
    report = {
        'policy': 'fixed gap cells and fixed batch sizes, next SHA-256 ranked candidates',
        'scanner_predictions_used': False,
        'downloaded': [
            {'image_id': r['image_id'], 'proposed_split': r['proposed_split'],
             'category': r['category'], 'license_url': r['license_url'],
             'source_group_id': r['source_group_id'], 'sha256': r['sha256']}
            for r in good],
        'download_errors': [r for r in results if 'error' in r],
        'by_split_category': dict(Counter(
            f"{r['proposed_split']}:{r['category']}" for r in good)),
        'human_verified': 0,
    }
    (ROOT / 'acquisition/openimages_gap_reserve_addendum.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'downloaded': len(good), 'errors': len(report['download_errors'])}))


if __name__ == '__main__':
    main()
