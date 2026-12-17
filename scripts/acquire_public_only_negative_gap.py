"""Selective Open Images intake for the authorized 30/20/15 public-only quota."""
from __future__ import annotations

import csv
import json
from collections import Counter

from scripts.acquire_openimages_external import (
    CACHE, CATEGORIES, FIELDS, ROOT, download_image, eligible_ids, metadata_rows, rank,
)


TARGET = {'negative_development': 6, 'negative_validation': 4, 'external_test': 3}


def main() -> None:
    intake = ROOT / 'acquisition/openimages_candidates.csv'
    with intake.open(encoding='utf-8', newline='') as handle:
        existing = list(csv.DictReader(handle))
    with (ROOT / 'acquisition/ai_recovery_recommendations.csv').open(
            encoding='utf-8', newline='') as handle:
        recommendations = {row['image_id']: row for row in csv.DictReader(handle)}
    accept = Counter((row['proposed_split'], row['category']) for row in existing
                     if recommendations.get(row['image_id'], {}).get('ai_recommendation') ==
                     'ACCEPT_RECOMMENDED')
    used_ids = {row['source_image_id'] for row in existing}
    used_authors = {row['author_profile_url'] for row in existing}
    selected = []
    for subset in ('validation', 'test'):
        eligible = eligible_ids(CACHE / f'{subset}_boxes.csv')
        metadata = metadata_rows(CACHE / f'{subset}_images.csv', set().union(*eligible.values()))
        for split, target in TARGET.items():
            if (split == 'external_test') != (subset == 'test'):
                continue
            for category in CATEGORIES:
                # At most two new candidates per shortfall: bounded reserve pilot.
                needed = max(0, target - accept[split, category])
                count = 2 * needed
                if count == 0:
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
                        'category': category, 'proposed_split': split,
                        'candidate_role': 'reserve', 'license_url': info['License'],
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
            csv.DictWriter(handle, fieldnames=FIELDS).writerows(good)
    report = {
        'selection_policy': 'fixed category quotas, two next-ranked reserves per AI proposal shortfall',
        'scanner_predictions_used': False,
        'downloaded': [
            {'image_id': row['image_id'], 'split': row['proposed_split'],
             'category': row['category'], 'sha256': row['sha256'],
             'license_url': row['license_url'], 'author_profile_url': row['author_profile_url']}
            for row in good],
        'download_errors': [row for row in results if 'error' in row],
        'human_verified': 0,
    }
    base = ROOT / 'acquisition/public_only_negative_addendum'
    path = base.with_suffix('.json')
    sequence = 2
    while path.exists():
        path = base.with_name(f'{base.name}_{sequence:02d}').with_suffix('.json')
        sequence += 1
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'downloaded': len(good), 'errors': len(report['download_errors'])}))


if __name__ == '__main__':
    main()
