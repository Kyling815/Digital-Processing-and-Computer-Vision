"""Summarize AI triage separately from human-confirmed dataset readiness."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.external_review_store import ROOT, read_candidates, read_reviews


QUOTA = {'negative_development': 6, 'negative_validation': 4, 'external_test': 3}


def main() -> None:
    candidates = read_candidates(ROOT)
    reviews = read_reviews(ROOT)
    with (ROOT / 'acquisition/ai_recovery_recommendations.csv').open(
            encoding='utf-8', newline='') as handle:
        ai = {row['image_id']: row for row in csv.DictReader(handle)}
    negative = [row for row in candidates if row['_source_key'] == 'openimages']
    positive = [row for row in candidates if row['_source_key'] == 'mendeley']
    categories = sorted({row['category'] for row in negative})
    quota = {}
    for split, count in QUOTA.items():
        for category in categories:
            rows = [row for row in negative if row['proposed_split'] == split
                    and row['category'] == category]
            recommended = [row for row in rows if ai[row['image_id']]['ai_recommendation'] ==
                           'ACCEPT_RECOMMENDED']
            confirmed = [row for row in rows if reviews.get(row['image_id'], {}).get('status') ==
                         'accepted']
            quota[f'{split}:{category}'] = {
                'required': count, 'human_verified': len(confirmed),
                'ai_accept_primary': sum(row['candidate_role'] == 'primary' for row in recommended),
                'ai_accept_reserve': sum(row['candidate_role'] == 'reserve' for row in recommended),
                'remaining_after_ai_proposals': max(0, count - len(recommended)),
            }
    report = {
        'human_verified_positive': sum(reviews.get(row['image_id'], {}).get('status') == 'accepted'
                                       for row in positive),
        'human_verified_negative_by_split': {
            split: sum(reviews.get(row['image_id'], {}).get('status') == 'accepted'
                       for row in negative if row['proposed_split'] == split)
            for split in QUOTA},
        'human_review_ledger_entries': len(reviews),
        'negative_downloaded': len(negative),
        'negative_ai_recommendations': dict(Counter(
            ai[row['image_id']]['ai_recommendation'] for row in negative)),
        'negative_ai_recommendations_by_split': {
            split: dict(Counter(ai[row['image_id']]['ai_recommendation']
                                for row in negative if row['proposed_split'] == split))
            for split in QUOTA},
        'negative_condition_quota': quota,
        'mendeley_valid_pairs': sum(row['_source_key'] == 'mendeley' for row in candidates),
        'mendeley_selected_primary_and_reserve': sum(row['candidate_role'] in {'primary','reserve'}
                                                     for row in positive),
        'mendeley_reserve_count': sum(row['candidate_role'] == 'reserve' for row in positive),
        'mendeley_ai_recommendations': dict(Counter(
            ai[row['image_id']]['ai_recommendation'] for row in positive)),
        'self_collected_required_under_current_protocol': {'positive': 0, 'negative': 0},
        'self_collected_downloaded': sum(row['_source_key'] == 'self' for row in candidates),
        'authorized_public_only_quota': {
            'public_positive': 50, 'public_negative_development': 30,
            'public_negative_validation': 20, 'public_negative_external_test': 15,
            'total': 115,
        },
        'note': 'AI recommendations are not human-confirmed samples or verified manifests.',
    }
    path = ROOT / 'acquisition/recovery_status.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
