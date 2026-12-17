"""Build and validate separate AI-audited manifests without changing human review."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.external_review_store import ROOT, read_candidates
from scripts.prepare_external_manifests import HEADERS, category_targets
from scripts.validate_iteration4_data import validate


OUTPUT = ROOT / 'ai_audited'
SPLITS = ('negative_development', 'negative_validation', 'external_test')


def run() -> dict:
    OUTPUT.mkdir(exist_ok=True)
    ledger_path = ROOT / 'acquisition/ai_reviews.json'
    if not ledger_path.exists():
        return {'status': 'PENDING AI AUDIT', 'errors': ['AI review ledger missing']}
    ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
    records = ledger.get('records', [])
    candidates = {r['image_id']: r for r in read_candidates(ROOT)}
    selected = {split: [] for split in SPLITS}
    errors: list[str] = []
    audit_ids: set[str] = set()
    for review in records:
        ident = review['image_id']
        if ident in audit_ids:
            errors.append(f'{ident}: duplicate audit record')
            continue
        audit_ids.add(ident)
        candidate = candidates.get(ident)
        if candidate is None:
            errors.append(f'{ident}: candidate absent')
            continue
        if review.get('status') != 'AI_AUDITED':
            continue
        required = ('reviewer', 'reviewed_at', 'observation', 'audit_method',
                    'evidence_panel', 'scene_id', 'object_id', 'source_group_id', 'category')
        if (review.get('human_confirmed') is not False or
            review.get('reviewer') != 'AI-assisted audit agent' or
            'AI_AUDITED' not in review.get('verification_provenance', []) or
            any(not review.get(key) for key in required)):
            errors.append(f'{ident}: incomplete AI provenance')
            continue
        if (review.get('candidate_sha256') != candidate['sha256'] or
            review.get('split') != candidate['proposed_split'] or
            review.get('label') != candidate['proposed_label']):
            errors.append(f'{ident}: stale or inconsistent candidate')
            continue
        path = ROOT / candidate['image_path']
        panel = ROOT / review['evidence_panel']
        if not panel.is_file() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != candidate['sha256']:
            errors.append(f'{ident}: evidence or image missing/changed')
            continue
        positive = review['label'] == 'document'
        if positive and (not review.get('corner_verified') or not review.get('language_script') or
                         not review.get('corners') or 'PUBLISHER_ANNOTATED' not in review['verification_provenance']):
            errors.append(f'{ident}: positive annotation incomplete')
            continue
        if not positive and (not review.get('whole_image_negative_checked') or review.get('corners')):
            errors.append(f'{ident}: whole-image negative audit incomplete')
            continue
        if not candidate.get('license_url') or not candidate.get('original_landing_url'):
            errors.append(f'{ident}: provenance/license absent')
            continue
        selected[review['split']].append({
            'image_id': ident, 'image_path': '../' + candidate['image_path'],
            'label': review['label'], 'source': candidate['source'],
            'category': review['category'], 'scene_id': review['scene_id'],
            'object_id': review['object_id'], 'source_group_id': review['source_group_id'],
            'annotation_verified': '1', 'verified_english': '1' if review.get('verified_english') else '0',
            'language_script': review['language_script'] if positive else '',
            'language_reviewed': '1' if positive else '0',
            'corners': json.dumps(review['corners']) if positive else '',
            'reviewer': review['reviewer'], 'reviewed_at': review['reviewed_at'],
            'image_sha256': candidate['sha256'], 'license_url': candidate['license_url'],
            'original_landing_url': candidate['original_landing_url'],
        })
    queue = [r for r in csv.DictReader((ROOT / 'acquisition/confirmation_queue.csv').open(
        encoding='utf-8-sig', newline='')) if r['queue_role'] == 'primary']
    expected = {r['image_id'] for r in queue}
    if audit_ids != expected:
        errors.append(f'primary audit coverage: {len(audit_ids & expected)}/{len(expected)}')
    counts = Counter((split, 'mendeley' if r['label'] == 'document' else 'openimages', r['category'])
                     for split, rows in selected.items() for r in rows)
    targets = category_targets([])
    quota_errors = [f'{key}: {counts[key]}/{target}' for key, target in targets.items()
                    if counts[key] != target]
    errors.extend(quota_errors)
    for split, rows in selected.items():
        with (OUTPUT / f'{split}.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, HEADERS)
            writer.writeheader()
            writer.writerows(rows)
    base = validate(OUTPUT)
    errors.extend(base['errors'])
    # Every near match needs an explicit identity adjudication before readiness.
    errors.extend(base['near_duplicate_warnings'])
    manifest_hashes = {f'{split}.csv': hashlib.sha256((OUTPUT / f'{split}.csv').read_bytes()).hexdigest()
                       for split in SPLITS}
    report = {'status': 'AI_AUDITED_READY' if not errors and base['status'] == 'READY' else
              'INVALID' if errors else 'PENDING AI AUDIT',
              'ai_audited_count': sum(r.get('status') == 'AI_AUDITED' for r in records),
              'human_confirmed_count': sum(r.get('human_confirmed') is True for r in records),
              'selected_count_by_split': {k: len(v) for k, v in selected.items()},
              'verified_english_count': sum(r['verified_english'] == '1' for v in selected.values() for r in v),
              'excluded': [r['image_id'] for r in records if r.get('status') == 'EXCLUDED'],
              'unresolved': [r['image_id'] for r in records if r.get('status') == 'UNRESOLVED'],
              'manifest_sha256': manifest_hashes, 'ledger_sha256': hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
              'integrity_validator': base, 'errors': errors}
    (OUTPUT / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    result = run()
    print(json.dumps({k: v for k, v in result.items() if k != 'integrity_validator'}, indent=2))
    raise SystemExit(0 if result['status'] == 'AI_AUDITED_READY' else 2)
