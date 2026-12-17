"""Search A8/A9 acceptance cutoffs using SmartDoc train splits and AI negatives.

The search is a conservative post-inference decision study: it only raises
existing cutoffs. It does not change candidate generation or detector semantics.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.prepare_ai_audited_manifests import OUTPUT, run as data_gate
from src.evaluation.improvement_v2 import load_samples
from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image


OUT = Path('results/iteration4/ai_audited/calibration')


def _float(value: str) -> float | None:
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def main() -> None:
    if data_gate()['status'] != 'AI_AUDITED_READY':
        raise SystemExit('AI audit data gate not ready')
    OUT.mkdir(parents=True, exist_ok=True)
    scanner = DocumentScanner('configs/final_a9.yaml')
    negatives = []
    for split in ('negative_development', 'negative_validation'):
        for sample in csv.DictReader((OUTPUT / f'{split}.csv').open(encoding='utf-8', newline='')):
            image = read_image(OUTPUT / sample['image_path'])
            for variant in ('A8-Q', 'A8-R', 'A9-D', 'A9-S', 'A9-E'):
                result = scanner.scan(image, detector='improved', variant=variant)
                diag = result.detection_result.diagnostics if result.detection_result else {}
                candidate = diag.get('selected_candidate') or {}
                negatives.append({'image_id': sample['image_id'], 'split': split,
                                  'variant': variant,
                                  'boundary_quality': diag.get('boundary_quality', candidate.get('quality_score')),
                                  'document_score': diag.get('document_score'),
                                  'decision': diag.get('decision', 'ACCEPT' if result.success else 'REJECT')})
    with (OUT / 'negative_scores.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(negatives[0]))
        writer.writeheader()
        writer.writerows(negatives)
    positives = list(csv.DictReader(Path('results/iteration4/development/per_image.csv').open(
        encoding='utf-8', newline='')))
    positives = [r for r in positives if r['split'] in {'development', 'validation'}]
    a8_scores = {}
    for sample in load_samples('data/processed'):
        if sample['split'] not in {'development', 'validation'}:
            continue
        image = read_image(sample['image_path'])
        for variant in ('A8-Q', 'A8-R'):
            result = scanner.scan(image, detector='improved', variant=variant)
            diag = result.detection_result.diagnostics if result.detection_result else {}
            candidate = diag.get('selected_candidate') or {}
            a8_scores[sample['image_id'], variant] = candidate.get('quality_score')
    for row in positives:
        if row['variant'].startswith('A8'):
            row['boundary_quality'] = a8_scores.get((row['image_id'], row['variant']))
    with (OUT / 'positive_scores.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(positives[0]))
        writer.writeheader()
        writer.writerows(positives)
    base = {}
    for variant in ('A8-Q', 'A8-R', 'A9-D', 'A9-S', 'A9-E'):
        p = [r for r in positives if r['variant'] == variant]
        n = [r for r in negatives if r['variant'] == variant]
        # Explore only stricter existing thresholds. Preserve at least 95% of
        # the baseline development Success@.90, then minimize false accepts.
        # Validation is reported separately and never used to pick a cutoff.
        candidates = []
        if variant.startswith('A8'):
            for boundary in np.arange(.50, 1.001, .05):
                def allow(r):
                    score = _float(r.get('boundary_quality'))
                    return score is not None and score >= boundary
                devp = [r for r in p if r['split'] == 'development']
                devn = [r for r in n if r['split'] == 'negative_development']
                fp = sum(allow(r) for r in devn)
                success = sum(allow(r) and _float(r['iou']) is not None and float(r['iou']) >= .9 for r in devp)
                candidates.append((fp / len(devn), -success / len(devp), float(round(boundary, 2)), None))
        else:
            for boundary in np.arange(.50, 1.001, .05):
                for document in np.arange(.35, 1.001, .05):
                    def allow(r):
                        b = _float(r.get('boundary_quality'))
                        d = _float(r.get('document_score'))
                        return b is not None and d is not None and b >= boundary and d >= document
                    devp = [r for r in p if r['split'] == 'development']
                    devn = [r for r in n if r['split'] == 'negative_development']
                    fp = sum(allow(r) for r in devn)
                    success = sum(allow(r) and _float(r['iou']) is not None and float(r['iou']) >= .9 for r in devp)
                    candidates.append((fp / len(devn), -success / len(devp), float(round(boundary, 2)), float(round(document, 2))))
        baseline = next(c for c in candidates if c[2] == .5 and c[3] in (None, .35))
        feasible = [c for c in candidates if -c[1] >= .95 * -baseline[1]]
        chosen = min(feasible, key=lambda c: (c[0], c[1], c[2], c[3] or 0)) if feasible else baseline
        base[variant] = {'development_false_accept_rate': chosen[0],
                         'development_success_at_90_proxy': -chosen[1],
                         'baseline_development_false_accept_rate': baseline[0],
                         'baseline_development_success_at_90': -baseline[1],
                         'minimum_boundary_or_quality': chosen[2],
                         'minimum_document_evidence': chosen[3],
                         'feasible_count': len(feasible),
                         'note': 'Post-inference score threshold study; rerun detector with frozen config before external test.'}
    report = {'protocol': 'AI-audited calibration, no external-test labels used',
              'selection': 'Preserve >=95% of baseline SmartDoc development Success@0.90, then minimize negative-development false acceptance; validation diagnostic only',
              'source_positive_sha256': hashlib.sha256(Path('results/iteration4/development/per_image.csv').read_bytes()).hexdigest(),
              'negative_scores_sha256': hashlib.sha256((OUT / 'negative_scores.csv').read_bytes()).hexdigest(),
              'positive_scores_sha256': hashlib.sha256((OUT / 'positive_scores.csv').read_bytes()).hexdigest(),
              'variants': base}
    (OUT / 'threshold_search.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
