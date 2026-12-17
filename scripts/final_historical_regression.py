"""Check frozen A0/A7 outputs against the previously recorded SmartDoc benchmark."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.improvement_v2 import _ground_truth, load_samples
from src.evaluation.metrics import polygon_iou
from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image


def main() -> None:
    baseline = json.loads(Path('results/iteration3/benchmark/summary_metrics.json').read_text(encoding='utf-8'))
    scanners = {name: DocumentScanner('configs/frozen_a7.yaml') for name in ('A0', 'A7')}
    observed = {split: {name: {'accepted': 0, 'ious': []} for name in scanners}
                for split in ('development', 'validation', 'test')}
    for sample in load_samples('data/processed'):
        image = read_image(sample['image_path'])
        truth = _ground_truth(sample['annotation'])
        for name, scanner in scanners.items():
            result = scanner.scan(image, detector='improved', variant=name)
            cell = observed[sample['split']][name]
            cell['accepted'] += int(result.success)
            cell['ious'].append(float(polygon_iou(result.corners, truth)) if result.success else 0.0)
    report = {'status': 'PASS', 'comparison': {}, 'source': 'all 150 processed SmartDoc images'}
    for split, variants in observed.items():
        report['comparison'][split] = {}
        for name, cell in variants.items():
            reference = baseline[split][name]
            mean_iou = float(np.mean(cell['ious']))
            success90 = float(np.mean(np.asarray(cell['ious']) >= .90))
            passed = (cell['accepted'] == reference['accepted'] and
                      abs(mean_iou - reference['mean_iou_all']) < 1e-6 and
                      abs(success90 - reference['success_at_90']) < 1e-12)
            report['comparison'][split][name] = {
                'accepted': cell['accepted'], 'mean_iou_all': mean_iou,
                'success_at_90': success90, 'matches_frozen_benchmark': passed}
            if not passed:
                report['status'] = 'FAIL'
    path = Path('results/final_validation/historical_regression.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
