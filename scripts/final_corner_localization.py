"""Measure historical-test corner error only after frozen inference."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.improvement_v2 import _ground_truth, load_samples
from src.evaluation.metrics import corner_error
from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image


VARIANTS = ('A0', 'A7', 'A8-Q', 'A8-R', 'A9-D', 'A9-S', 'A9-E')


def main() -> None:
    scanners = {variant: DocumentScanner('configs/frozen_a7.yaml' if variant in ('A0', 'A7')
                                         else 'configs/final_a8.yaml' if variant.startswith('A8')
                                         else 'configs/final_a9.yaml') for variant in VARIANTS}
    rows = []
    for sample in load_samples('data/processed'):
        if sample['split'] != 'test':
            continue
        image = read_image(sample['image_path'])
        truth = _ground_truth(sample['annotation'])
        for variant, scanner in scanners.items():
            result = scanner.scan(image, detector='improved', variant=variant)
            rows.append({'image_id': sample['image_id'], 'variant': variant,
                         'accepted': result.success,
                         'corner_error_px': float(corner_error(result.corners, truth)['mean'])
                         if result.success else None})
    output = Path('results/final_validation')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'historical_corner_error.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by = {(r['image_id'], r['variant']): r for r in rows}
    image_ids = sorted({r['image_id'] for r in rows})
    report = {'scope': '40 previously observed historical-test positives',
              'metric': 'mean Euclidean distance across ordered corners in original-image pixels; failures undefined',
              'variants': {}}
    for variant in VARIANTS:
        accepted = [r['corner_error_px'] for r in rows
                    if r['variant'] == variant and r['accepted']]
        paired = [(by[image_id, 'A7']['corner_error_px'], by[image_id, variant]['corner_error_px'])
                  for image_id in image_ids if by[image_id, 'A7']['accepted']
                  and by[image_id, variant]['accepted']]
        report['variants'][variant] = {
            'accepted_count': len(accepted),
            'median_corner_error_accepted_px': float(np.median(accepted)) if accepted else None,
            'paired_with_A7_count': len(paired),
            'paired_mean_error_delta_vs_A7_px': float(np.mean([b-a for a, b in paired])) if paired else None}
    (output / 'historical_corner_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
