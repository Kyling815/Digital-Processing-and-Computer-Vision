"""Create measured external plots and representative scan overlays."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image


ROOT = Path('external/ai_audited')
OUT = Path('results/iteration4/ai_audited/external')


def main() -> None:
    rows = list(csv.DictReader((OUT/'external_test_per_image.csv').open(encoding='utf-8', newline='')))
    summary = json.loads((OUT/'external_test_summary.json').read_text(encoding='utf-8'))
    runtime = {variant: {key: summary['variants'][variant][key]
                         for key in ('runtime_mean_ms', 'runtime_median_ms', 'runtime_p95_ms')}
               for variant in summary['variants']}
    (OUT/'runtime_summary.json').write_text(json.dumps(runtime, indent=2), encoding='utf-8')
    names = list(summary['variants'])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].bar(names, [summary['variants'][v]['mean_iou_all_positives'] for v in names])
    axes[0].set_title('Mean IoU, 50 positive images')
    axes[0].set_ylim(0, 1)
    axes[1].bar(names, [summary['variants'][v]['success_at_90'] for v in names])
    axes[1].set_title('Success@IoU 0.90')
    axes[1].set_ylim(0, 1)
    axes[2].bar(names, [summary['variants'][v]['false_positive_n']/15 for v in names])
    axes[2].set_title('False acceptance, 15 negatives')
    axes[2].set_ylim(0, 1)
    for axis in axes:
        axis.tick_params(axis='x', rotation=45)
        axis.grid(axis='y', alpha=.2)
    fig.suptitle('AI-audited public-dataset geometry benchmark')
    fig.tight_layout()
    fig.savefig(OUT/'metric_comparison.png', dpi=170)
    plt.close(fig)

    samples = {r['image_id']: r for r in csv.DictReader((ROOT/'external_test.csv').open(encoding='utf-8'))}
    chosen_variant = 'A9-S'
    ranked = [r for r in rows if r['variant'] == chosen_variant and r['label'] == 'document']
    successes = sorted((r for r in ranked if float(r['iou']) >= .9), key=lambda r: -float(r['iou']))[:2]
    failures = sorted((r for r in ranked if float(r['iou']) < .9), key=lambda r: float(r['iou']))[:2]
    scanner = DocumentScanner('configs/ai_audited_a9.yaml')
    examples = []
    for kind, selected in [('success', successes), ('failure', failures)]:
        for row in selected:
            sample = samples[row['image_id']]
            image = read_image(ROOT/sample['image_path'])
            result = scanner.scan(image, detector='improved', variant=chosen_variant)
            view = image.copy()
            gt = np.asarray(json.loads(sample['corners']), np.int32)
            cv2.polylines(view, [gt], True, (0, 255, 0), max(2, image.shape[1]//800))
            detection = result.detection_result
            if detection and detection.success:
                pred = np.asarray(detection.corners, np.int32)
                cv2.polylines(view, [pred], True, (0, 0, 255), max(2, image.shape[1]//800))
            scale = min(1, 1000/max(image.shape[:2]))
            if scale < 1:
                view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            filename = f'{kind}_{row["image_id"]}.jpg'
            Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)).save(OUT/filename, quality=90)
            examples.append({'image_id': row['image_id'], 'kind': kind, 'variant': chosen_variant,
                             'iou': float(row['iou']), 'file': filename,
                             'legend': 'green publisher GT; red predicted paper boundary'})
    (OUT/'qualitative_manifest.json').write_text(json.dumps(examples, indent=2), encoding='utf-8')
    print(json.dumps({'plot': 'metric_comparison.png', 'examples': examples}, indent=2))


if __name__ == '__main__':
    main()
