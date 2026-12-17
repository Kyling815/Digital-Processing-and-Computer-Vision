"""Repeated decoded-image timing on a fixed development/validation sample subset."""
from __future__ import annotations

import csv
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.improvement_v2 import load_samples
from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image


VARIANTS=('A7','A8-R','A9-D','A9-S','A9-E')


def main():
    cv2.setNumThreads(1)
    grouped=defaultdict(list)
    for sample in load_samples('data/processed'):
        if sample['split'] in {'development','validation'}:
            grouped[sample['split'],sample['background']].append(sample)
    samples=[s for key in sorted(grouped) for s in sorted(grouped[key],key=lambda x:x['image_id'])[:2]]
    images={s['image_id']:read_image(s['image_path']) for s in samples}
    scanners={v:DocumentScanner(
        'configs/frozen_a7.yaml' if v=='A7' else 'configs/final_a8.yaml' if v=='A8-R' else 'configs/final_a9.yaml') for v in VARIANTS}
    for variant in VARIANTS:
        for _ in range(2):scanners[variant].scan(images[samples[0]['image_id']],detector='improved',variant=variant)
    rows=[]
    for repetition in range(3):
        for sample in samples:
            image=images[sample['image_id']]
            for variant in VARIANTS[repetition:]+VARIANTS[:repetition]:
                result=scanners[variant].scan(image,detector='improved',variant=variant)
                detection=result.detection_result
                diag=detection.diagnostics if detection else {}
                stages=diag.get('stages',diag.get('recovery_stages',[]))
                rows.append({'repetition':repetition,'image_id':sample['image_id'],'split':sample['split'],
                    'background':sample['background'],'variant':variant,
                    'decision':diag.get('decision','ACCEPT' if result.success else 'REJECT'),
                    'success':result.success,'end_to_end_ms':result.processing_time_ms,
                    'detection_ms':detection.processing_time_ms if detection else result.processing_time_ms,
                    'document_evidence_ms':diag.get('document_evidence_runtime_ms',0.0),
                    'candidate_count':detection.candidate_count if detection else 0,
                    'recovery_invoked':len(stages)>1 or bool(diag.get('extra_recovery_invoked',False)),
                    'preliminary_warps':diag.get('preliminary_warp_count',0),
                    'stage_runtimes_ms':json.dumps(result.stage_runtimes_ms)})
    output=Path('results/final_validation');output.mkdir(parents=True,exist_ok=True)
    with (output/'runtime_repeated_per_scan.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={'protocol':{'sample_count':len(samples),'repeats':3,'warmups_per_variant':2,
        'sample_rule':'first two image IDs per split/background from development and validation',
        'scope':'decoded image to ScanResult; excludes disk I/O and UI',
        'opencv_threads':cv2.getNumThreads()},
        'environment':{'python':sys.version.split()[0],'opencv':cv2.__version__,'numpy':np.__version__,
            'platform':platform.platform(),'processor':platform.processor()},'variants':{}}
    for variant in VARIANTS:
        selected=[r for r in rows if r['variant']==variant]
        values=np.array([r['end_to_end_ms'] for r in selected],float)
        stage_rows=[json.loads(r['stage_runtimes_ms']) for r in selected]
        stage_keys=sorted({key for stage in stage_rows for key in stage})
        report['variants'][variant]={'scans':len(selected),'mean_ms':float(values.mean()),
            'median_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95)),
            'detection_mean_ms':float(np.mean([r['detection_ms'] for r in selected])),
            'document_evidence_mean_ms':float(np.mean([r['document_evidence_ms'] for r in selected])),
            'candidate_count_mean':float(np.mean([r['candidate_count'] for r in selected])),
            'recovery_invocation_rate':float(np.mean([r['recovery_invoked'] for r in selected])),
            'preliminary_warps_mean':float(np.mean([r['preliminary_warps'] for r in selected])),
            'stage_mean_ms':{key:float(np.mean([stage.get(key,0.0) for stage in stage_rows]))
                             for key in stage_keys}}
    keyed={(r['repetition'],r['image_id'],r['variant']):r for r in rows}
    differences=[keyed[rep,s['image_id'],'A9-E']['end_to_end_ms']-
                 keyed[rep,s['image_id'],'A9-S']['end_to_end_ms'] for rep in range(3) for s in samples]
    report['A9_E_minus_A9_S_paired_ms']={'mean':float(np.mean(differences)),
        'median':float(np.median(differences)),
        'p2_5_p97_5_observed':list(map(float,np.percentile(differences,[2.5,97.5]))),
        'interpretation':'descriptive paired observations, not a confidence interval'}
    (output/'runtime_repeated_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
