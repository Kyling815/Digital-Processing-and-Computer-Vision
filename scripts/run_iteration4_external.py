"""Evaluate verified real negative/external manifests after the data gate passes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.validate_iteration4_data import validate
from src.evaluation.iteration4 import VARIANTS
from src.evaluation.metrics import polygon_iou
from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image


def main():
    parser=argparse.ArgumentParser(description='Real-data A0/A7/A8/A9 evaluation')
    parser.add_argument('--root',default='external')
    parser.add_argument('--split',choices=['negative_development','negative_validation','external_test'],required=True)
    parser.add_argument('--config',default='configs/final_a9.yaml')
    parser.add_argument('--config-map',default=None,help='JSON map from variant to frozen config path')
    parser.add_argument('--output',default='results/iteration4/real_data')
    args=parser.parse_args();root=Path(args.root)
    if root.resolve()==Path('external/ai_audited').resolve():
        report_path=root/'validation_report.json'
        if not report_path.is_file():
            print('AI-audited validation report missing');return 2
        audit=json.loads(report_path.read_text(encoding='utf-8'))
        current={f'{split}.csv':hashlib.sha256((root/f'{split}.csv').read_bytes()).hexdigest()
                 for split in ('negative_development','negative_validation','external_test')}
        if audit.get('status')!='AI_AUDITED_READY' or audit.get('manifest_sha256')!=current:
            print('AI-audited data gate or frozen manifest hashes changed');return 2
        if args.split=='external_test':
            freeze_path=Path('results/iteration4/ai_audited/calibration/config_freeze.json')
            if not freeze_path.is_file() or not args.config_map:
                print('Frozen AI-audited configuration map required for external test');return 2
            freeze=json.loads(freeze_path.read_text(encoding='utf-8'))
            if (freeze.get('manifest_sha256')!=current or
                freeze.get('config_map_sha256')!=hashlib.sha256(Path(args.config_map).read_bytes()).hexdigest() or
                any(hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest
                    for path,digest in freeze.get('config_sha256',{}).items())):
                print('Frozen AI-audited configuration or manifest hash changed');return 2
    gate=validate(root)
    if gate['status']!='READY':
        print(json.dumps(gate,indent=2));return 2
    with (root/f'{args.split}.csv').open(encoding='utf-8',newline='') as handle:samples=list(csv.DictReader(handle))
    config_map=json.loads(Path(args.config_map).read_text(encoding='utf-8')) if args.config_map else {}
    scanners={variant:DocumentScanner(config_map.get(variant,args.config)) for variant in VARIANTS}
    rows=[]
    for sample in samples:
        path=Path(sample['image_path'])
        if not path.is_absolute():path=root/path
        image=read_image(path)
        positive=sample['label']=='document'
        gt=np.asarray(json.loads(sample['corners']),np.float32) if positive else None
        for variant in VARIANTS:
            result=scanners[variant].scan(image,detector='improved',variant=variant)
            detection=result.detection_result
            decision=detection.diagnostics.get('decision','ACCEPT' if detection.success else 'REJECT') if detection else 'REJECT'
            iou=polygon_iou(detection.corners,gt) if positive and detection and detection.success else 0.0 if positive else None
            corner_error_px=(float(np.mean(np.linalg.norm(np.asarray(detection.corners,np.float32)-gt,axis=1)))
                             if positive and detection and detection.success else None)
            corner_error_normalized=(corner_error_px/float(np.hypot(*image.shape[:2]))
                                     if corner_error_px is not None else None)
            rows.append({'image_id':sample['image_id'],'label':sample['label'],'category':sample['category'],
                'language_script':sample.get('language_script',''),
                'verified_english':sample.get('verified_english','0'),
                'variant':variant,'decision':decision,'scan_success':result.success,'iou':iou,
                'corner_error_px':corner_error_px,'corner_error_normalized':corner_error_normalized,
                'verified_auto_success':bool(positive and result.success and iou>=.9),
                'false_positive':bool(sample['label']=='non_document' and decision=='ACCEPT'),
                'review':decision=='REVIEW_REQUIRED','runtime_ms':result.processing_time_ms})
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    with (output/f'{args.split}_per_image.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={'split':args.split,'status':'EXECUTED','variants':{}}
    for variant in VARIANTS:
        selected=[r for r in rows if r['variant']==variant]
        pos=[r for r in selected if r['label']=='document'];neg=[r for r in selected if r['label']=='non_document']
        report['variants'][variant]={'positive_n':len(pos),'negative_n':len(neg),
            'verified_auto_success_n':sum(r['verified_auto_success'] for r in pos),
            'positive_review_n':sum(r['review'] for r in pos),
            'false_positive_n':sum(r['false_positive'] for r in neg),
            'negative_review_n':sum(r['review'] for r in neg),
            'correct_negative_rejection_n':sum(r['decision']=='REJECT' for r in neg),
            'mean_iou_all_positives':float(np.mean([r['iou'] for r in pos])) if pos else None,
            'success_at_75':float(np.mean([r['iou']>=.75 for r in pos])) if pos else None,
            'success_at_85':float(np.mean([r['iou']>=.85 for r in pos])) if pos else None,
            'success_at_90':float(np.mean([r['iou']>=.90 for r in pos])) if pos else None,
            'success_at_95':float(np.mean([r['iou']>=.95 for r in pos])) if pos else None,
            'automatic_coverage_positives':sum(r['decision']=='ACCEPT' for r in pos)/len(pos) if pos else None,
            'mean_corner_error_px_accepted':float(np.mean([r['corner_error_px'] for r in pos if r['corner_error_px'] is not None])) if any(r['corner_error_px'] is not None for r in pos) else None,
            'runtime_median_ms':float(np.median([r['runtime_ms'] for r in selected])),
            'runtime_p95_ms':float(np.percentile([r['runtime_ms'] for r in selected],95)),
            'runtime_mean_ms':float(np.mean([r['runtime_ms'] for r in selected])),
            'english_subset':{
                'n':len([r for r in pos if r['verified_english']=='1']),
                'mean_iou':float(np.mean([r['iou'] for r in pos if r['verified_english']=='1'])) if any(r['verified_english']=='1' for r in pos) else None,
                'success_at_90':float(np.mean([r['iou']>=.90 for r in pos if r['verified_english']=='1'])) if any(r['verified_english']=='1' for r in pos) else None,
            }}
    (output/f'{args.split}_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
