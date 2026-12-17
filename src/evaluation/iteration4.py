"""Controlled A9 comparison; ground truth is used only after inference."""
from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

from .improvement_v2 import load_samples, _ground_truth, _cluster_bootstrap
from .metrics import polygon_iou
from ..processing.scanner import DocumentScanner
from ..utils.image_io import read_image


VARIANTS=('A0','A7','A8-Q','A8-R','A9-D','A9-S','A9-E')


def _write(path:Path,rows:list[dict]):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def _summary(rows:list[dict])->dict:
    if not rows:return {'count':0}
    accepted=[r for r in rows if r['decision']=='ACCEPT']
    review=[r for r in rows if r['decision']=='REVIEW_REQUIRED']
    elapsed=np.array([r['end_to_end_ms'] for r in rows],float)
    ious=np.array([r['iou'] for r in rows],float)
    return {'count':len(rows),'automatic_accept_count':len(accepted),
        'review_count':len(review),'reject_count':len(rows)-len(accepted)-len(review),
        'coverage':len(accepted)/len(rows),'review_rate':len(review)/len(rows),
        'rejection_rate':(len(rows)-len(accepted)-len(review))/len(rows),
        'mean_iou_all':float(ious.mean()),
        'mean_iou_accepted':float(np.mean([r['iou'] for r in accepted])) if accepted else None,
        **{f'success_at_{int(t*100)}':float(np.mean(ious>=t)) for t in (.75,.85,.90,.95)},
        'verified_auto_scan_success_at_90':sum(r['scan_success'] and r['iou']>=.9 for r in rows)/len(rows),
        'rectification_completion_rate':sum(r['scan_success'] for r in accepted)/len(accepted) if accepted else None,
        'runtime_mean_ms':float(elapsed.mean()),'runtime_median_ms':float(np.median(elapsed)),
        'runtime_p95_ms':float(np.percentile(elapsed,95)),
        'detection_runtime_mean_ms':float(np.mean([r['detection_ms'] for r in rows])),
        'document_evidence_runtime_mean_ms':float(np.mean([r['document_evidence_ms'] for r in rows])),
        'preliminary_warps_mean':float(np.mean([r['preliminary_warps'] for r in rows])),
        'extra_recovery_rate':float(np.mean([r['extra_recovery'] for r in rows]))}


def evaluate(dataset:str|Path,output:str|Path,config:str|Path,splits:tuple[str,...],variants=VARIANTS)->dict:
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    scanner=DocumentScanner(config);rows=[]
    for sample in load_samples(dataset):
        if sample['split'] not in splits:continue
        image=read_image(sample['image_path']);gt=_ground_truth(sample['annotation'])
        for variant in variants:
            result=scanner.scan(image,detector='improved',variant=variant)
            detection=result.detection_result
            diagnostics=detection.diagnostics if detection else {}
            decision=diagnostics.get('decision', 'ACCEPT' if detection and detection.success else 'REJECT')
            accepted=bool(detection and detection.success)
            iou=polygon_iou(detection.corners,gt) if accepted else 0.0
            candidate_iou=None
            candidate=diagnostics.get('selected_candidate')
            if variant.startswith('A9') and candidate:
                working=detection.debug_images['resized']
                points=np.asarray(candidate['corners_working'],np.float32)*np.array([image.shape[1]/working.shape[1],image.shape[0]/working.shape[0]])
                candidate_iou=polygon_iou(points,gt)
            rows.append({'image_id':sample['image_id'],'split':sample['split'],
                'source_video':sample['source_video'],'background':sample['background'],
                'variant':variant,'decision':decision,'scan_success':result.success,
                'status':result.reason_code or 'SUCCESS','method':detection.method if detection else None,
                'iou':iou,'selected_candidate_iou_diagnostic':candidate_iou,
                'boundary_quality':diagnostics.get('boundary_quality'),
                'document_score':diagnostics.get('document_score'),
                'candidate_count':detection.candidate_count if detection else 0,
                'preliminary_warps':diagnostics.get('preliminary_warp_count',0),
                'extra_recovery':bool(diagnostics.get('extra_recovery_invoked',False)),
                'document_evidence_ms':diagnostics.get('document_evidence_runtime_ms',0.0),
                'detection_ms':detection.processing_time_ms if detection else result.processing_time_ms,
                'end_to_end_ms':result.processing_time_ms,
                'stage_runtimes_ms':json.dumps(result.stage_runtimes_ms)})
    _write(output/'per_image.csv',rows)
    summary={split:{variant:_summary([r for r in rows if r['split']==split and r['variant']==variant])
                    for variant in variants} for split in splits}
    summary['protocol']={'splits':splits,'variants':variants,'review_counted_as_automatic_failure':True,
        'rejected_positive_iou':0,'historical_test_previously_observed':True}
    summary['environment']={'python':sys.version.split()[0],'opencv':cv2.__version__,'numpy':np.__version__,
        'platform':platform.platform(),'processor':platform.processor(),'opencv_threads':cv2.getNumThreads()}
    if 'A7' in variants:
        summary['paired_cluster_bootstrap']={}
        for split in splits:
            def records(variant):
                return [{'image_id':r['image_id'],'source_video':r['source_video'],'iou':r['iou'],
                    'successful_iou_0_90':r['iou']>=.9} for r in rows if r['split']==split and r['variant']==variant]
            summary['paired_cluster_bootstrap'][split]={variant:_cluster_bootstrap(records('A7'),records(variant),iterations=1000)
                for variant in variants if variant.startswith('A9')}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
