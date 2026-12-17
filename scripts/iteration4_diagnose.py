"""Development/validation candidate audit; ground truth never enters inference."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.improvement_v2 import load_samples, _ground_truth
from src.evaluation.metrics import polygon_iou
from src.processing.detector import ImprovedDocumentDetector
from src.utils.config import load_config
from src.utils.image_io import read_image


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',default='data/processed')
    parser.add_argument('--config',default='configs/final_a8.yaml')
    parser.add_argument('--output',default='results/iteration4/diagnosis')
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    config=load_config(args.config);config['a8']['diagnostic_all_candidates']=True
    detector=ImprovedDocumentDetector(config)
    candidate_rows=[];image_rows=[]
    for sample in load_samples(args.dataset):
        if sample['split'] not in {'development','validation'}:continue
        image=read_image(sample['image_path']);gt=_ground_truth(sample['annotation'])
        result=detector.detect(image,'A8-R');working=result.debug_images['resized']
        sx=image.shape[1]/working.shape[1];sy=image.shape[0]/working.shape[0]
        candidates=result.diagnostics['ranked_candidates']
        oracle=0.0
        for rank,candidate in enumerate(candidates):
            points=np.asarray(candidate['corners_working'],np.float32)*[sx,sy]
            iou=polygon_iou(points,gt);oracle=max(oracle,iou)
            candidate_rows.append({'image_id':sample['image_id'],'split':sample['split'],
                'source_video':sample['source_video'],'rank':rank+1,'method':candidate['method'],
                'stage':candidate['stage'],'candidate_iou_diagnostic':iou,
                **{k:candidate[k] for k in ('edge_support','boundary_contrast','geometry_score','area_score','boundary_penalty','quality_score')}})
        selected_iou=polygon_iou(result.corners,gt) if result.success else 0.0
        image_rows.append({'image_id':sample['image_id'],'split':sample['split'],'accepted':result.success,
            'status':result.reason_code or 'SUCCESS','selected_iou':selected_iou,
            'best_generated_iou_diagnostic':oracle,'candidate_count':result.candidate_count,
            'ranked_count':len(candidates),'recovery_stages':max(0,len(result.diagnostics['stages'])-1),
            'stage_runtimes_ms':json.dumps(result.diagnostics.get('stage_runtimes_ms',{}))})
    for name,rows in (('candidate_level.csv',candidate_rows),('per_image.csv',image_rows)):
        with (output/name).open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={}
    for split in ('development','validation'):
        images=[r for r in image_rows if r['split']==split]
        candidates=[r for r in candidate_rows if r['split']==split]
        accepted=[r for r in images if r['accepted']]
        top=[r for r in candidates if r['rank']==1]
        report[split]={
            'images':len(images),'accepted':len(accepted),'candidate_rows':len(candidates),
            'geometry_saturation_fraction':float(np.mean([r['geometry_score']>=.99 for r in candidates])),
            'top_candidate_iou_mean':float(np.mean([r['candidate_iou_diagnostic'] for r in top])),
            'oracle_best_iou_mean':float(np.mean([r['best_generated_iou_diagnostic'] for r in images])),
            'selected_iou_mean':float(np.mean([r['selected_iou'] for r in images])),
            'oracle_gap_mean':float(np.mean([r['best_generated_iou_diagnostic']-r['selected_iou'] for r in images])),
            'accepted_score_iou_correlation':float(np.corrcoef(
                [next(c['quality_score'] for c in top if c['image_id']==r['image_id']) for r in accepted],
                [r['selected_iou'] for r in accepted])[0,1]) if len(accepted)>1 else None,
            'rejected_with_oracle_iou_ge_0_90':sum(not r['accepted'] and r['best_generated_iou_diagnostic']>=.9 for r in images)}
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
