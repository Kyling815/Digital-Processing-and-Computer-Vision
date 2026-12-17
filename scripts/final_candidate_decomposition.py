"""Consolidate frozen development/validation candidate and decision artifacts."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    root=Path('results/final_validation');root.mkdir(parents=True,exist_ok=True)
    with Path('results/iteration4/diagnosis/candidate_level.csv').open(encoding='utf-8',newline='') as handle:
        candidates=list(csv.DictReader(handle))
    with Path('results/iteration4/diagnosis/per_image.csv').open(encoding='utf-8',newline='') as handle:
        images=list(csv.DictReader(handle))
    with Path('results/iteration4/development/per_image.csv').open(encoding='utf-8',newline='') as handle:
        decisions=list(csv.DictReader(handle))
    grouped=defaultdict(list)
    for row in candidates:grouped[row['image_id']].append(row)
    records=[];summary={}
    for image in images:
        available=grouped[image['image_id']]
        good=[row for row in available if float(row['candidate_iou_diagnostic'])>=.9]
        top=available[0] if available else None
        accepted=image['accepted']=='True';selected_iou=float(image['selected_iou'])
        if not available:category='NO_RETAINED_CANDIDATE'
        elif accepted and selected_iou>=.9:category='CORRECT_AUTOMATIC'
        elif accepted:category='INCORRECT_AUTOMATIC'
        elif not good:category='REJECTED_NO_ACCURATE_RETAINED_CANDIDATE'
        elif top and float(top['candidate_iou_diagnostic'])>=.9:category='REJECTED_GOOD_TOP_BELOW_THRESHOLD'
        else:category='REJECTED_GOOD_LOWER_RANK_BELOW_THRESHOLD'
        records.append({'image_id':image['image_id'],'split':image['split'],'category':category,
            'accepted':accepted,'selected_iou':selected_iou,
            'top_iou':float(top['candidate_iou_diagnostic']) if top else None,
            'top_boundary_score':float(top['quality_score']) if top else None,
            'best_retained_iou':float(image['best_generated_iou_diagnostic']),
            'best_good_boundary_score':max((float(r['quality_score']) for r in good),default=None),
            'retained_candidate_count':len(available),
            'recovery_stages':int(image['recovery_stages'])})
    with (root/'candidate_failure_decomposition.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    for split in ('development','validation'):
        subset=[r for r in records if r['split']==split]
        categories={key:sum(r['category']==key for r in subset) for key in sorted({r['category'] for r in subset})}
        a9=[r for r in decisions if r['split']==split and r['variant']=='A9-D']
        valid=[r for r in a9 if r['document_score'] and r['selected_candidate_iou_diagnostic']]
        scores=np.array([float(r['document_score']) for r in valid]);ious=np.array([float(r['selected_candidate_iou_diagnostic']) for r in valid])
        summary[split]={'images':len(subset),'category_counts':categories,
            'accurate_retained_candidate_but_rejected':sum(r['category'].startswith('REJECTED_GOOD') for r in subset),
            'good_candidate_below_boundary_threshold':sum(r['best_good_boundary_score'] is not None and r['best_good_boundary_score']<.5 and not r['accepted'] for r in subset),
            'document_score_vs_review_candidate_iou_correlation':float(np.corrcoef(scores,ious)[0,1]) if len(scores)>1 else None,
            'review_count_A9_D':sum(r['decision']=='REVIEW_REQUIRED' for r in a9)}
    summary['interpretation_limits']=[
        'Oracle uses retained deduplicated candidates, so its best IoU is a lower bound on all generated hypotheses.',
        'Ground truth is consulted only after inference; no candidate selection uses oracle IoU.',
        'Correlation is descriptive on observed positive images and cannot estimate negative false acceptance.']
    (root/'candidate_failure_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
