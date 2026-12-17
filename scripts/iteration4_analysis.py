"""Post-inference failure taxonomy and positive-only risk/coverage analysis."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='results/iteration4')
    args=parser.parse_args();root=Path(args.root)
    rows=[]
    for phase in ('development','historical'):
        path=root/phase/'per_image.csv'
        if path.exists():
            with path.open(encoding='utf-8',newline='') as handle:rows+=list(csv.DictReader(handle))
    report={};curve=[]
    for split in ('development','validation','test'):
        selected=[r for r in rows if r['split']==split]
        if not selected:continue
        by={(r['image_id'],r['variant']):r for r in selected}
        ids=sorted({r['image_id'] for r in selected})
        outcome={}
        for variant in ('A8-R','A9-D','A9-S','A9-E'):
            corrected=harmful=0
            for image_id in ids:
                a,b=by[image_id,'A7'],by[image_id,variant]
                if float(a['iou'])<.9 and float(b['iou'])>=.9:corrected+=1
                if float(a['iou'])>=.9 and float(b['iou'])<.9:harmful+=1
            outcome[variant]={'corrected_vs_A7':corrected,'lost_vs_A7':harmful}
        a9=[r for r in selected if r['variant']=='A9-D']
        review=[r for r in a9 if r['decision']=='REVIEW_REQUIRED']
        report[split]={'images':len(ids),'paired_outcomes':outcome,
            'A9_D_review_count':len(review),
            'A9_D_review_candidate_iou_ge_90':sum(r['selected_candidate_iou_diagnostic'] and float(r['selected_candidate_iou_diagnostic'])>=.9 for r in review),
            'A9_D_review_candidate_iou_lt_90':sum(r['selected_candidate_iou_diagnostic'] and float(r['selected_candidate_iou_diagnostic'])<.9 for r in review),
            'A9_S_E_identical_decisions_and_iou':all(
                by[image_id,'A9-S']['decision']==by[image_id,'A9-E']['decision'] and
                abs(float(by[image_id,'A9-S']['iou'])-float(by[image_id,'A9-E']['iou']))<1e-8 for image_id in ids)}
        if split=='validation':
            for threshold in (.1,.2,.35,.5,.7):
                kept=[r for r in a9 if r['selected_candidate_iou_diagnostic'] and
                      float(r['document_score'])>=threshold and float(r['boundary_quality'])>=.5]
                curve.append({'variant':'A9-D','posthoc_document_threshold':threshold,
                    'accepted_positive':len(kept),'total_positive':len(a9),
                    'coverage':len(kept)/len(a9),
                    'selective_risk_iou_90':sum(float(r['selected_candidate_iou_diagnostic'])<.9 for r in kept)/len(kept) if kept else None,
                    'note':'positive-only posthoc filter; not a rerun or real-negative calibration'})
    (root/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (root/'validation_positive_risk_coverage.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(curve[0]));writer.writeheader();writer.writerows(curve)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
