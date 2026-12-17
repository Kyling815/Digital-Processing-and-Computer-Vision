"""Fixed development examples for qualitative review; no test-set tuning."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.improvement_v2 import load_samples, _ground_truth
from src.evaluation.metrics import polygon_iou
from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image, write_image


IDS=('background01_datasheet001_f0082','background04_datasheet003_f0021',
     'background04_letter001_f0076')


def panel(image:np.ndarray,caption:str,width:int=480,height:int=350)->np.ndarray:
    color=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR) if image.ndim==2 else image
    scale=min(width/color.shape[1],(height-35)/color.shape[0])
    resized=cv2.resize(color,None,fx=scale,fy=scale)
    output=np.full((height,width,3),245,np.uint8)
    x=(width-resized.shape[1])//2;y=35+(height-35-resized.shape[0])//2
    output[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
    cv2.putText(output,caption[:62],(10,24),cv2.FONT_HERSHEY_SIMPLEX,.52,(15,15,15),1)
    return output


def main():
    samples={s['image_id']:s for s in load_samples('data/processed') if s['split']=='development'}
    output=Path('results/final_validation/qualitative');output.mkdir(parents=True,exist_ok=True)
    records=[]
    for image_id in IDS:
        sample=samples[image_id];image=read_image(sample['image_path']);gt=_ground_truth(sample['annotation'])
        base=image.copy();cv2.polylines(base,[gt.astype(np.int32)],True,(255,0,0),4)
        panels=[panel(base,'Original; blue = ground truth')]
        row={'image_id':image_id,'scope':'development','panels':[]}
        for variant,config in (('A7','configs/frozen_a7.yaml'),('A8-R','configs/final_a8.yaml'),('A9-S','configs/final_a9.yaml')):
            result=DocumentScanner(config).scan(image,detector='improved',variant=variant)
            iou=polygon_iou(result.corners,gt) if result.corners is not None else 0.0
            overlay=image.copy();cv2.polylines(overlay,[gt.astype(np.int32)],True,(255,0,0),3)
            if result.corners is not None:cv2.polylines(overlay,[result.corners.astype(np.int32)],True,(0,0,255),3)
            panels.append(panel(overlay,f'{variant} boundary: {result.reason_code or "SUCCESS"}; IoU {iou:.3f}'))
            if result.success:panels.append(panel(result.corrected_image,f'{variant} color scan'))
            else:panels.append(panel(np.full((200,300,3),240,np.uint8),f'{variant}: no automatic scan'))
            row['panels'].append({'variant':variant,'status':result.reason_code or 'SUCCESS','iou':iou,
                                  'scan_completed':result.success})
        write_image(output/f'{image_id}.jpg',cv2.vconcat([cv2.hconcat(panels[:2]),
            cv2.hconcat(panels[2:4]),cv2.hconcat(panels[4:6]),
            cv2.hconcat([panels[6],panel(np.full((200,300,3),245,np.uint8),'Blue GT / red prediction')])]))
        records.append(row)
    (output/'manifest.json').write_text(json.dumps({'rubric':['boundary alignment','text legibility',
        'clipping','contrast','warp/enhancement artifacts'],'human_ratings':'NOT EXECUTED',
        'cases':records},indent=2),encoding='utf-8')
    print(output)


if __name__=='__main__':main()
