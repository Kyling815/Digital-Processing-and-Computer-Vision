"""Controlled synthetic blank rectangle and printed page; not real negatives."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.processing.detector import ImprovedDocumentDetector
from src.utils.config import load_config


def main():
    blank=np.full((400,600,3),50,np.uint8)
    cv2.rectangle(blank,(100,75),(500,330),(230,230,230),-1)
    printed=blank.copy()
    for y in range(110,280,25):cv2.putText(printed,'English document text',(130,y),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1)
    detector=ImprovedDocumentDetector(load_config('configs/final_a9.yaml'))
    report={'scope':'controlled synthetic tests only; not real-negative calibration','cases':{}}
    for name,image in (('blank_rectangle_non_document',blank),('printed_page_positive',printed)):
        report['cases'][name]={}
        for variant in ('A7','A8-R','A9-D','A9-S','A9-E'):
            result=detector.detect(image,variant)
            report['cases'][name][variant]={'decision':result.diagnostics.get('decision','ACCEPT' if result.success else 'REJECT'),
                'status':result.reason_code or 'SUCCESS','boundary_quality':result.diagnostics.get('boundary_quality',result.confidence),
                'document_score':result.diagnostics.get('document_score')}
    path=Path('results/iteration4/synthetic_controls.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
