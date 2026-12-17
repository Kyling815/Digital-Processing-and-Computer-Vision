"""Deterministic oracle-corner rectification check; synthetic evidence only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.processing.homography import estimate_homography_dlt_robust, transform_points_safe
from src.utils.image_io import write_image


def ssim_gray(first: np.ndarray, second: np.ndarray) -> float:
    a,b=first.astype(np.float64),second.astype(np.float64)
    mu_a=cv2.GaussianBlur(a,(11,11),1.5); mu_b=cv2.GaussianBlur(b,(11,11),1.5)
    va=cv2.GaussianBlur(a*a,(11,11),1.5)-mu_a*mu_a
    vb=cv2.GaussianBlur(b*b,(11,11),1.5)-mu_b*mu_b
    cov=cv2.GaussianBlur(a*b,(11,11),1.5)-mu_a*mu_b
    c1,c2=(.01*255)**2,(.03*255)**2
    return float(np.mean(((2*mu_a*mu_b+c1)*(2*cov+c2))/((mu_a**2+mu_b**2+c1)*(va+vb+c2))))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='results/iteration3/synthetic')
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    page=np.full((420,300,3),245,np.uint8)
    cv2.putText(page,'ENGLISH DOCUMENT',(13,45),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),2)
    for y in range(85,370,24): cv2.line(page,(20,y),(270,y),(35,35,35),1)
    source=np.float32([[0,0],[299,0],[299,419],[0,419]])
    cases={
        'moderate':np.float32([[130,85],[445,65],[475,530],[100,540]]),
        'strong_perspective':np.float32([[190,75],[410,130],[500,520],[65,500]]),
        'rotation':np.float32([[340,45],[510,300],[155,525],[10,240]])}
    records=[]
    for name,target in cases.items():
        forward=cv2.getPerspectiveTransform(source,target)
        canvas=cv2.warpPerspective(page,forward,(600,600),borderValue=(60,60,60))
        inverse=estimate_homography_dlt_robust(target,source)
        restored=cv2.warpPerspective(canvas,inverse,(300,420),borderMode=cv2.BORDER_REPLICATE)
        control=np.float32([[75,105],[225,105],[150,210],[75,315],[225,315]])
        mapped=transform_points_safe(transform_points_safe(control,forward),inverse)
        margin=15
        ref=page[margin:-margin,margin:-margin]; got=restored[margin:-margin,margin:-margin]
        records.append({'case':name,'oracle_control_point_error_px':float(np.mean(np.linalg.norm(mapped-control,axis=1))),
                        'psnr_db':float(cv2.PSNR(ref,got)),
                        'ssim_gray':ssim_gray(cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY),cv2.cvtColor(got,cv2.COLOR_BGR2GRAY))})
        write_image(output/f'{name}_input.png',canvas);write_image(output/f'{name}_oracle.png',restored)
    report={'scope':'Synthetic oracle-corner geometry; no detector or independent real-world claim',
            'reference_alignment':'Known 300x420 source coordinates; 15-pixel interior crop',
            'cases':records}
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
