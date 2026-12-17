"""Cheap, non-OCR evidence of organized interior marks for A9."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

from .corner_detection import order_corners


@dataclass
class DocumentEvidence:
    score: float
    component_count: int
    occupied_fraction: float
    text_band_count: int
    polarity: str
    warp_width: int
    warp_height: int

    def diagnostics(self) -> dict:
        return asdict(self)


def _features(gray: np.ndarray, polarity: str) -> tuple[float, int, float, int]:
    flag=cv2.THRESH_BINARY_INV if polarity=='dark_marks' else cv2.THRESH_BINARY
    _,binary=cv2.threshold(gray,0,255,flag+cv2.THRESH_OTSU)
    h,w=binary.shape
    margin=max(2,int(.04*min(h,w)))
    region=binary[margin:h-margin,margin:w-margin]
    if region.size==0:return 0.0,0,0.0,0
    occupied=float(np.mean(region>0))
    count,_,stats,centroids=cv2.connectedComponentsWithStats(region,8)
    valid=[]
    for index in range(1,count):
        x,y,cw,ch,area=map(int,stats[index])
        aspect=cw/max(ch,1)
        if 2<=area<=.012*region.size and 2<=ch<=.12*region.shape[0] and .12<=aspect<=8 and cw<.7*region.shape[1]:
            valid.append((float(centroids[index,0]),float(centroids[index,1])))
    # Count occupied text rows after grouping component centers into coarse bands.
    band_height=max(6,int(.08*region.shape[0]))
    bands=len({int(y//band_height) for _,y in valid})
    count_score=float(np.clip(len(valid)/25,0,1))
    bands_score=float(np.clip((bands-1)/3,0,1))
    occupancy_score=float(np.clip(occupied/.04,0,1)) if .002<=occupied<=.45 else 0.0
    score=float(.5*count_score+.3*bands_score+.2*occupancy_score)
    return score,len(valid),occupied,bands


def document_evidence(image: np.ndarray, corners: np.ndarray, max_dimension: int = 320) -> DocumentEvidence:
    points=order_corners(np.asarray(corners,np.float32))
    widths=[np.linalg.norm(points[1]-points[0]),np.linalg.norm(points[2]-points[3])]
    heights=[np.linalg.norm(points[3]-points[0]),np.linalg.norm(points[2]-points[1])]
    width=max(2,int(round(max(widths))));height=max(2,int(round(max(heights))))
    scale=min(1.0,max_dimension/max(width,height))
    width=max(16,int(round(width*scale)));height=max(16,int(round(height*scale)))
    destination=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    matrix=cv2.getPerspectiveTransform(points,destination)
    warped=cv2.warpPerspective(image,matrix,(width,height),flags=cv2.INTER_AREA)
    gray=cv2.cvtColor(warped,cv2.COLOR_BGR2GRAY) if warped.ndim==3 else warped
    options=[(*_features(gray,polarity),polarity) for polarity in ('dark_marks','light_marks')]
    score,count,occupied,bands,polarity=max(options,key=lambda x:(x[0],-x[2],x[4]))
    return DocumentEvidence(score,count,occupied,bands,polarity,width,height)
