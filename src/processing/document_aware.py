"""A9 document-aware decisions; A8 detector and boundary score remain unchanged."""
from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import numpy as np

from .detector import DetectionResult
from .document_evidence import document_evidence
from .quality_aware import detect_a8


def detect_a9(image: np.ndarray, config: dict, variant: str) -> DetectionResult:
    if variant not in {'A9-D','A9-S','A9-E'}:raise ValueError(f'Unknown A9 variant: {variant}')
    started=perf_counter();a9cfg=config.get('a9',{})
    top_k=max(1,min(10,int(a9cfg.get('top_k',3))))
    minimum_boundary=float(a9cfg.get('minimum_boundary_quality',.50))
    minimum_document=float(a9cfg.get('minimum_document_evidence',.35))
    replacement_margin=float(a9cfg.get('replacement_margin',.08))
    if not (0<=minimum_boundary<=1 and 0<=minimum_document<=1 and 0<=replacement_margin<=1):
        raise ValueError('Invalid A9 thresholds')
    cfg=deepcopy(config);cfg.setdefault('a8',{})['diagnostic_all_candidates']=True
    if variant=='A9-E':cfg['a8']['cache_lab_polarities']=True
    reference=detect_a8(image,cfg,'A8-R')
    if reference.reason_code=='INVALID_INPUT':
        reference.diagnostics['variant']=variant
        return reference
    working=reference.debug_images['resized']
    boundary_stage_ms={key:float(value) for key,value in reference.diagnostics.get('stage_runtimes_ms',{}).items()}
    scale_x=image.shape[1]/working.shape[1];scale_y=image.shape[0]/working.shape[0]
    evidence_ms=0.0;warp_count=0;scored={}
    def assess(result):
        nonlocal evidence_ms,warp_count
        for candidate in result.diagnostics.get('ranked_candidates',[])[:top_k]:
            key=tuple(np.asarray(candidate['corners_working']).flatten().round(1))
            if key not in scored:
                t=perf_counter()
                evidence=document_evidence(working,np.asarray(candidate['corners_working'],np.float32),
                                           max_dimension=int(a9cfg.get('preliminary_max_dimension',320)))
                evidence_ms+=(perf_counter()-t)*1000;warp_count+=1
                scored[key]={**candidate,'document_evidence':evidence.diagnostics(),
                             'boundary_quality':candidate['quality_score'],
                             'document_score':evidence.score}
        return list(scored.values())
    candidates=assess(reference)
    recovery_invoked=False
    def combined(c):return .65*c['boundary_quality']+.35*c['document_score']
    def eligible(c):return c['boundary_quality']>=minimum_boundary and c['document_score']>=minimum_document
    ranked=sorted(candidates,key=lambda c:(-combined(c),-c['boundary_quality'],c['id']))
    reference_selected=reference.diagnostics.get('selected_candidate') or {}
    original=next((c for c in candidates if c['id']==reference_selected.get('id')),None)
    if original is None and ranked:original=ranked[0]
    # A9-S alone may spend one extra bounded recovery pass when interior evidence is weak.
    if (variant in {'A9-S','A9-E'} and original is not None and not eligible(original) and
        original['document_score']>=float(a9cfg.get('min_document_for_recovery',.10)) and
        int(a9cfg.get('max_recovery_passes',1))>0):
        cfg['a8']['force_recovery']=True
        cfg['a8']['max_recovery_stages']=int(a9cfg.get('max_recovery_stages',2))
        recovered=detect_a8(image,cfg,'A8-R')
        for key,value in recovered.diagnostics.get('stage_runtimes_ms',{}).items():
            boundary_stage_ms[key]=boundary_stage_ms.get(key,0.0)+float(value)
        recovery_invoked=True
        candidates=assess(recovered)
        ranked=sorted(candidates,key=lambda c:(-combined(c),-c['boundary_quality'],c['id']))
    if variant=='A9-D':
        selected=ranked[0] if ranked else None
    else:
        selected=original
        challengers=[c for c in ranked if eligible(c) and c is not original]
        if challengers and (selected is None or not eligible(selected) and combined(challengers[0])>=combined(selected)+replacement_margin):
            selected=challengers[0]
    if selected is None:decision='REJECT';reason='NO_CANDIDATE'
    elif eligible(selected):decision='ACCEPT';reason=None
    else:decision='REVIEW_REQUIRED';reason='REVIEW_REQUIRED'
    corners=(np.asarray(selected['corners_working'],np.float32)*np.array([scale_x,scale_y],np.float32)) if decision=='ACCEPT' else None
    elapsed_ms=(perf_counter()-started)*1000
    stage_runtimes={f'boundary_{key}':value for key,value in boundary_stage_ms.items()}
    stage_runtimes['document_evidence']=evidence_ms
    stage_runtimes['document_selection_and_overhead']=max(0.0,elapsed_ms-sum(stage_runtimes.values()))
    diagnostics={'variant':variant,'decision':decision,'boundary_quality':selected['boundary_quality'] if selected else None,
        'document_evidence':selected['document_evidence'] if selected else None,
        'document_score':selected['document_score'] if selected else None,
        'selected_candidate':selected,'ranked_candidates':ranked[:top_k],
        'recovery_stages':reference.diagnostics.get('stages',[]),
        'extra_recovery_invoked':recovery_invoked,'preliminary_warp_count':warp_count,
        'document_evidence_runtime_ms':evidence_ms,
        'boundary_detection_runtime_ms':reference.processing_time_ms,
        'stage_runtimes_ms':stage_runtimes,
        'reference_a8_status':reference.reason_code or 'SUCCESS'}
    return DetectionResult(decision=='ACCEPT',corners=corners,method=selected['method'] if selected else None,
        confidence=selected['boundary_quality'] if selected else 0.0,
        candidate_count=reference.candidate_count,processing_time_ms=(perf_counter()-started)*1000,
        reason_code=reason,debug_images=reference.debug_images,diagnostics=diagnostics)
