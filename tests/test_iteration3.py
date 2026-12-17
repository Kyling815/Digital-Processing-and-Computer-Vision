import cv2
import numpy as np
import pytest

from src.processing.detector import ImprovedDocumentDetector
from src.processing.homography import estimate_homography_dlt_robust, transform_points_safe
from src.processing.hough_detection import axial_mean, aligned_rho_distance
from src.processing.quality_aware import DocumentCandidate, make_context, rank_candidates, score_candidate
from src.processing.scanner import DocumentScanner
from src.evaluation.iteration3 import external_manifest_status
from src.utils.config import load_config


def scene():
    image = np.full((400,600,3), 55, np.uint8)
    points = np.array([[100,70],[510,90],[480,330],[90,315]], np.int32)
    cv2.fillConvexPoly(image,points,(235,235,235))
    for y in range(130,280,30): cv2.line(image,(150,y),(420,y),(70,70,70),2)
    return image, points.astype(np.float32)


def test_context_rounding_mapping():
    image,_=scene(); config=load_config()
    config['preprocessing']['max_dimension']=237
    context=make_context(image,config)
    point=np.array([[123.,81.]],np.float32)
    assert np.allclose(context.to_original(point),point/[context.scale_x,context.scale_y])
    assert context.working.shape[1]<=237


@pytest.mark.parametrize('bad', [None,np.zeros((0,0,3),np.uint8),np.zeros((50,60),np.uint8),np.zeros((50,60,3),np.float32)])
def test_invalid_a8_input(bad):
    result=ImprovedDocumentDetector(load_config()).detect(bad,'A8-R')
    assert result.reason_code=='INVALID_INPUT' and not result.success


def test_common_scoring_and_dedup_retains_stronger():
    image,points=scene(); context=make_context(image,load_config())
    weak=DocumentCandidate('a',points.copy(),'baseline','baseline')
    strong=DocumentCandidate('z',points.copy(),'lab','lab')
    score_candidate(weak,context,load_config()['a8'])
    score_candidate(strong,context,load_config()['a8'])
    assert 0<=weak.quality_score<=1 and weak.quality_score==strong.quality_score
    weak.quality_score=max(0,strong.quality_score-.1)
    assert rank_candidates([weak,strong])[0] is strong
    assert len(rank_candidates([weak,strong]))==1


def test_invalid_candidate_rejected():
    image,_=scene(); context=make_context(image,load_config())
    candidate=DocumentCandidate('bad',np.array([[1,1],[1,1],[4,4],[5,5]],np.float32),'x','x')
    score_candidate(candidate,context,load_config()['a8'])
    assert not candidate.geometric_validity and candidate.rejection_reason
    crossing=DocumentCandidate('cross',np.array([[20,20],[100,100],[20,100],[100,20]],np.float32),'x','x')
    score_candidate(crossing,context,load_config()['a8'])
    assert crossing.rejection_reason=='SELF_INTERSECTION_OR_NONCONVEX'


def test_a8_scan_and_blank_rejection():
    image,_=scene(); scanner=DocumentScanner()
    result=scanner.scan(image,detector='improved',variant='A8-R')
    assert result.success and result.corrected_image.size and result.binary_image.size
    assert result.detection_result.success and result.stage_runtimes_ms['detection']>0
    assert result.processing_time_ms >= result.stage_runtimes_ms['detection']
    blank=scanner.scan(np.zeros_like(image),detector='improved',variant='A8-R')
    assert not blank.success and blank.reason_code in {'NO_CANDIDATE','LOW_QUALITY_CANDIDATE'}


def test_quality_aware_recovery_and_rejection_policy():
    image,_=scene()
    ordinary=ImprovedDocumentDetector(load_config()).detect(image,'A8-R')
    assert ordinary.success and len(ordinary.diagnostics['stages'])==1
    config=load_config()
    config['a8']['weights']={'edge':0,'contrast':0,'geometry':0,'area':0}
    detector=ImprovedDocumentDetector(config)
    q=detector.detect(image,'A8-Q')
    r=detector.detect(image,'A8-R')
    assert q.reason_code=='LOW_QUALITY_CANDIDATE' and len(q.diagnostics['stages'])==1
    assert r.reason_code=='LOW_QUALITY_CANDIDATE' and len(r.diagnostics['stages'])>1


def test_robust_dlt_matches_opencv_and_rejects_invalid():
    source=np.array([[10,15],[200,20],[180,160],[20,170]],np.float64)
    destination=np.array([[0,0],[299,0],[299,199],[0,199]],np.float64)
    h=estimate_homography_dlt_robust(source,destination)
    assert np.allclose(transform_points_safe(source,h),destination,atol=1e-4)
    with pytest.raises(ValueError): estimate_homography_dlt_robust(source,np.full((4,2),1.0))
    with pytest.raises(ValueError): estimate_homography_dlt_robust(source,np.array([[0,0],[1,0],[np.nan,1],[0,1]]))
    with pytest.raises(ValueError): transform_points_safe(source,np.array([[1,0,0],[0,1,0],[0,0,0]],float))


def test_hough_axial_wraparound():
    mean=axial_mean(np.deg2rad(1),np.deg2rad(179))
    assert min(mean,np.pi-mean)<np.deg2rad(2)
    assert aligned_rho_distance((10,0),(-10,np.pi))<1e-8


def test_scanner_failure_propagation(monkeypatch):
    import src.processing.scanner as scanner_module
    image,_=scene()
    def fail(*args,**kwargs): raise ValueError('controlled failure')
    with monkeypatch.context() as patch:
        patch.setattr(scanner_module,'rectify',fail)
        result=DocumentScanner().scan(image,detector='improved',variant='A8-R')
        assert result.reason_code=='DEGENERATE_HOMOGRAPHY' and not result.success
    with monkeypatch.context() as patch:
        patch.setattr(scanner_module,'enhance',fail)
        result=DocumentScanner().scan(image,detector='improved',variant='A8-R')
        assert result.reason_code=='ENHANCEMENT_FAILED' and not result.success


def test_external_manifest_pending_without_data(tmp_path):
    assert external_manifest_status(tmp_path/'manifest.csv')['status']=='PENDING DATA'
