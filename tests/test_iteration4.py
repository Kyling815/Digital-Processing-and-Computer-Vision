import cv2
import numpy as np
import csv

from src.processing.document_evidence import document_evidence
from src.processing.edge_detection import lab_b_foreground,lab_b_polarity_masks
from src.processing.detector import ImprovedDocumentDetector
from src.processing.scanner import DocumentScanner
from src.utils.config import load_config
from scripts.validate_iteration4_data import validate


def scenes():
    blank=np.full((400,600,3),50,np.uint8)
    points=np.float32([[100,75],[500,75],[500,330],[100,330]])
    cv2.fillConvexPoly(blank,points.astype(np.int32),(230,230,230))
    printed=blank.copy()
    for y in range(110,280,25):
        cv2.putText(printed,'English document text',(130,y),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1)
    return blank,printed,points


def test_document_evidence_distinguishes_controlled_blank_and_printed():
    blank,printed,points=scenes()
    a=document_evidence(blank,points)
    b=document_evidence(printed,points)
    assert a.score==0 and a.component_count==0
    assert b.score>a.score and b.component_count>=10
    assert b.warp_width<=320 and b.warp_height<=320


def test_a9_reviews_synthetic_non_document_rectangle():
    blank,_,_=scenes();detector=ImprovedDocumentDetector(load_config('configs/a9_development.yaml'))
    for variant in ('A9-D','A9-S'):
        result=detector.detect(blank,variant)
        assert not result.success and result.reason_code=='REVIEW_REQUIRED'
        assert result.diagnostics['decision']=='REVIEW_REQUIRED'
        assert result.diagnostics['document_score']==0
        assert result.diagnostics['preliminary_warp_count']<=6
        scan=DocumentScanner('configs/a9_development.yaml').scan(blank,detector='improved',variant=variant)
        assert not scan.success and scan.corrected_image is None


def test_a9_accepts_controlled_printed_page():
    _,printed,_=scenes();detector=ImprovedDocumentDetector(load_config('configs/a9_development.yaml'))
    for variant in ('A9-D','A9-S'):
        result=detector.detect(printed,variant)
        assert result.success and result.diagnostics['decision']=='ACCEPT'
        assert result.diagnostics['document_score']>=.35


def test_a9_blank_input_status():
    detector=ImprovedDocumentDetector(load_config())
    result=detector.detect(np.zeros((200,300,3),np.uint8),'A9-D')
    assert not result.success and result.reason_code in {'NO_CANDIDATE','REVIEW_REQUIRED'}


def test_cached_lab_masks_and_a9_e_decision_match():
    _,printed,_=scenes()
    masks=lab_b_polarity_masks(printed)
    assert np.array_equal(masks['inverse'],lab_b_foreground(printed,inverse=True))
    assert np.array_equal(masks['normal'],lab_b_foreground(printed,inverse=False))
    detector=ImprovedDocumentDetector(load_config('configs/final_a9.yaml'))
    standard=detector.detect(printed,'A9-S')
    efficient=detector.detect(printed,'A9-E')
    assert standard.success==efficient.success
    assert standard.reason_code==efficient.reason_code
    assert np.allclose(standard.corners,efficient.corners)


def test_real_data_protocol_reports_missing_manifests(tmp_path):
    report=validate(tmp_path)
    assert report['status']=='PENDING DATA'
    assert all(item['status']=='PENDING DATA' for item in report['splits'].values())


def test_external_validator_checks_target_counts_and_scene_independence(tmp_path):
    image=np.full((40,50,3),100,np.uint8)
    for name in ('one.png','two.png'):
        cv2.imwrite(str(tmp_path/name),image if name=='one.png' else image+1)
    fields=['image_id','image_path','label','source','category','scene_id','object_id',
            'annotation_verified','verified_english','corners']
    base={'label':'non_document','source':'manual camera capture','category':'rectangle',
          'scene_id':'same_scene','object_id':'same_object','annotation_verified':'1',
          'verified_english':'','corners':''}
    for split,name in [('negative_development','one.png'),('negative_validation','two.png')]:
        with (tmp_path/f'{split}.csv').open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
            writer.writerow({**base,'image_id':split,'image_path':name})
    report=validate(tmp_path)
    assert report['status']=='INVALID'
    assert report['splits']['negative_development']['missing_to_target']=={'non_document':29}
    assert any('scene_id overlaps' in issue for issue in report['errors'])
