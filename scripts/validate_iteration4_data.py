"""Validate real-data labels, files, and split disjointness before evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


HEADERS={'image_id','image_path','label','source','category','scene_id','object_id',
         'annotation_verified','verified_english','corners'}
SPLITS=('negative_development','negative_validation','external_test')
POSITIVE_TARGETS={'normal_document':15,'complex_background':10,
                  'perspective_distortion':10,'uneven_illumination_shadow':10,
                  'partial_occlusion':5}
NEGATIVE_CATEGORIES=('screen','packaging_box','framed_rectangle','wall_sign','table_surface')


def validate(root:Path)->dict:
    reports={};all_ids=set();all_hashes=set();errors=[];warnings=[]
    scene_splits={};object_splits={};source_group_splits={};perceptual=[]
    project_hashes={hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path('data/processed').glob('*/images/*.jpg')}
    for split in SPLITS:
        path=root/f'{split}.csv'
        if not path.exists():
            reports[split]={'status':'PENDING DATA','reason':'manifest missing'};continue
        with path.open(encoding='utf-8',newline='') as handle:
            reader=csv.DictReader(handle)
            if not reader.fieldnames or not HEADERS.issubset(reader.fieldnames):
                reports[split]={'status':'INVALID','reason':'required columns missing'};continue
            rows=list(reader)
        if not rows:
            reports[split]={'status':'PENDING DATA','reason':'no verified images'};continue
        labels=[];categories=[]
        for row in rows:
            image_id=row['image_id'];labels.append(row['label']);categories.append(row['category'])
            if not image_id or image_id in all_ids:errors.append(f'{split}/{image_id}: duplicate or missing ID')
            all_ids.add(image_id)
            if row['label'] not in {'document','non_document','ambiguous'}:errors.append(f'{split}/{image_id}: invalid label')
            if split.startswith('negative') and row['label']!='non_document':errors.append(f'{split}/{image_id}: expected non_document')
            if row['annotation_verified']!='1':errors.append(f'{split}/{image_id}: unverified label')
            if not row['source'].strip() or not row['category'].strip():errors.append(f'{split}/{image_id}: missing provenance/category')
            checks=[('scene_id',scene_splits),('object_id',object_splits)]
            if 'source_group_id' in row:checks.append(('source_group_id',source_group_splits))
            for field,seen in checks:
                value=row[field].strip()
                if not value:errors.append(f'{split}/{image_id}: missing {field}')
                elif value in seen and seen[value]!=split:errors.append(f'{split}/{image_id}: {field} overlaps {seen[value]}')
                else:seen[value]=split
            image_path=Path(row['image_path'])
            if not image_path.is_absolute():image_path=root/image_path
            resolved=image_path.resolve()
            if not image_path.exists():errors.append(f'{split}/{image_id}: missing image');continue
            if any(part in {'testDataset','processed'} for part in resolved.parts):errors.append(f'{split}/{image_id}: overlaps project dataset path')
            digest=hashlib.sha256(image_path.read_bytes()).hexdigest()
            if 'image_sha256' in row and row['image_sha256']!=digest:
                errors.append(f'{split}/{image_id}: recorded image SHA256 mismatch')
            if 'reviewer' in row and (not row['reviewer'].strip() or not row.get('reviewed_at','').strip()):
                errors.append(f'{split}/{image_id}: missing reviewer or review timestamp')
            if digest in all_hashes:errors.append(f'{split}/{image_id}: duplicate image content')
            if digest in project_hashes:errors.append(f'{split}/{image_id}: exact copy of processed SmartDoc image')
            all_hashes.add(digest)
            image=cv2.imdecode(np.fromfile(str(image_path),np.uint8),cv2.IMREAD_COLOR)
            if image is None:errors.append(f'{split}/{image_id}: unreadable image');continue
            gray=cv2.cvtColor(cv2.resize(image,(9,8)),cv2.COLOR_BGR2GRAY)
            dhash=(gray[:,1:]>gray[:,:-1]).flatten()
            for prior_split,prior_id,prior_hash in perceptual:
                if int(np.count_nonzero(dhash!=prior_hash))<=3:
                    warnings.append(f'{split}/{image_id}: visually near {prior_split}/{prior_id}; verify independence')
            perceptual.append((split,image_id,dhash))
            if row['label']=='document':
                if (row.get('language_reviewed')!='1' or not row.get('language_script','').strip()):
                    errors.append(f'{split}/{image_id}: language/script unverified')
                if row['verified_english']=='1' and row.get('language_script','').lower()!='english':
                    errors.append(f'{split}/{image_id}: inconsistent English subgroup flag')
                try:
                    corners=np.asarray(json.loads(row['corners']),float)
                    if (corners.shape!=(4,2) or not np.isfinite(corners).all() or
                        not cv2.isContourConvex(corners.astype(np.float32)) or
                        cv2.contourArea(corners.astype(np.float32))<=0 or
                        np.any(corners[:,0]<0) or np.any(corners[:,0]>=image.shape[1]) or
                        np.any(corners[:,1]<0) or np.any(corners[:,1]>=image.shape[0])):
                        raise ValueError()
                except (ValueError,TypeError):errors.append(f'{split}/{image_id}: invalid corners')
            elif row['corners'].strip():errors.append(f'{split}/{image_id}: non-positive row has corners')
        target={'negative_development':{'non_document':30},
                'negative_validation':{'non_document':20},
                'external_test':{'document':50,'non_document':15}}[split]
        missing={label:required-labels.count(label) for label,required in target.items()
                 if labels.count(label)<required}
        if any(labels.count(label)>required for label,required in target.items()):
            errors.append(f'{split}: exceeds authorized label quota')
        if split=='external_test':
            required_categories=POSITIVE_TARGETS
            category_counts=Counter(row['category'] for row in rows if row['label']=='document')
        else:
            required_categories={category:6 if split=='negative_development' else 4
                                 for category in NEGATIVE_CATEGORIES}
            category_counts=Counter(row['category'] for row in rows if row['label']=='non_document')
        missing_categories={category:required-category_counts[category]
                            for category,required in required_categories.items()
                            if category_counts[category]<required}
        if split=='external_test':
            negative_categories=Counter(row['category'] for row in rows if row['label']=='non_document')
            missing_categories.update({f'negative:{category}':3-negative_categories[category]
                                       for category in NEGATIVE_CATEGORIES
                                       if negative_categories[category]<3})
        reports[split]={'status':'PENDING DATA' if missing or missing_categories else 'CHECKED','count':len(rows),
            'labels':{label:labels.count(label) for label in sorted(set(labels))},
            'missing_to_target':missing,'missing_categories':missing_categories}
    status='INVALID' if errors else 'PENDING DATA' if any(r['status']!='CHECKED' for r in reports.values()) else 'READY'
    return {'status':status,'splits':reports,'errors':errors,'near_duplicate_warnings':warnings}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='external')
    args=parser.parse_args();report=validate(Path(args.root))
    print(json.dumps(report,indent=2));return 0 if report['status']=='READY' else 2


if __name__=='__main__':raise SystemExit(main())
