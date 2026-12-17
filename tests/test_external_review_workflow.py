"""Integrity gates for human review and fixed-category reserve replacement."""
from __future__ import annotations

import csv
import hashlib
import json
import sys

import cv2
import numpy as np
import pytest

from scripts.external_review_store import read_reviews, save_decision
from scripts.prepare_external_manifests import build
from scripts.validate_iteration4_data import validate
from scripts import import_self_collected_external


def _candidate(root, image_id, role):
    image = np.full((64, 80, 3), 255, np.uint8)
    image[10:30, 10:30] = sum(image_id.encode()) % 200
    ok, encoded = cv2.imencode('.jpg', image)
    assert ok
    raw = encoded.tobytes()
    image_path = root / f'{image_id}.jpg'
    image_path.write_bytes(raw)
    return {
        'image_id': image_id, 'image_path': image_path.name,
        'sha256': hashlib.sha256(raw).hexdigest(), 'candidate_role': role,
        'proposed_label': 'document', 'proposed_split': 'external_test',
        'category': 'normal_document', 'source': 'mendeley',
        'license_url': 'https://creativecommons.org/licenses/by/4.0/',
        'original_landing_url': 'https://data.mendeley.com/datasets/x3nm4cxr83/3',
        '_source_key': 'mendeley',
    }


def _decision(status, group):
    return {
        'status': status, 'label': 'document', 'category': 'normal_document',
        'reviewer': 'Fixture Reviewer', 'visual_check': True,
        'note': 'Inspected fixture image and publisher corners',
        'scene_id': group, 'object_id': group, 'source_group_id': group,
        'verified_english': True, 'corner_verified': True,
        'language_script': 'English', 'language_reviewed': True,
        'corners': '[[5,5],[70,5],[70,50],[5,50]]',
        'exclusion_reason': 'incorrect_publisher_corners' if status == 'excluded' else '',
    }


def test_review_requires_explicit_checks_and_survives_resume(tmp_path):
    candidate = _candidate(tmp_path, 'mendeley_fixture', 'primary')
    decision = _decision('accepted', 'group_one')
    decision['corner_verified'] = False
    with pytest.raises(ValueError, match='four corners'):
        save_decision(candidate, decision, tmp_path)
    assert read_reviews(tmp_path) == {}
    decision['corner_verified'] = True
    saved = save_decision(candidate, decision, tmp_path)
    assert read_reviews(tmp_path)[candidate['image_id']] == saved
    assert saved['corners'] == [[5.0, 5.0], [70.0, 5.0], [70.0, 50.0], [5.0, 50.0]]


def test_excluded_primary_is_replaced_only_by_reviewed_same_category_reserve(tmp_path):
    (tmp_path / 'acquisition').mkdir()
    primary = _candidate(tmp_path, 'mendeley_primary', 'primary')
    reserve = _candidate(tmp_path, 'mendeley_reserve', 'reserve')
    fields = [key for key in primary if not key.startswith('_')]
    with (tmp_path / 'acquisition/mendeley_candidates.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in (primary, reserve))
    save_decision(primary, _decision('excluded', 'group_one'), tmp_path)
    pending = build(tmp_path)
    assert pending['verified_positive_count'] == 0
    assert pending['condition_category_progress']['external_test:mendeley:normal_document']['missing'] == 15
    save_decision(reserve, _decision('accepted', 'group_two'), tmp_path)
    report = build(tmp_path)
    assert report['verified_positive_count'] == 1
    assert report['selected_primary_and_reserve'] == {'reserve': 1}
    with (tmp_path / 'external_test.csv').open(newline='', encoding='utf-8') as handle:
        selected = list(csv.DictReader(handle))
    assert [row['image_id'] for row in selected] == ['mendeley_reserve']
    assert json.loads(selected[0]['corners'])[0] == [5.0, 5.0]


def test_human_checked_non_english_paper_keeps_language_in_multilingual_manifest(tmp_path):
    (tmp_path / 'acquisition').mkdir()
    candidate = _candidate(tmp_path, 'mendeley_persian', 'primary')
    fields = [key for key in candidate if not key.startswith('_')]
    with (tmp_path / 'acquisition/mendeley_candidates.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({key: candidate[key] for key in fields})
    decision = _decision('accepted', 'physical_document_one')
    decision.update({'language_script': 'Persian', 'verified_english': False})
    save_decision(candidate, decision, tmp_path)
    report = build(tmp_path)
    assert report['verified_positive_count'] == 1
    with (tmp_path / 'external_test.csv').open(newline='', encoding='utf-8') as handle:
        selected = list(csv.DictReader(handle))
    assert selected[0]['language_script'] == 'Persian'
    assert selected[0]['verified_english'] == '0'
    validated = validate(tmp_path)
    assert validated['status'] == 'PENDING DATA'
    assert not any('language' in error.lower() for error in validated['errors'])


def test_self_import_can_resume_without_losing_prior_candidates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    photos = tmp_path / 'photos'
    photos.mkdir()
    for index in (1, 2):
        image = np.full((32, 32, 3), index * 70, np.uint8)
        ok, encoded = cv2.imencode('.jpg', image)
        assert ok
        (photos / f'{index}.jpg').write_bytes(encoded.tobytes())

    sheet = tmp_path / 'import.csv'
    fields = ('filename', 'proposed_split', 'proposed_label', 'category',
              'scene_id', 'object_id', 'source_group_id')

    def run_import(index, split):
        with sheet.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerow({'filename': f'{index}.jpg', 'proposed_split': split,
                             'proposed_label': 'non_document', 'category': 'screen',
                             'scene_id': f'scene_{index}', 'object_id': f'object_{index}',
                             'source_group_id': f'capture_{index}'})
        monkeypatch.setattr(sys, 'argv', ['import_self_collected_external.py',
                                         '--source-dir', str(photos), '--sheet', str(sheet)])
        import_self_collected_external.main()

    run_import(1, 'negative_development')
    run_import(2, 'negative_validation')
    with (tmp_path / 'external/acquisition/self_collected_candidates.csv').open(
            newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {row['proposed_split'] for row in rows} == {
        'negative_development', 'negative_validation'}
