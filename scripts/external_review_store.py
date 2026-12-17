"""Candidate intake and durable human-review decisions for external data."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'external'
SOURCES = {
    'openimages': 'openimages_candidates.csv',
    'mendeley': 'mendeley_candidates.csv',
    'self': 'self_collected_candidates.csv',
}
REVIEWS_NAME = 'reviews.json'
NEGATIVE_CATEGORIES = ('screen', 'packaging_box', 'framed_rectangle', 'wall_sign', 'table_surface')
POSITIVE_CATEGORIES = ('normal_document', 'complex_background', 'perspective_distortion',
                       'uneven_illumination_shadow', 'partial_occlusion')
EXCLUSION_REASONS = (
    'non_english', 'not_planar_paper', 'target_paper_present', 'ambiguous_boundary',
    'incorrect_publisher_corners', 'duplicate_or_group_overlap', 'unreadable_image',
    'wrong_condition_category', 'other',
)


def read_candidates(root: Path = ROOT) -> list[dict]:
    result = []
    seen = set()
    for source, name in SOURCES.items():
        path = root / 'acquisition' / name
        if not path.is_file():
            continue
        with path.open(encoding='utf-8', newline='') as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                image_id = row.get('image_id', '').strip()
                if not image_id or image_id in seen:
                    raise ValueError(f'Duplicate or missing candidate image ID: {image_id}')
                seen.add(image_id)
                row['_source_key'] = source
                row['_selection_order'] = index
                result.append(row)
    return result


def read_reviews(root: Path = ROOT) -> dict[str, dict]:
    path = root / 'acquisition' / REVIEWS_NAME
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Review ledger must be a JSON object keyed by image ID')
    return data


def _checked_corners(encoded: str, width: int, height: int) -> list[list[float]]:
    try:
        points = np.asarray(json.loads(encoded), np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError('Corners must be JSON [[TL],[TR],[BR],[BL]]') from exc
    if (points.shape != (4, 2) or not np.isfinite(points).all() or
        not cv2.isContourConvex(points.astype(np.float32)) or
        cv2.contourArea(points.astype(np.float32)) <= 0 or
        np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width) or
        np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height)):
        raise ValueError('Corners must be a convex in-bounds quadrilateral')
    return points.tolist()


def validate_decision(candidate: dict, decision: dict, root: Path = ROOT) -> dict:
    """Validate an explicitly submitted decision; never infer human checks."""
    image_id = candidate['image_id']
    image_path = root / candidate['image_path']
    if not image_path.is_file():
        raise ValueError(f'Image missing: {image_id}')
    raw = image_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != candidate['sha256']:
        raise ValueError(f'Image hash changed since acquisition: {image_id}')
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Image unreadable: {image_id}')
    reviewer = str(decision.get('reviewer', '')).strip()
    if not reviewer or not decision.get('visual_check'):
        raise ValueError('Reviewer name and explicit visual check are required')
    status = decision.get('status')
    if status not in {'accepted', 'excluded'}:
        raise ValueError('Decision must be accepted or excluded')
    label = decision.get('label')
    if label not in {'document', 'non_document', 'ambiguous'}:
        raise ValueError('Confirm document, non_document, or ambiguous label')
    category = str(decision.get('category', '')).strip()
    note = str(decision.get('note', '')).strip()
    if not category or not note:
        raise ValueError('Condition category and review note are required')
    if status == 'excluded':
        reason = decision.get('exclusion_reason')
        if reason not in EXCLUSION_REASONS:
            raise ValueError('Select an exclusion reason')
        if label == 'document' and reason == 'non_english':
            raise ValueError('Language alone is not an exclusion in the multilingual protocol')
        return {
            'image_id': image_id, 'candidate_sha256': digest, 'status': status,
            'label': label, 'category': category, 'exclusion_reason': reason,
            'verified_english': False, 'corner_verified': False,
            'whole_image_negative_checked': bool(decision.get('whole_image_negative_checked')),
            'corners': None, 'scene_id': str(decision.get('scene_id', '')).strip(),
            'object_id': str(decision.get('object_id', '')).strip(),
            'source_group_id': str(decision.get('source_group_id', '')).strip(),
            'reviewer': reviewer, 'reviewed_at': datetime.now(timezone.utc).isoformat(),
            'visual_check': True, 'note': note,
        }
    # Earlier English-only triage is reversible under the authorized multilingual
    # geometric protocol. It remains a visible warning in the review interface.
    expected = candidate['proposed_label']
    if label != expected:
        raise ValueError(f'Candidate was selected as {expected}; exclude a changed-label case')
    allowed = POSITIVE_CATEGORIES if label == 'document' else NEGATIVE_CATEGORIES
    if candidate['_source_key'] != 'self' and category not in allowed:
        raise ValueError(f'Condition category must be one of: {", ".join(allowed)}')
    scene_id = str(decision.get('scene_id', '')).strip()
    object_id = str(decision.get('object_id', '')).strip()
    source_group_id = str(decision.get('source_group_id', '')).strip()
    if not all((scene_id, object_id, source_group_id)):
        raise ValueError('Physical scene, object, and source group IDs are required')
    corners = None
    verified_english = False
    corner_verified = False
    negative_checked = False
    if label == 'document':
        verified_english = bool(decision.get('verified_english'))
        corner_verified = bool(decision.get('corner_verified'))
        language_script = str(decision.get('language_script', '')).strip()
        language_reviewed = bool(decision.get('language_reviewed'))
        if not language_reviewed or not language_script or not corner_verified:
            raise ValueError('Confirm actual language/script and visually checked four corners')
        if verified_english and language_script.lower() != 'english':
            raise ValueError('English flag requires language_script=English')
        corners = _checked_corners(str(decision.get('corners', '')),
                                   image.shape[1], image.shape[0])
    else:
        negative_checked = bool(decision.get('whole_image_negative_checked'))
        if not negative_checked:
            raise ValueError('Confirm the whole image contains no target paper document')
        if str(decision.get('corners', '')).strip():
            raise ValueError('Negative candidates must not have corners')
    return {
        'image_id': image_id, 'candidate_sha256': digest, 'status': status,
        'label': label, 'category': category, 'exclusion_reason': '',
        'verified_english': verified_english, 'corner_verified': corner_verified,
        'language_script': language_script if label == 'document' else '',
        'language_reviewed': language_reviewed if label == 'document' else False,
        'whole_image_negative_checked': negative_checked, 'corners': corners,
        'scene_id': scene_id, 'object_id': object_id,
        'source_group_id': source_group_id, 'reviewer': reviewer,
        'reviewed_at': datetime.now(timezone.utc).isoformat(),
        'visual_check': True, 'note': note,
    }


def save_decision(candidate: dict, decision: dict, root: Path = ROOT) -> dict:
    reviewed = validate_decision(candidate, decision, root)
    ledger = read_reviews(root)
    ledger[candidate['image_id']] = reviewed
    path = root / 'acquisition' / REVIEWS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='reviews_', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
            json.dump(ledger, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return reviewed


def progress(candidates: list[dict], reviews: dict[str, dict]) -> dict:
    primary = [row for row in candidates if row['candidate_role'] == 'primary']
    reserves = [row for row in candidates if row['candidate_role'] == 'reserve']
    status = lambda row: reviews.get(row['image_id'], {}).get('status', 'pending')
    return {
        'primary_total': len(primary),
        'primary_accepted': sum(status(row) == 'accepted' for row in primary),
        'primary_excluded': sum(status(row) == 'excluded' for row in primary),
        'primary_pending': sum(status(row) == 'pending' for row in primary),
        'reserve_total': len(reserves),
        'reserve_accepted': sum(status(row) == 'accepted' for row in reserves),
        'reserve_excluded': sum(status(row) == 'excluded' for row in reserves),
        'reserve_pending': sum(status(row) == 'pending' for row in reserves),
        'preliminary_non_english_exclusions': sum(
            row['candidate_role'] == 'excluded_visual_triage' for row in candidates),
        'human_exclusion_reasons': dict(Counter(
            review['exclusion_reason'] for review in reviews.values()
            if review.get('status') == 'excluded' and review.get('exclusion_reason'))),
    }
