"""CLI entrypoint for explicit review decisions; shares the UI's durable ledger."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.external_review_store import (EXCLUSION_REASONS, ROOT, read_candidates,
                                           save_decision)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--image-id', required=True)
    parser.add_argument('--decision', choices=('accept', 'exclude'), required=True)
    parser.add_argument('--label', choices=('document', 'non_document', 'ambiguous'), required=True)
    parser.add_argument('--reviewer', required=True)
    parser.add_argument('--category', required=True)
    parser.add_argument('--scene-id', default='')
    parser.add_argument('--object-id', default='')
    parser.add_argument('--source-group-id', default='')
    parser.add_argument('--english-verified', action='store_true')
    parser.add_argument('--language-script', default='')
    parser.add_argument('--language-reviewed', action='store_true')
    parser.add_argument('--corner-verified', action='store_true')
    parser.add_argument('--negative-absence-checked', action='store_true')
    parser.add_argument('--corners', help='JSON [[TL],[TR],[BR],[BL]] in original-image pixels')
    parser.add_argument('--accept-proposed-corners', action='store_true')
    parser.add_argument('--exclusion-reason', choices=EXCLUSION_REASONS)
    parser.add_argument('--note', required=True)
    parser.add_argument('--acknowledge-visual-check', action='store_true', required=True)
    args = parser.parse_args()
    matches = [row for row in read_candidates(ROOT) if row['image_id'] == args.image_id]
    if len(matches) != 1:
        raise ValueError('Image ID must match exactly one candidate')
    candidate = matches[0]
    if args.corners and args.accept_proposed_corners:
        raise ValueError('Choose explicit corners or publisher corners')
    corners = (candidate.get('corners', '') if args.accept_proposed_corners else args.corners or '')
    reviewed = save_decision(candidate, {
        'status': 'accepted' if args.decision == 'accept' else 'excluded',
        'label': args.label, 'category': args.category, 'reviewer': args.reviewer,
        'scene_id': args.scene_id, 'object_id': args.object_id,
        'source_group_id': args.source_group_id,
        'verified_english': args.english_verified,
        'language_script': args.language_script,
        'language_reviewed': args.language_reviewed,
        'corner_verified': args.corner_verified,
        'whole_image_negative_checked': args.negative_absence_checked,
        'corners': corners if args.label == 'document' else '',
        'exclusion_reason': args.exclusion_reason or '',
        'note': args.note, 'visual_check': args.acknowledge_visual_check,
    }, ROOT)
    print(json.dumps({'image_id': reviewed['image_id'], 'status': reviewed['status'],
                      'reviewer': reviewed['reviewer'], 'reviewed_at': reviewed['reviewed_at']}))


if __name__ == '__main__':
    main()
