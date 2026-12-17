"""Make a browsable, read-only gallery ordered by review priority."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.external_review_store import ROOT, read_candidates, read_reviews


def main() -> None:
    rows = read_candidates(ROOT)
    reviews = read_reviews(ROOT)
    priority = {'primary': 0, 'reserve': 1, 'excluded_visual_triage': 2}
    cards = []
    for row in sorted(rows, key=lambda item: (priority.get(item['candidate_role'], 3),
                                              item['_source_key'], item['_selection_order'])):
        image_path = '../' + row['image_path']
        width, height = int(row['width']), int(row['height'])
        review = reviews.get(row['image_id'], {})
        points = review.get('corners') if review.get('status') == 'accepted' else None
        if points is None:
            points = json.loads(row['corners']) if row['corners'] else []
        polygon = (f'<polygon points="{html.escape(" ".join(f"{x},{y}" for x, y in points))}" '
                   'fill="none" stroke="#ff3333" stroke-width="10"/>') if points else ''
        artwork = (f'<svg viewBox="0 0 {width} {height}" role="img">'
                   f'<image href="{html.escape(image_path)}" width="{width}" height="{height}"/>'
                   f'{polygon}</svg>')
        detail = ' · '.join(html.escape(str(row[key])) for key in
                            ('image_id', 'proposed_split', 'category', 'candidate_role'))
        status = review.get('status', 'pending')
        reason = review.get('exclusion_reason', '')
        cards.append(f'<article>{artwork}<p>{detail}</p><p>Review: {html.escape(status)} '
                     f'· {html.escape(reason)} '
                     f'· <a href="{html.escape(row["original_landing_url"])}">source</a> '
                     f'· <a href="{html.escape(row["license_url"])}">license</a></p></article>')
    page = ('<!doctype html><meta charset="utf-8"><title>CO3057 external review</title>'
            '<style>body{font:16px sans-serif;background:#eee;margin:24px}'
            'main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}'
            'article{background:white;padding:12px;overflow:hidden}svg{width:100%;height:280px}'
            'p{overflow-wrap:anywhere}</style><h1>External candidate review</h1>'
            '<p>Primary candidates appear first. Red polygon: proposed publisher GT, '
            'still requiring visual verification. Inspect the entire image for English '
            'text or hidden paper documents. Save decisions in review_app.py.</p>'
            f'<main>{"".join(cards)}</main>')
    path = ROOT / 'acquisition/review_gallery.html'
    path.write_text(page, encoding='utf-8')
    print(f'external/acquisition/review_gallery.html: {len(rows)} candidates')


if __name__ == '__main__':
    main()
