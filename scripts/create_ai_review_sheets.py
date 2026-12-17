"""Create visual contact sheets for AI-assisted candidate triage only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.external_review_store import ROOT, read_candidates


OUT = ROOT / 'acquisition' / 'ai_review_sheets'
OUT.mkdir(parents=True, exist_ok=True)
for source, role in (('mendeley', 'primary'), ('openimages', 'primary'),
                     ('mendeley', 'reserve'), ('openimages', 'reserve')):
    rows = [r for r in read_candidates(ROOT)
            if r['_source_key'] == source and r['candidate_role'] == role]
    for start in range(0, len(rows), 9):
        page = Image.new('RGB', (1950, 1600), 'white')
        draw = ImageDraw.Draw(page)
        for offset, row in enumerate(rows[start:start + 9]):
            x, y = (offset % 3) * 650, (offset // 3) * 530
            original = ImageOps.exif_transpose(Image.open(ROOT / row['image_path']))
            image = original.convert('RGB')
            image.thumbnail((630, 470))
            paste_x = x + (650 - image.width) // 2
            paste_y = y + 35 + (470 - image.height) // 2
            page.paste(image, (paste_x, paste_y))
            if row.get('corners'):
                corners = json.loads(row['corners'])
                scaled = [(paste_x + px * image.width / original.width,
                           paste_y + py * image.height / original.height)
                          for px, py in corners]
                draw.line(scaled + [scaled[0]], fill='red', width=4)
            draw.text((x + 8, y + 8), f"{row['image_id']} | {row['proposed_split']} | {row['category']}", fill='black')
        page.save(OUT / f'{source}_{role}_{start // 9 + 1:02d}.jpg', quality=92)
print(f'Created {len(list(OUT.glob("*.jpg")))} contact sheets')
