"""Render each queued original image for independent AI visual audit."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / 'external'
OUT = EXTERNAL / 'acquisition' / 'ai_audit_panels'
OUT.mkdir(parents=True, exist_ok=True)
with (EXTERNAL / 'acquisition' / 'confirmation_queue.csv').open(encoding='utf-8', newline='') as handle:
    queue = [row for row in csv.DictReader(handle) if row['queue_role'] == 'primary']
candidates = {}
for source in ('mendeley_candidates.csv', 'openimages_candidates.csv'):
    with (EXTERNAL / 'acquisition' / source).open(encoding='utf-8', newline='') as handle:
        candidates.update({row['image_id']: row for row in csv.DictReader(handle)})
for start in range(0, len(queue), 4):
    canvas = Image.new('RGB', (2480, 1940), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    for offset, item in enumerate(queue[start:start + 4]):
        row = candidates[item['image_id']]
        x, y = (offset % 2) * 1240, (offset // 2) * 970
        original = ImageOps.exif_transpose(Image.open(EXTERNAL / row['image_path'])).convert('RGB')
        display = original.copy()
        display.thumbnail((1210, 890))
        px = x + (1240 - display.width) // 2
        py = y + 50 + (890 - display.height) // 2
        canvas.paste(display, (px, py))
        if row.get('corners'):
            corners = json.loads(row['corners'])
            points = [(px + cx * display.width / original.width,
                       py + cy * display.height / original.height) for cx, cy in corners]
            draw.line(points + [points[0]], fill='#ff2020', width=5)
            for index, point in enumerate(points):
                draw.ellipse((point[0] - 6, point[1] - 6, point[0] + 6, point[1] + 6), fill='#ffff00')
                draw.text((point[0] + 8, point[1] + 8), ('TL', 'TR', 'BR', 'BL')[index], fill='#ffff00')
        draw.text((x + 10, y + 8), f"{start + offset + 1:03d} {item['image_id']} | {item['proposed_split']} | {item['proposed_condition']}", fill='black')
    canvas.save(OUT / f'panel_{start // 4 + 1:02d}.jpg', quality=92)
print(f'Created {(len(queue) + 3) // 4} panels for {len(queue)} originals')
