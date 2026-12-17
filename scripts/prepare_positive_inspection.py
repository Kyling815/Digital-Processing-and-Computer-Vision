"""Render publisher-corner overlays on full-resolution Mendeley originals for AI review."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'external'
OUTPUT = ROOT / 'acquisition/cache/positive_inspection_overlays'
PREVIEW = ROOT / 'acquisition/cache/positive_inspection_previews'
CORNERS = ROOT / 'acquisition/cache/positive_corner_crops'


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    CORNERS.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'acquisition/mendeley_candidates.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        original = ROOT / row['image_path']
        image = cv2.imdecode(np.fromfile(original, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Unreadable original: {row["image_id"]}')
        points = np.rint(np.asarray(json.loads(row['corners']), dtype=np.float64)).astype(np.int32)
        cv2.polylines(image, [points], True, (0, 0, 255), max(3, image.shape[1] // 500), cv2.LINE_AA)
        for label, point in zip(('TL', 'TR', 'BR', 'BL'), points):
            x, y = map(int, point)
            cv2.circle(image, (x, y), max(9, image.shape[1] // 200), (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(image, label, (x + 15, y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                        1.3, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(image, label, (x + 15, y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                        1.3, (255, 255, 255), 2, cv2.LINE_AA)
        encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 87])[1]
        encoded.tofile(OUTPUT / f'{row["image_id"]}.jpg')
        scale = min(1.0, 1100 / max(image.shape[:2]))
        preview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 83])[1].tofile(
            PREVIEW / f'{row["image_id"]}.jpg')
        patches = []
        padded = cv2.copyMakeBorder(image, 220, 220, 220, 220,
                                    cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for label, point in zip(('TL', 'TR', 'BR', 'BL'), points):
            x, y = map(int, point)
            patch = padded[y:y + 440, x:x + 440].copy()
            cv2.putText(patch, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 0, 0), 4, cv2.LINE_AA)
            patches.append(patch)
        corner_grid = np.vstack((np.hstack(patches[:2]), np.hstack(patches[2:])))
        cv2.imencode('.jpg', corner_grid, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
            CORNERS / f'{row["image_id"]}.jpg')
    print(f'{len(rows)} full-resolution overlays in acquisition cache')


if __name__ == '__main__':
    main()
