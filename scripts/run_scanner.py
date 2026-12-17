from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image, write_image


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan one document image")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="results/example")
    parser.add_argument("--config", default=None, help="Config path; defaults to the frozen config for the selected variant")
    parser.add_argument("--method", choices=["canny", "threshold"], default=None)
    parser.add_argument("--detector", choices=["baseline", "improved"], default="improved")
    parser.add_argument("--variant", choices=[f"A{i}" for i in range(8)] + ["A8-Q", "A8-R", "A9-D", "A9-S", "A9-E"], default="A7")
    args = parser.parse_args()
    config_path = args.config or ("configs/final_a9.yaml" if args.variant.startswith("A9") else
                                  "configs/final_a8.yaml" if args.variant.startswith("A8") else
                                  "configs/frozen_a7.yaml" if args.detector == "improved" else "configs/default.yaml")
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    try:
        image = read_image(args.input)
    except ValueError as exc:
        print(exc); return 2
    result = DocumentScanner(config_path).scan(image, args.method, detector=args.detector, variant=args.variant)
    metadata = {"success": result.success, "reason_code": result.reason_code, "message": result.message,
                "processing_time_ms": result.processing_time_ms,
                "corners": result.corners.tolist() if result.corners is not None else None,
                "homography": result.homography.tolist() if result.homography is not None else None}
    metadata.update({"detector": args.detector, "variant": args.variant, "config": config_path,
                     "detection_method": result.detection_method,
                     "confidence": result.confidence, "candidate_count": result.candidate_count,
                     "diagnostics": result.diagnostics, "stage_runtimes_ms": result.stage_runtimes_ms,
                     "output_quality": result.output_quality})
    (output / "result.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for name, image_value in result.debug_images.items(): write_image(output / f"debug_{name}.png", image_value)
    if result.success:
        write_image(output / "scan_color.png", result.corrected_image)
        write_image(output / "scan_grayscale.png", result.grayscale_image)
        write_image(output / "scan_bw.png", result.binary_image)
    print(json.dumps(metadata, indent=2)); return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())

