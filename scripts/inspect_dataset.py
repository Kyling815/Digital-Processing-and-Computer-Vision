from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset.validator import inspect_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect SmartDoc AVI/XML alignment")
    parser.add_argument("--dataset", default="testDataset")
    parser.add_argument("--output", default="data/dataset_inspection.json")
    parser.add_argument("--deep", action="store_true", help="Decode every frame (slower)")
    args = parser.parse_args()
    report = inspect_dataset(args.dataset, args.deep)
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2))
    print(f"Report: {path}")
    return 0 if report["valid_pair_count"] == report["video_count"] and not report["xml_without_video"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

