from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset.dataset_builder import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free SmartDoc frame splits")
    parser.add_argument("--dataset", default="testDataset")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--max-images", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--document-types", nargs="+", default=["datasheet", "letter", "paper", "patent"])
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.dataset, args.output, args.max_images, args.seed, tuple(args.document_types)), indent=2))


if __name__ == "__main__":
    main()

