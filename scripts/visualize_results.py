from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.visualization import plot_experiment

parser = argparse.ArgumentParser()
parser.add_argument("csv", nargs="+")
parser.add_argument("--output", default="results/experiments/comparison.png")
args = parser.parse_args()
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
plot_experiment(args.csv, args.output)

