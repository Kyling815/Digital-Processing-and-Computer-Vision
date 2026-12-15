from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.improvement_v2 import run_improvement_v2

parser=argparse.ArgumentParser(description="Run Classical CV scanner improvement-v2 audit and ablations")
parser.add_argument("--dataset",default="data/processed")
parser.add_argument("--output",default="results/improvement_v2")
parser.add_argument("--config",default="configs/default.yaml")
args=parser.parse_args()
print(json.dumps(run_improvement_v2(args.dataset,args.output,args.config),indent=2))

