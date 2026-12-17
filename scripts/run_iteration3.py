from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.iteration3 import VARIANTS, evaluate, evaluate_external


def main():
    parser=argparse.ArgumentParser(description="Iteration 3 calibration and complete-scanner benchmark")
    parser.add_argument("--phase",choices=["calibration","benchmark","external"],required=True)
    parser.add_argument("--dataset",default="data/processed")
    parser.add_argument("--output",default="results/iteration3")
    parser.add_argument("--config",default="configs/default.yaml")
    parser.add_argument("--external-manifest",default="external/manifest.csv")
    args=parser.parse_args()
    if args.phase=="external":
        report=evaluate_external(args.external_manifest,Path(args.output)/"external",args.config)
        print(json.dumps(report,indent=2)); return 2 if report.get("status") in {"PENDING DATA","INVALID MANIFEST"} else 0
    if args.phase=="calibration":
        splits=("development","validation"); variants=("A7","A8-Q","A8-R")
        destination=Path(args.output)/"calibration"
    else:
        splits=("development","validation","test"); variants=VARIANTS
        destination=Path(args.output)/"benchmark"
    report=evaluate(args.dataset,destination,args.config,splits,variants)
    print(json.dumps({split:{v:report[split][v] for v in variants} for split in splits},indent=2))
    return 0


if __name__=="__main__": raise SystemExit(main())
