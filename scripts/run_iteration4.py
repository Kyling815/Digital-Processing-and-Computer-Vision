from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.iteration4 import evaluate


def main():
    parser=argparse.ArgumentParser(description='Iteration 4 positive-image ablation')
    parser.add_argument('--phase',choices=['development','historical'],required=True)
    parser.add_argument('--dataset',default='data/processed')
    parser.add_argument('--output',default='results/iteration4')
    parser.add_argument('--config',default='configs/a9_development.yaml')
    args=parser.parse_args()
    splits=('development','validation') if args.phase=='development' else ('test',)
    summary=evaluate(args.dataset,Path(args.output)/args.phase,args.config,splits)
    print(json.dumps({s:summary[s] for s in splits},indent=2))


if __name__=='__main__':main()
