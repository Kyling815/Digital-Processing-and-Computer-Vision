from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.benchmark import evaluate_processed
from src.evaluation.experiments import (create_corner_group_report, create_enhancement_comparisons,
                                        run_gaussian_kernel_experiment, run_homography_experiment)
from src.evaluation.visualization import plot_experiment
from src.evaluation.improvement_v2 import run_improvement_v2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible scanner experiments")
    parser.add_argument("--dataset", default="data/processed")
    parser.add_argument("--output", default="results/experiments")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--iou-threshold", type=float, default=0.90)
    parser.add_argument("--experiment", choices=["original", "improvement_v2"], default="original")
    args = parser.parse_args()
    if args.experiment == "improvement_v2":
        destination = args.output if args.output != "results/experiments" else "results/improvement_v2"
        print(json.dumps(run_improvement_v2(args.dataset, destination, args.config), indent=2))
        return
    report = evaluate_processed(args.dataset, args.output, args.config, args.iou_threshold, args.limit)
    paths = [Path(args.output) / f"exp01_{name}.csv" for name in ("canny", "threshold")]
    if all(path.exists() for path in paths): plot_experiment(paths, Path(args.output) / "exp01_comparison.png")
    exp02 = create_corner_group_report(paths[0], Path(args.output) / "exp02_corner_groups.csv") if paths[0].exists() else []
    exp03 = run_homography_experiment(args.output)
    exp04 = create_enhancement_comparisons(args.dataset, Path(args.output) / "enhancement", limit=5)
    gaussian = run_gaussian_kernel_experiment(args.dataset, args.output, args.config, limit=args.limit)
    print(json.dumps({"gaussian_kernel_experiment": gaussian, "exp01": report,
                      "exp02_groups": len(exp02), "exp03": exp03, "exp04": exp04}, indent=2))


if __name__ == "__main__":
    main()

