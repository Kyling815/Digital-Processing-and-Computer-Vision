"""Profile one fixed development sample; profiling overhead is not benchmark time."""
from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.improvement_v2 import load_samples
from src.processing.detector import ImprovedDocumentDetector
from src.utils.config import load_config
from src.utils.image_io import read_image


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--image-id',default='background04_datasheet003_f0021')
    parser.add_argument('--output',default='results/iteration4/profile_a8.txt')
    args=parser.parse_args()
    sample=next(s for s in load_samples('data/processed') if s['image_id']==args.image_id and s['split']=='development')
    image=read_image(sample['image_path']);detector=ImprovedDocumentDetector(load_config('configs/final_a8.yaml'))
    profile=cProfile.Profile();profile.enable();result=detector.detect(image,'A8-R');profile.disable()
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as handle:
        handle.write(f'image_id={args.image_id}\nstatus={result.reason_code or "SUCCESS"}\n')
        handle.write(f'detection_ms_with_profiler={result.processing_time_ms:.3f}\n')
        pstats.Stats(profile,stream=handle).sort_stats('cumulative').print_stats(25)
    print(path)


if __name__=='__main__':main()
