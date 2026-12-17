"""Hash the uncommitted release state and measured artifacts for review."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.validate_iteration4_data import validate


def digest(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    roots=[Path('src'),Path('scripts'),Path('tests'),Path('configs'),Path('docs'),Path('external')]
    files=[Path(name) for name in ('app.py','README.md','Report.md','requirements.txt','requirements-release.txt','.gitignore')]
    for root in roots:
        files += [p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                  and p.suffix in {'.py','.yaml','.md','.csv','.txt'}]
    files=sorted(set(files),key=str)
    result_paths=[Path(p) for p in (
        'results/iteration3/benchmark/summary_metrics.json',
        'results/iteration4/diagnosis/summary.json',
        'results/iteration4/development/summary.json',
        'results/iteration4/historical/summary.json',
        'results/final_validation/candidate_failure_summary.json',
        'results/final_validation/runtime_repeated_summary.json',
        'results/final_validation/historical_regression.json',
        'results/final_validation/historical_corner_summary.json',
        'results/final_validation/streamlit_smoke.json',
        'results/final_validation/cli_smoke.json',
        'results/final_validation/qualitative/manifest.json') if Path(p).exists()]
    result_paths += [Path('external/acquisition/ai_reviews.json'),
                     Path('external/ai_audited/validation_report.json')]
    result_paths += [p for p in Path('results/iteration4/ai_audited').rglob('*')
                     if p.is_file() and p.suffix in {'.json', '.csv', '.png'}]
    rows=list(csv.DictReader(Path('data/manifest.csv').open(encoding='utf-8',newline='')))
    source_sets={split:{row['source_video'] for row in rows if row['split']==split}
                 for split in ('development','validation','test')}
    try:
        import streamlit
        streamlit_version=streamlit.__version__
    except ImportError:
        streamlit_version=None
    report={'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'git_branch':subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        'git_status':subprocess.check_output(['git','status','--short'],text=True).splitlines(),
        'git_diff_sha256':hashlib.sha256(subprocess.check_output(['git','diff','--binary'])).hexdigest(),
        'source_file_sha256':{str(p).replace('\\','/'):digest(p) for p in files},
        'result_artifact_sha256':{str(p).replace('\\','/'):digest(p) for p in result_paths},
        'environment':{'python':sys.version.split()[0],'opencv':cv2.__version__,
            'numpy':np.__version__,'streamlit':streamlit_version,'platform':platform.platform(),
            'processor':platform.processor(),'logical_cpu_count':os.cpu_count(),
            'opencv_threads':cv2.getNumThreads()},
        'dataset':{'manifest_rows':len(rows),'manifest_sha256':digest(Path('data/manifest.csv')),
            'processed_image_sha256':{row['image_id']:digest(Path(row['image_path'])) for row in rows},
            'annotation_sha256':{split:digest(Path('data/processed')/split/'annotations.json')
                for split in source_sets},
            'split_image_count':{split:sum(row['split']==split for row in rows) for split in source_sets},
            'source_video_overlap':{f'{a}_vs_{b}':len(source_sets[a]&source_sets[b])
                for a,b in (('development','validation'),('development','test'),('validation','test'))}},
        'external_data_status':validate(Path('external')),
        'ai_audited_external_data_status':(
            json.loads(Path('external/ai_audited/validation_report.json').read_text(encoding='utf-8'))
            if Path('external/ai_audited/validation_report.json').exists() else None),
        'ai_audited_manifest_sha256':{split:digest(Path('external/ai_audited')/f'{split}.csv')
            for split in ('negative_development','negative_validation','external_test')
            if (Path('external/ai_audited')/f'{split}.csv').exists()},
        'frozen_default_algorithm':'A7',
        'no_commit_or_push_performed':True}
    output=Path('results/final_validation/release_manifest.json');output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(output)


if __name__=='__main__':main()
