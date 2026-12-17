"""Exercise the documented CLI defaults and ensure review creates no scan file."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.improvement_v2 import load_samples


def main() -> None:
    samples = {sample['image_id']: sample for sample in load_samples('data/processed')}
    target = next(sample for image_id, sample in samples.items()
                  if 'background04_datasheet003_f0021' in image_id)
    cases = [('A7', 0, 'SUCCESS', 'configs/frozen_a7.yaml', True),
             ('A8-R', 1, 'LOW_QUALITY_CANDIDATE', 'configs/final_a8.yaml', False),
             ('A9-S', 1, 'REVIEW_REQUIRED', 'configs/final_a9.yaml', False)]
    report = {'status': 'PASS', 'image_id': target['image_id'], 'cases': {}}
    with tempfile.TemporaryDirectory(prefix='co3057_cli_smoke_') as root:
        for variant, expected_exit, expected_status, expected_config, expected_scan in cases:
            output = Path(root) / variant
            process = subprocess.run([sys.executable, 'scripts/run_scanner.py',
                                      '--input', str(target['image_path']), '--output', str(output),
                                      '--detector', 'improved', '--variant', variant],
                                     capture_output=True, text=True)
            metadata = json.loads((output / 'result.json').read_text(encoding='utf-8'))
            scan_present = (output / 'scan_color.png').exists()
            actual_status = metadata['reason_code'] or 'SUCCESS'
            passed = (process.returncode == expected_exit and actual_status == expected_status and
                      metadata['config'] == expected_config and scan_present == expected_scan)
            report['cases'][variant] = {'exit_code': process.returncode, 'status': actual_status,
                                        'config': metadata['config'], 'scan_file_present': scan_present,
                                        'passed': passed}
            if not passed:
                report['status'] = 'FAIL'
                report['cases'][variant]['stderr'] = process.stderr[-1000:]
    path = Path('results/final_validation/cli_smoke.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
