"""Freeze calibrated cutoffs into new configs, preserving historical YAMLs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from scripts.prepare_ai_audited_manifests import run as gate


def main() -> None:
    data = gate()
    if data['status'] != 'AI_AUDITED_READY':
        raise SystemExit('AI audit gate not ready')
    search = json.loads(Path('results/iteration4/ai_audited/calibration/threshold_search.json').read_text())
    base = yaml.safe_load(Path('configs/final_a8.yaml').read_text())
    a9 = yaml.safe_load(Path('configs/final_a9.yaml').read_text())['a9']
    config_paths = {}
    for suffix, variant in [('a8q', 'A8-Q'), ('a8r', 'A8-R'), ('a9', 'A9-S')]:
        cfg = json.loads(json.dumps(base))
        cfg['a8']['minimum_quality_threshold'] = search['variants'][variant]['minimum_boundary_or_quality'] if suffix != 'a9' else .50
        if suffix == 'a9':
            cfg['a9'] = dict(a9)
            cfg['a9']['minimum_boundary_quality'] = search['variants'][variant]['minimum_boundary_or_quality']
            cfg['a9']['minimum_document_evidence'] = search['variants'][variant]['minimum_document_evidence']
        path = Path(f'configs/ai_audited_{suffix}.yaml')
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        config_paths[suffix] = str(path)
    mapping = {variant: ('configs/ai_audited_a8q.yaml' if variant == 'A8-Q' else
                         'configs/ai_audited_a8r.yaml' if variant == 'A8-R' else
                         'configs/ai_audited_a9.yaml' if variant.startswith('A9') else
                         'configs/frozen_a7.yaml' if variant == 'A7' else
                         'configs/default.yaml') for variant in
               ('A0', 'A7', 'A8-Q', 'A8-R', 'A9-D', 'A9-S', 'A9-E')}
    out = Path('results/iteration4/ai_audited/calibration')
    (out / 'config_map.json').write_text(json.dumps(mapping, indent=2), encoding='utf-8')
    freeze = {'selected_from': 'threshold_search.json',
              'manifest_sha256': data['manifest_sha256'],
              'config_sha256': {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                for path in sorted(set(mapping.values()))},
              'config_map_sha256': hashlib.sha256((out/'config_map.json').read_bytes()).hexdigest()}
    (out / 'config_freeze.json').write_text(json.dumps(freeze, indent=2), encoding='utf-8')
    print(json.dumps(freeze, indent=2))


if __name__ == '__main__':
    main()
