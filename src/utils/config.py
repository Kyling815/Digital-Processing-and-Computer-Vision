from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "preprocessing": {"max_dimension": 1000, "gaussian_kernel": 5, "normalize_contrast": True},
    "edge": {"method": "canny", "canny_lower": 50, "canny_upper": 150, "morph_kernel": 5},
    "contour": {
        "min_area_ratio": 0.08,
        "max_area_ratio": 0.98,
        "epsilon_factors": [0.015, 0.02, 0.025, 0.03, 0.04, 0.05],
        "max_candidates": 20,
    },
    "homography": {"method": "custom", "max_output_dimension": 2400},
    "enhancement": {"adaptive_block_size": 31, "adaptive_c": 12, "clahe_clip_limit": 2.0},
    "improvement_v2": {
        "edge_repair": {"kernel": 7, "iterations": 2},
        "candidate": {"min_area_ratio": 0.04, "max_candidates": 50,
                      "epsilon_factors": [0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07],
                      "weights": {"area": 0.20, "edge_support": 0.45, "approximation": 0.20, "geometry": 0.15}},
        "lab_b_kernel": 9,
        "hough": {"max_lines": 35, "max_parallel_pairs": 40, "max_hypotheses": 800, "time_budget_ms": 150.0},
    },
    "a8": {"weights": {"edge": .40, "contrast": .25, "geometry": .20, "area": .15},
           "accept_threshold": .70, "minimum_quality_threshold": .50,
           "replacement_margin": .02, "ambiguity_margin": 0.0, "dedup_iou": .95},
    "a9": {"top_k": 3, "preliminary_max_dimension": 320,
           "minimum_boundary_quality": .50, "minimum_document_evidence": .35,
           "replacement_margin": .08, "max_recovery_passes": 1, "max_recovery_stages": 2,
           "min_document_for_recovery": .10},
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        return deepcopy(DEFAULT_CONFIG)
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return _merge(DEFAULT_CONFIG, loaded)

