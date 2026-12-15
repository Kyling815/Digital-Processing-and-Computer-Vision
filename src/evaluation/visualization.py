from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_experiment(csv_paths: list[str | Path], output: str | Path) -> None:
    frames = [pd.read_csv(path) for path in csv_paths]
    data = pd.concat(frames, ignore_index=True)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    data.boxplot(column="iou", by="method", ax=axes[0]); axes[0].set_title("Polygon IoU")
    data.dropna(subset=["corner_error_px"]).boxplot(column="corner_error_px", by="method", ax=axes[1]); axes[1].set_title("Corner error (px)")
    data.boxplot(column="processing_time_ms", by="method", ax=axes[2]); axes[2].set_title("Runtime (ms)")
    figure.suptitle(""); figure.tight_layout(); figure.savefig(output, dpi=160); plt.close(figure)

