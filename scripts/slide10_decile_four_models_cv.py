"""Тот же 2×2 график метрик, что для квинтиля, но задача дециля — cv_results_clf.csv."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz_style import (
    GRID,
    LINE_DUMMY,
    LINE_EXTRA,
    LINE_LGBM,
    LINE_RF,
    TEXT,
    apply_matplotlib_defaults,
)

METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"

cv_path = METRICS / "cv_results_clf.csv"
order = ["dummy_most_frequent", "extra_trees", "random_forest", "lightgbm_tuned"]
xlabels = ["Dummy\nClassifier", "Extra\nTrees", "Random\nForest", "LightGBM"]
colors = [LINE_DUMMY, LINE_EXTRA, LINE_RF, LINE_LGBM]

if not cv_path.exists():
    print("Нет", cv_path)
    sys.exit(1)

cv = pd.read_csv(cv_path)
missing = [m for m in order if m not in set(cv["model"])]
if missing:
    print("В CSV нет моделей:", missing)
    sys.exit(1)

agg = (
    cv.groupby("model", sort=False)[["accuracy", "f1_macro", "within_1", "mae_class"]]
    .mean()
    .reindex(order)
)

apply_matplotlib_defaults()
fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.5), constrained_layout=True)
fig.patch.set_facecolor("white")
for ax in axes.flat:
    ax.set_facecolor("#fafafa")

fig.suptitle(
    "Метрики качества: дециль — четыре модели (GroupKFold по регионам, среднее по 5 фолдам)",
    fontsize=12.5,
    fontweight="600",
    color=TEXT,
)

panels = [
    ("accuracy", "Accuracy"),
    ("f1_macro", "F1-macro"),
    ("within_1", "Within ±1 класс"),
    ("mae_class", "MAE (по классу)"),
]

for ax, (col, title) in zip(axes.flat, panels):
    vals = agg[col].to_numpy(dtype=float)
    x = range(len(xlabels))
    bars = ax.bar(
        x,
        vals,
        color=colors,
        edgecolor="white",
        linewidth=1.1,
        width=0.65,
        zorder=2,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(xlabels, fontsize=9, linespacing=1.05)
    ax.set_title(title, fontsize=11, pad=6, color=TEXT)
    ax.yaxis.grid(True, linestyle="--", alpha=0.95, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ymax = max(vals) * 1.18 if max(vals) > 0 else 1.0
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, vals):
        yp = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            yp + 0.02 * ymax,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT,
        )

out = FIGURES / "slide10_metrics_four_models_cv_decile.png"
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight", facecolor="white", dpi=150)
plt.close(fig)
print("Сохранено:", out.resolve())
