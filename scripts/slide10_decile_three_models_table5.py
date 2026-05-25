"""2×2 метрики дециля — цифры как в табл. 5 ВКР (Dummy, RF, LightGBM Tuned, GroupKFold)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from src.viz_style import GRID, LINE_DUMMY, LINE_LGBM, LINE_RF, TEXT, apply_matplotlib_defaults

# Таблица 5 — среднее по 5 фолдам (задача дециля): строки = Dummy, RF, LightGBM Tuned
agg = np.array(
    [
        [0.100, 0.018, 0.190, 2.94],
        [0.198, 0.183, 0.437, 2.28],
        [0.221, 0.204, 0.478, 2.19],
    ]
)
xlabels = ["Dummy\nClassifier", "Random\nForest", "LightGBM\nTuned"]
colors = [LINE_DUMMY, LINE_RF, LINE_LGBM]

apply_matplotlib_defaults()
fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.5), constrained_layout=True)
fig.patch.set_facecolor("white")
for ax in axes.flat:
    ax.set_facecolor("#fafafa")

fig.suptitle(
    "Метрики качества: дециль — три модели (GroupKFold, среднее по 5 фолдам)",
    fontsize=12.5,
    fontweight="600",
    color=TEXT,
)

panels = [
    (0, "Accuracy", lambda v: f"{v:.3f}"),
    (1, "F1-macro", lambda v: f"{v:.3f}"),
    (2, "Within ±1 класс", lambda v: f"{v:.3f}"),
    (3, "MAE (по классу)", lambda v: f"{v:.2f}"),
]

for ax, (j, title, fmt) in zip(axes.flat, panels):
    vals = agg[:, j]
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
    ymax = float(max(vals)) * 1.18 if max(vals) > 0 else 1.0
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, vals):
        yp = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            yp + 0.02 * ymax,
            fmt(v),
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT,
        )

FIGURES = ROOT / "reports" / "figures"
out = FIGURES / "slide10_metrics_three_models_decile_table5.png"
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight", facecolor="white", dpi=150)
plt.close(fig)
print("Сохранено:", out.resolve())
