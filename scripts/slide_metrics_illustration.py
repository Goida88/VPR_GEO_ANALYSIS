"""Иллюстрация под слайд «Метрики качества»: упорядоченные классы, Accuracy vs Within±1, схема матрицы.

Выход: reports/figures/slide10_under_metrics_slide.png
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from src.viz_style import BLUE, CMAP_CONFUSION, QUINTILE_BARS, TEAL, TEXT, apply_matplotlib_defaults

FIGURES = ROOT / "reports" / "figures"
OUT = FIGURES / "slide10_under_metrics_slide.png"


def main() -> None:
    apply_matplotlib_defaults()
    n = 5
    true_idx = 2  # класс «3» (0-based)

    fig = plt.figure(figsize=(13.2, 4.8), dpi=150, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22)

    # —— Левая панель: шкала классов и три типа ошибки ——
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(-0.6, n - 0.4)
    ax1.set_ylim(-0.35, 1.55)
    ax1.axis("off")
    ax1.set_title("Упорядоченные классы (пример: квинтиль)", fontsize=12, fontweight="600", color=BLUE, pad=10)

    w, h = 0.72, 0.42
    for i in range(n):
        x0 = i - w / 2
        y0 = 0.55
        patch = FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=QUINTILE_BARS[i],
            edgecolor="white",
            linewidth=2,
        )
        ax1.add_patch(patch)
        ax1.text(i, y0 + h / 2, str(i + 1), ha="center", va="center", fontsize=13, fontweight="700", color="white")

    ax1.text(true_idx, 1.18, "истина →", ha="center", va="bottom", fontsize=10, color=TEXT)
    ax1.annotate(
        "",
        xy=(true_idx, 0.98),
        xytext=(true_idx, 1.12),
        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2),
    )

    # Маркеры предсказаний под шкалой
    scenarios = [
        (true_idx, "точное\n(Accuracy)", "#15803d", 0.22),
        (true_idx - 1, "сосед\n(Within±1)", TEAL, 0.08),
        (true_idx + 2, "далеко", "#94a3b8", 0.08),
    ]
    for xi, label, color, yb in scenarios:
        ax1.plot([xi], [yb], "o", ms=11, color=color, markeredgecolor="white", markeredgewidth=1.2, zorder=5)
        ax1.text(xi, yb - 0.12, label, ha="center", va="top", fontsize=8.5, color=TEXT, linespacing=1.05)

    # —— Правая панель: условная «близость» на матрице истина×предсказание ——
    ax2 = fig.add_subplot(gs[0, 1])
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            d = abs(i - j)
            if d == 0:
                mat[i, j] = 1.0
            elif d == 1:
                mat[i, j] = 0.55
            else:
                mat[i, j] = 0.12

    im = ax2.imshow(mat, cmap=CMAP_CONFUSION, vmin=0, vmax=1, aspect="equal")
    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    ax2.set_xticklabels([str(i + 1) for i in range(n)], fontsize=10, color=TEXT)
    ax2.set_yticklabels([str(i + 1) for i in range(n)], fontsize=10, color=TEXT)
    ax2.set_xlabel("предсказанный класс", fontsize=10, color=TEXT)
    ax2.set_ylabel("истинный класс", fontsize=10, color=TEXT)
    ax2.set_title("Чем ближе к диагонали — тем лучше для упорядоченной шкалы", fontsize=11, fontweight="600", color=BLUE, pad=10)

    for i in range(n):
        for j in range(n):
            if i == j:
                ax2.text(j, i, "●", ha="center", va="center", fontsize=16, color="white")
            elif abs(i - j) == 1:
                ax2.text(j, i, "±1", ha="center", va="center", fontsize=8, color="#1e293b", fontweight="600")

    # Легенда-компакт
    fig.text(
        0.5,
        0.02,
        "Схема: для порядковых классов «почти угадали» (сосед) ценится метрикой Within±1 сильнее, чем только доля exact.",
        ha="center",
        fontsize=9.5,
        color="#475569",
        style="italic",
    )

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.14, wspace=0.25)
    plt.savefig(OUT, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close()
    print("Saved:", OUT.resolve())


if __name__ == "__main__":
    main()
