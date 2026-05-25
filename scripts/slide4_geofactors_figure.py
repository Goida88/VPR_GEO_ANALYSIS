"""
Компактная иллюстрация «геофакторы» для слайда (палитра как в остальных рисунках ВКР).

Источники: pupils CSV, rosstat_regions.csv, rosstat_muni_region_agg.csv
Выход: reports/figures/slide04_geofactors_three_levels.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EXTERNAL, FIGURES, RAW  # noqa: E402
from src.viz_style import (  # noqa: E402
    GRID,
    SLIDE_BAR,
    SLIDE_SCATTER_A,
    SLIDE_SCATTER_B,
    TEXT,
    apply_matplotlib_defaults,
)

PUPILS = RAW / "pupils_ruma456_2019_2020.csv"
REGIONS = EXTERNAL / "rosstat_regions.csv"
MUNI = EXTERNAL / "rosstat_muni_region_agg.csv"
OUT = FIGURES / "slide04_geofactors_three_levels.png"

FIG_W, FIG_H = 3.75, 6.35

apply_matplotlib_defaults()
plt.rcParams.update(
    {
        "font.size": 7,
        "figure.dpi": 120,
        "savefig.dpi": 240,
    }
)


def region_code_from_login(login: str) -> int | None:
    if not isinstance(login, str) or len(login) < 5:
        return None
    try:
        return int(login[3:5])
    except ValueError:
        return None


def load_school_counts_by_region() -> pd.Series:
    if not PUPILS.exists():
        return pd.Series(dtype=int)
    regions: list[int] = []
    for chunk in pd.read_csv(
        PUPILS,
        usecols=["ЛогинОО"],
        dtype={"ЛогинОО": "string"},
        chunksize=400_000,
    ):
        for sid in chunk["ЛогинОО"].dropna().unique():
            rc = region_code_from_login(str(sid))
            if rc is not None:
                regions.append(rc)
    return pd.Series(regions).value_counts().sort_index()


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="both", linestyle="-", linewidth=0.45, color=GRID)
    ax.set_axisbelow(True)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    reg = pd.read_csv(REGIONS)
    muni = pd.read_csv(MUNI)
    df = reg.merge(muni, on="region_code", how="left")
    school_by_reg = load_school_counts_by_region()

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.05, 0.95, 0.95],
        hspace=0.5,
        left=0.20,
        right=0.97,
        top=0.91,
        bottom=0.06,
    )

    fig.suptitle(
        "Три уровня геофакторов (данные ВКР)",
        fontsize=9,
        fontweight="semibold",
        color=TEXT,
        y=0.98,
    )

    ax0 = fig.add_subplot(gs[0, 0])
    _style_axis(ax0)
    if len(school_by_reg) > 0:
        top = school_by_reg.sort_values(ascending=False).head(8)
        names = []
        for c in top.index.astype(int):
            row = reg.loc[reg["region_code"] == c, "region_name"]
            nm = str(row.iloc[0]) if not row.empty else str(c)
            names.append(nm[:14] + "…" if len(nm) > 14 else nm)
        y = np.arange(len(top))
        ax0.barh(
            y,
            top.values,
            color=SLIDE_BAR,
            alpha=0.92,
            height=0.62,
            edgecolor="white",
            linewidth=0.5,
        )
        ax0.set_yticks(y)
        ax0.set_yticklabels(names, fontsize=6.5)
        ax0.invert_yaxis()
        ax0.set_xlabel("Школ по региону (ВПР)", fontsize=7)
        ax0.set_title("ОО / населённый пункт", fontsize=8, color=TEXT, pad=5, fontweight="semibold")
    else:
        ax0.text(0.5, 0.5, "Нет pupils CSV", ha="center", va="center", transform=ax0.transAxes)
        ax0.set_axis_off()

    ax1 = fig.add_subplot(gs[1, 0])
    _style_axis(ax1)
    x = df["mun_salary_enterprise_median"].astype(float)
    ycol = df["mun_road_bad_share_median"].astype(float)
    mask = x.notna() & ycol.notna()
    ax1.scatter(
        x[mask],
        ycol[mask],
        s=24,
        c=SLIDE_SCATTER_A,
        alpha=0.5,
        edgecolors="white",
        linewidths=0.35,
    )
    ax1.set_xlabel("Мед. зарплата на предприятиях, руб.", fontsize=7)
    ax1.set_ylabel("Доля дорог с плохим покрытием, %", fontsize=7)
    ax1.set_title("Муниципалитет (агрегат)", fontsize=8, color=TEXT, pad=5, fontweight="semibold")

    ax2 = fig.add_subplot(gs[2, 0])
    _style_axis(ax2)
    ux = df["urban_share"].astype(float)
    gy = df["gdp_per_capita"].astype(float)
    pop = df["population"].astype(float)
    mask2 = ux.notna() & gy.notna() & pop.notna()
    sz = 12 + 38 * (pop[mask2] / pop[mask2].max())
    ax2.scatter(
        ux[mask2],
        gy[mask2],
        s=sz,
        c=SLIDE_SCATTER_B,
        alpha=0.55,
        edgecolors="white",
        linewidths=0.3,
    )
    ax2.set_xlabel("Городское население, %", fontsize=7)
    ax2.set_ylabel("ВРП на душу, тыс. руб.", fontsize=7)
    ax2.set_title("Регион (Росстат)", fontsize=8, color=TEXT, pad=5, fontweight="semibold")

    for ax in (ax0, ax1, ax2):
        ax.tick_params(axis="both", labelsize=6.5, length=2, width=0.5)

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {OUT} ({FIG_W}x{FIG_H} in)")


if __name__ == "__main__":
    main()
