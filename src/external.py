"""Внешние открытые данные Росстата по регионам РФ.

Мы не качаем официальные Excel-таблицы Росстата автоматически (форматы нестабильны),
а используем заранее подготовленный справочник ``data/external/rosstat_regions.csv``.

Файл создаётся скриптом ``scripts/04_external_rosstat.py`` и содержит базовый
набор показателей на уровне субъекта РФ. Это baseline — позже таблицу можно
расширять (ВРП на душу, урбанизация, доля детей, расходы на образование и т.д.).

Формат CSV (разделитель ``,``, UTF-8):
    region_code;region_name;population;area_km2;urban_share;gdp_per_capita;avg_salary
"""
from __future__ import annotations

import pandas as pd

from .config import EXTERNAL

ROSSTAT_CSV = EXTERNAL / "rosstat_regions.csv"
MUNI_REGION_AGG_CSV = EXTERNAL / "rosstat_muni_region_agg.csv"


REGION_SCHEMA = {
    "region_code": "Int64",
    "region_name": "string",
    "population": "Int64",
    "area_km2": "Float64",
    "urban_share": "Float64",
    "gdp_per_capita": "Float64",
    "avg_salary": "Float64",
}


def load_region_features(path=ROSSTAT_CSV) -> pd.DataFrame:
    """Читает региональные показатели Росстата."""
    df = pd.read_csv(path)
    for col, dt in REGION_SCHEMA.items():
        if col in df.columns:
            df[col] = df[col].astype(dt)

    if "population" in df.columns and "area_km2" in df.columns:
        df["pop_density"] = (df["population"].astype("Float64") / df["area_km2"]).astype(
            "Float64"
        )
    return df


def load_muni_region_agg_features(path=MUNI_REGION_AGG_CSV) -> pd.DataFrame:
    """Читает агрегированные по региону показатели из муниципальной статистики."""
    df = pd.read_csv(path)
    if "region_code" not in df.columns:
        raise KeyError("column 'region_code' not found in municipal aggregate features")
    df["region_code"] = pd.to_numeric(df["region_code"], errors="coerce").astype("Int64")
    for col in df.columns:
        if col == "region_code":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Float64")
    return df
