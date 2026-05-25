"""04b: Подготовка socio-economic признаков из БД МО (Росстат/BDMO).

Скачивает выбранные муниципальные индикаторы, берёт значения за 2020 год,
агрегирует их до уровня региона и сохраняет:
  data/external/rosstat_muni_region_agg.csv
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EXTERNAL
from src.external import MUNI_REGION_AGG_CSV

BDMO_DIR = EXTERNAL / "bdmo"
DICT_XLSX = BDMO_DIR / "bdmo_dictionary.xlsx"
IND_DIR = BDMO_DIR / "indicators"

# Коды показателей из справочника БД МО.
INDICATORS = [
    # Численность населения МО.
    {"code": "Y48312027", "out": "mun_pop_total_sum", "agg": "sum", "mest": "Все население"},
    # Средняя зарплата в крупных/средних организациях.
    {"code": "Y48213002", "out": "mun_salary_enterprise_median", "agg": "median"},
    # Доля дорог местного значения, не отвечающих нормативам.
    {"code": "Y48106005", "out": "mun_road_bad_share_median", "agg": "median"},
    # МСП на 10 тыс. населения.
    {"code": "Y48215003", "out": "mun_sme_per_10k_median", "agg": "median"},
    # Доходы местного бюджета.
    {"code": "Y48013001", "out": "mun_budget_income_median", "agg": "median"},
    # Доля налоговых/неналоговых доходов местного бюджета.
    {"code": "Y48013015", "out": "mun_tax_income_share_median", "agg": "median"},
    # Число телефонизированных сельских НП.
    {"code": "Y48070002", "out": "mun_phone_villages_median", "agg": "median"},
    # Протяженность автодорог местного значения.
    {"code": "Y48006005", "out": "mun_road_len_median", "agg": "median"},
]


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    with urllib.request.urlopen(url) as resp:
        data = resp.read()
    dst.write_bytes(data)


def _find_url(df_dict: pd.DataFrame, code: str) -> str:
    m = df_dict["Скачать"].astype("string").str.contains(f"data_{code}_", regex=False)
    rows = df_dict.loc[m, "Скачать"]
    if rows.empty:
        raise KeyError(f"url for {code} not found in dictionary")
    return str(rows.iloc[0])


def _read_indicator_2020(zip_path: Path, *, mest: str | None) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        csv_names = [n for n in z.namelist() if n.endswith(".csv") and "_parts/" not in n]
        if not csv_names:
            raise FileNotFoundError(f"csv not found in {zip_path}")
        csv_name = csv_names[0]
        with z.open(csv_name) as f:
            chunks = []
            for chunk in pd.read_csv(f, sep=";", chunksize=200_000, low_memory=False):
                if "year" not in chunk.columns:
                    continue
                chunk = chunk[chunk["year"] == 2020]
                if mest is not None and "mest" in chunk.columns:
                    chunk = chunk[chunk["mest"] == mest]
                if chunk.empty:
                    continue
                cols = ["region_id", "municipality", "indicator_value"]
                keep = [c for c in cols if c in chunk.columns]
                chunks.append(chunk[keep].copy())
    if not chunks:
        return pd.DataFrame(columns=["region_id", "municipality", "indicator_value"])
    out = pd.concat(chunks, ignore_index=True)
    out["region_id"] = pd.to_numeric(out["region_id"], errors="coerce").astype("Int64")
    out["indicator_value"] = pd.to_numeric(out["indicator_value"], errors="coerce").astype("Float64")
    out["municipality"] = out["municipality"].astype("string")
    return out.dropna(subset=["region_id"])


def _agg_region(df: pd.DataFrame, how: str) -> pd.Series:
    vals = df["indicator_value"].astype("Float64")
    if how == "sum":
        return vals.groupby(df["region_id"]).sum(min_count=1)
    if how == "median":
        return vals.groupby(df["region_id"]).median()
    raise ValueError(how)


def main() -> None:
    if not DICT_XLSX.exists():
        raise FileNotFoundError(
            f"{DICT_XLSX} not found. Download dictionary first from https://tochno.st/datasets/bdmo"
        )
    IND_DIR.mkdir(parents=True, exist_ok=True)

    df_dict = pd.read_excel(DICT_XLSX, sheet_name="1. Показатели")
    region_tbl: pd.DataFrame | None = None

    for item in INDICATORS:
        code = item["code"]
        out_col = item["out"]
        agg = item["agg"]
        mest = item.get("mest")

        url = _find_url(df_dict, code)
        zip_path = IND_DIR / f"{code}.zip"
        print(f"download {code} -> {zip_path.name}")
        _download(url, zip_path)

        print(f"read {code} year=2020")
        df_ind = _read_indicator_2020(zip_path, mest=mest)
        if df_ind.empty:
            print(f"  warning: no rows for {code} in 2020")
            continue

        s = _agg_region(df_ind, how=agg).rename(out_col)
        cur = s.reset_index().rename(columns={"region_id": "region_code"})
        if region_tbl is None:
            region_tbl = cur
        else:
            region_tbl = region_tbl.merge(cur, on="region_code", how="outer")

    if region_tbl is None or region_tbl.empty:
        raise RuntimeError("no municipal indicators loaded")

    region_tbl["region_code"] = pd.to_numeric(region_tbl["region_code"], errors="coerce").astype("Int64")
    # Устойчивее для модели.
    if "mun_pop_total_sum" in region_tbl.columns:
        region_tbl["mun_pop_total_log"] = np.log1p(region_tbl["mun_pop_total_sum"].astype("Float64"))
    if "mun_budget_income_median" in region_tbl.columns:
        region_tbl["mun_budget_income_log"] = np.log1p(
            region_tbl["mun_budget_income_median"].astype("Float64").clip(lower=0)
        )

    region_tbl.to_csv(MUNI_REGION_AGG_CSV, index=False, encoding="utf-8")
    print(f"saved -> {MUNI_REGION_AGG_CSV} ({len(region_tbl)} regions)")


if __name__ == "__main__":
    main()
