"""Сборка итогового датасета (признаки + таргеты) для обучения моделей."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import N_QUANTILES


def compute_deciles(series: pd.Series, n: int = N_QUANTILES) -> pd.Series:
    """Возвращает целочисленный дециль 0..n-1 по ``qcut`` (ties -> `rank`)."""
    ranks = series.rank(method="average", pct=True)
    bins = np.linspace(0, 1, n + 1)
    out = pd.cut(ranks, bins=bins, labels=False, include_lowest=True)
    return out.astype("Int8")


def build_school_targets(schools_agg: pd.DataFrame) -> pd.DataFrame:
    """По таблице ``school×year`` считает таргеты на уровне школы (за оба года).

    Берём средний нормированный балл (``all_score_norm_mean``) и
    долю сдавших (``all_passed_rate``) по всем записям школы (объединяем годы).
    """
    w = schools_agg.copy()
    w["w"] = w["all_n_pupils"].fillna(0).astype("Float64")

    def wavg(group: pd.DataFrame, col: str) -> float:
        x = group[col].astype("Float64")
        w = group["w"]
        mask = x.notna() & (w > 0)
        if not mask.any():
            return np.nan
        return float((x[mask] * w[mask]).sum() / w[mask].sum())

    rows = []
    for sid, g in w.groupby("school_id"):
        rows.append(
            {
                "school_id": sid,
                "score_norm": wavg(g, "all_score_norm_mean"),
                "passed_rate": wavg(g, "all_passed_rate"),
                "excellent_rate": wavg(g, "all_excellent_rate"),
                "mark_mean": wavg(g, "all_mark_mean"),
                "n_pupils": int(g["w"].sum()),
                "n_years": int(g["year"].nunique()),
            }
        )
    targets = pd.DataFrame(rows)

    # Сглаживаем целевые доли, чтобы уменьшить шум у маленьких школ.
    prior_strength = 80.0
    n = targets["n_pupils"].astype("Float64").fillna(0.0)
    score_global = float(targets["score_norm"].astype("Float64").mean())
    passed_global = float(targets["passed_rate"].astype("Float64").mean())
    targets["score_norm_eb"] = (
        targets["score_norm"].astype("Float64") * n + score_global * prior_strength
    ) / (n + prior_strength)
    targets["passed_rate_eb"] = (
        targets["passed_rate"].astype("Float64") * n + passed_global * prior_strength
    ) / (n + prior_strength)

    targets["decile_score"] = compute_deciles(targets["score_norm_eb"])
    targets["decile_passed"] = compute_deciles(targets["passed_rate_eb"])
    # Доп. цель для более устойчивой классификации.
    targets["quintile_score"] = compute_deciles(targets["score_norm_eb"], n=5)
    targets["quintile_passed"] = compute_deciles(targets["passed_rate_eb"], n=5)
    return targets


def aggregate_to_municipality(
    school_features: pd.DataFrame,
    school_targets: pd.DataFrame,
    *,
    muni_col: str = "muni_id",
) -> pd.DataFrame:
    """Агрегирует школы до уровня муниципалитета (взвешивание по `n_pupils`)."""
    df = school_features.merge(school_targets, on="school_id", how="inner")
    if muni_col not in df.columns:
        raise KeyError(f"column '{muni_col}' not found in features")

    def wmean(group: pd.DataFrame, col: str) -> float:
        x = group[col].astype("Float64")
        w = group["n_pupils"].astype("Float64")
        m = x.notna() & (w > 0)
        if not m.any():
            return np.nan
        return float((x[m] * w[m]).sum() / w[m].sum())

    rows = []
    for muni, g in df.groupby(muni_col):
        row = {
            muni_col: muni,
            "n_schools": len(g),
            "n_pupils": int(g["n_pupils"].sum()),
            "score_norm": wmean(g, "score_norm"),
            "passed_rate": wmean(g, "passed_rate"),
            "excellent_rate": wmean(g, "excellent_rate"),
        }
        rows.append(row)
    out = pd.DataFrame(rows)
    out["decile_score"] = compute_deciles(out["score_norm"])
    out["decile_passed"] = compute_deciles(out["passed_rate"])
    out["quintile_score"] = compute_deciles(out["score_norm"], n=5)
    out["quintile_passed"] = compute_deciles(out["passed_rate"], n=5)
    return out


def build_feature_matrix(
    schools_ctx: pd.DataFrame,
    geo: pd.DataFrame | None,
    region_feats: pd.DataFrame | None,
) -> pd.DataFrame:
    """Собирает финальный датафрейм признаков на уровне школы.

    Ожидает:
      * ``schools_ctx`` — из ``src.schools.load_context`` (контекст ОО)
      * ``geo`` — результат геокодирования + ``extract_admin_fields`` (опционально)
      * ``region_feats`` — показатели Росстата по регионам (опционально)

    Обязательная колонка: ``region_code`` (из логина).
    """
    from .io_utils import parse_school_login

    base = schools_ctx.copy()
    reg = parse_school_login(base["school_id"])
    base["region_code"] = reg["region_code"].values

    if geo is not None and not geo.empty:
        base = base.merge(
            geo[
                [
                    "school_id",
                    "lat",
                    "lon",
                    "osm_state",
                    "osm_county",
                    "osm_municipality",
                    "osm_settlement",
                    "osm_postcode",
                ]
            ],
            on="school_id",
            how="left",
        )
        # muni_id = state + county, но если геокодинга нет — fallback на регион.
        state = base["osm_state"].fillna("").astype("string").str.strip()
        county = base["osm_county"].fillna("").astype("string").str.strip()
        has_geo_admin = state.ne("") | county.ne("")
        base["muni_id"] = (
            state.where(has_geo_admin, "region_" + base["region_code"].astype("string"))
            + "|"
            + county.where(has_geo_admin, "")
        )

        # Простейшие пространственные признаки.
        base["lat_missing"] = base["lat"].isna().astype("Int8")
        base["lon_missing"] = base["lon"].isna().astype("Int8")
        reg_lat = base.groupby("region_code", dropna=False)["lat"].transform("median")
        reg_lon = base.groupby("region_code", dropna=False)["lon"].transform("median")
        lat_f = base["lat"].astype("Float64").fillna(reg_lat)
        lon_f = base["lon"].astype("Float64").fillna(reg_lon)
        # Если в регионе совсем нет координат, ставим общие медианы.
        lat_f = lat_f.fillna(lat_f.median())
        lon_f = lon_f.fillna(lon_f.median())
        base["lat_filled"] = lat_f
        base["lon_filled"] = lon_f

        lat0 = reg_lat.fillna(lat_f.median()).astype("Float64")
        lon0 = reg_lon.fillna(lon_f.median()).astype("Float64")
        # Haversine (км) до центроида региона.
        r = 6371.0
        dlat = np.radians(lat_f - lat0)
        dlon = np.radians(lon_f - lon0)
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(np.radians(lat_f))
            * np.cos(np.radians(lat0))
            * np.sin(dlon / 2.0) ** 2
        )
        base["dist_to_region_centroid_km"] = 2.0 * r * np.arcsin(np.sqrt(a.clip(0.0, 1.0)))
        base["geo_cell_1deg"] = lat_f.round(0).astype("string") + "_" + lon_f.round(0).astype("string")
    else:
        base["muni_id"] = base["region_code"].astype("string")
        base["lat_missing"] = 1
        base["lon_missing"] = 1
        base["lat_filled"] = np.nan
        base["lon_filled"] = np.nan
        base["dist_to_region_centroid_km"] = np.nan
        base["geo_cell_1deg"] = pd.Series(["NA"] * len(base), dtype="string")

    if region_feats is not None and not region_feats.empty:
        base = base.merge(
            region_feats.drop(columns=[c for c in ("region_name",) if c in region_feats.columns]),
            on="region_code",
            how="left",
        )
    base["region_code_str"] = base["region_code"].astype("string")
    base["settlement_type_str"] = base["settlement_type"].astype("string")
    base["settlement_size_str"] = base["settlement_size_code"].astype("string")
    base["region_x_settlement_type"] = (
        base["region_code_str"].fillna("NA") + "_" + base["settlement_type_str"].fillna("NA")
    )
    base["region_x_settlement_size"] = (
        base["region_code_str"].fillna("NA") + "_" + base["settlement_size_str"].fillna("NA")
    )
    # Стабильнее для моделей, чем "сырая" численность.
    base["log_n_pupils_total"] = np.log1p(base["n_pupils_total"].astype("Float64"))
    return base
