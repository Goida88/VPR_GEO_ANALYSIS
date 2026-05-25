"""05: Сборка фичей и таргетов на уровне школы/МО/региона.

Артефакты:
  data/processed/school_features.parquet
  data/processed/school_targets.parquet
  data/processed/school_model_dataset.parquet
  data/processed/muni_targets.parquet
  data/processed/region_targets.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EXTERNAL, INTERIM, PROCESSED
from src.external import load_muni_region_agg_features, load_region_features
from src.features import aggregate_to_municipality, build_feature_matrix, build_school_targets
from src.io_utils import load_parquet, save_parquet


def build_region_targets(school_targets: pd.DataFrame) -> pd.DataFrame:
    tmp = school_targets.copy()
    tmp["region_code"] = pd.to_numeric(tmp["school_id"].str[3:5], errors="coerce").astype("Int64")

    def wmean(g: pd.DataFrame, col: str) -> float:
        x = g[col].astype("Float64")
        w = g["n_pupils"].astype("Float64")
        m = x.notna() & (w > 0)
        if not m.any():
            return float("nan")
        return float((x[m] * w[m]).sum() / w[m].sum())

    rows = []
    for r, g in tmp.groupby("region_code"):
        rows.append(
            {
                "region_code": r,
                "n_schools": len(g),
                "n_pupils": int(g["n_pupils"].sum()),
                "score_norm": wmean(g, "score_norm"),
                "passed_rate": wmean(g, "passed_rate"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    schools_yearly = load_parquet(INTERIM / "schools_yearly.parquet")
    schools_ctx = load_parquet(INTERIM / "schools_context.parquet")

    geo_path = EXTERNAL / "schools_geocoded.parquet"
    geo = load_parquet(geo_path) if geo_path.exists() else None

    region_csv = EXTERNAL / "rosstat_regions.csv"
    region_feats = load_region_features(region_csv) if region_csv.exists() else None
    muni_region_csv = EXTERNAL / "rosstat_muni_region_agg.csv"
    muni_region_feats = load_muni_region_agg_features(muni_region_csv) if muni_region_csv.exists() else None

    school_features = build_feature_matrix(schools_ctx, geo, region_feats)
    if muni_region_feats is not None and not muni_region_feats.empty:
        school_features = school_features.merge(muni_region_feats, on="region_code", how="left")
    school_targets = build_school_targets(schools_yearly)

    model_df = school_features.merge(school_targets, on="school_id", how="inner")

    muni_targets = aggregate_to_municipality(school_features, school_targets, muni_col="muni_id")
    region_targets = build_region_targets(school_targets)

    save_parquet(school_features, PROCESSED / "school_features.parquet")
    save_parquet(school_targets, PROCESSED / "school_targets.parquet")
    save_parquet(model_df, PROCESSED / "school_model_dataset.parquet")
    save_parquet(muni_targets, PROCESSED / "muni_targets.parquet")
    save_parquet(region_targets, PROCESSED / "region_targets.parquet")

    print(f"school features: {school_features.shape}")
    print(f"school targets:  {school_targets.shape}")
    print(f"model dataset:   {model_df.shape}")
    print(f"muni targets:    {muni_targets.shape}")
    print(f"region targets:  {region_targets.shape}")


if __name__ == "__main__":
    main()
