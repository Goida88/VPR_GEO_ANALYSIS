"""01: Чистим pupils CSV и агрегируем до уровня (school x year).

Артефакты:
  data/interim/pupils_clean.parquet     — записи учеников (очищенные)
  data/interim/schools_yearly.parquet   — сводка по школеxгоду
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import INTERIM
from src.io_utils import save_parquet
from src.pupils import aggregate_to_school, clean_pupils, load_pupils_raw


def main() -> None:
    print("Reading pupils CSV...")
    raw = load_pupils_raw()
    print(f"  raw rows: {len(raw):,}")

    print("Cleaning...")
    clean = clean_pupils(raw)
    print(f"  clean rows: {len(clean):,} (dropped: {clean.attrs.get('dropped_rows', 0):,})")
    print(f"  unique schools: {clean['school_id'].nunique():,}")
    print(f"  unique regions: {clean['region_code'].nunique()}")

    out_clean = INTERIM / "pupils_clean.parquet"
    save_parquet(clean, out_clean)
    print(f"  -> {out_clean}")

    print("Aggregating to school x year...")
    agg = aggregate_to_school(clean)
    print(f"  rows: {len(agg):,}, cols: {len(agg.columns)}")

    out_agg = INTERIM / "schools_yearly.parquet"
    save_parquet(agg, out_agg)
    print(f"  -> {out_agg}")


if __name__ == "__main__":
    main()
