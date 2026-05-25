"""02: Готовим контекст ОО + адреса (без геокодирования).

Артефакты:
  data/interim/schools_context.parquet
  data/interim/schools_addresses.parquet
  data/interim/region_dict.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import INTERIM
from src.io_utils import load_region_dict, save_parquet
from src.schools import enrich_addresses, load_addresses, load_context


def main() -> None:
    print("Loading context...")
    ctx = load_context()
    print(f"  context rows: {len(ctx):,}")
    save_parquet(ctx, INTERIM / "schools_context.parquet")

    print("Loading addresses...")
    addr = enrich_addresses(load_addresses())
    print(f"  address rows: {len(addr):,}")
    save_parquet(addr, INTERIM / "schools_addresses.parquet")

    print("Loading region dictionary...")
    reg = load_region_dict()
    print(f"  regions: {len(reg)}")
    save_parquet(reg, INTERIM / "region_dict.parquet")


if __name__ == "__main__":
    main()
