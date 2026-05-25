"""03: Геокодирование адресов.

ВНИМАНИЕ: для `nominatim` ~37 тыс. школ × ~1.1 сек/запрос = около 11–12 часов.
Скрипт безопасен для перезапуска — кэширует ответы в JSONL.

Использование (поэтапно):
    python scripts/03_geocode.py --limit 200    # тест на маленьком батче
    python scripts/03_geocode.py                 # полный прогон

Артефакт:
  data/external/geocode_cache.jsonl
  data/external/schools_geocoded.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EXTERNAL, INTERIM
from src.geocode import RESULT_PATH, extract_admin_fields, geocode_many
from src.io_utils import load_parquet, save_parquet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="ограничить число школ (для теста)")
    parser.add_argument(
        "--delay", type=float, default=1.1, help="задержка между запросами (>=1 сек по политике OSM)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="nominatim",
        choices=["nominatim", "arcgis"],
        help="провайдер геокодинга (arcgis как резерв, если OSM недоступен)",
    )
    args = parser.parse_args()

    addr = load_parquet(INTERIM / "schools_addresses.parquet")
    print(f"addresses to geocode: {len(addr):,}")

    geo = geocode_many(
        addr,
        address_col="clean",
        limit=args.limit,
        min_delay_sec=args.delay,
        provider=args.provider,
    )
    geo = extract_admin_fields(geo)

    print(f"geocoded rows: {len(geo):,}, with coords: {geo['lat'].notna().sum():,}")
    save_parquet(geo, RESULT_PATH)
    print(f"-> {RESULT_PATH}")


if __name__ == "__main__":
    main()
