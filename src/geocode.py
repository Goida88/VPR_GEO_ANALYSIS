"""Геокодирование адресов школ с кэшем на диске.

Поддерживаются провайдеры:
  * ``nominatim`` (OSM)
  * ``arcgis`` (резерв, если Nominatim блокирует запросы)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from geopy.exc import (
    GeocoderInsufficientPrivileges,
    GeocoderQuotaExceeded,
    GeocoderServiceError,
    GeocoderTimedOut,
)
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import ArcGIS, Nominatim
from tqdm import tqdm

from .config import EXTERNAL


CACHE_PATH = EXTERNAL / "geocode_cache.jsonl"
RESULT_PATH = EXTERNAL / "schools_geocoded.parquet"

USER_AGENT = "edu-geofactors-thesis/1.0 (contact: thesis@example.com)"


def _load_cache(path: Path = CACHE_PATH) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = rec.get("cache_key") or rec.get("query")
            if key:
                cache[key] = rec
    return cache


def _append_cache(record: dict, path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _flatten(result, provider: str) -> dict:
    if result is None:
        return {
            "lat": None,
            "lon": None,
            "display_name": None,
            "address": None,
            "importance": None,
            "provider": provider,
        }
    raw = getattr(result, "raw", {}) or {}
    if provider == "arcgis":
        address = {
            "state": raw.get("Region") or raw.get("region"),
            "city": raw.get("City") or raw.get("city"),
            "county": raw.get("Subregion") or raw.get("subregion"),
            "postcode": raw.get("Postal") or raw.get("postal"),
        }
        display_name = raw.get("LongLabel") or raw.get("Match_addr")
        importance = raw.get("Score")
    else:
        address = raw.get("address")
        display_name = raw.get("display_name")
        importance = raw.get("importance")
    return {
        "lat": float(result.latitude) if result.latitude is not None else None,
        "lon": float(result.longitude) if result.longitude is not None else None,
        "display_name": display_name,
        "address": address,
        "importance": importance,
        "provider": provider,
    }


def geocode_many(
    addresses: pd.DataFrame,
    *,
    address_col: str = "clean",
    limit: Optional[int] = None,
    min_delay_sec: float = 1.1,
    user_agent: str = USER_AGENT,
    provider: str = "nominatim",
) -> pd.DataFrame:
    """Геокодирует таблицу ``addresses`` (должна содержать ``school_id`` и ``address_col``).

    Кэширует ответы построчно в JSONL. Возвращает DataFrame со школой + координаты/адрес.
    """
    cache = _load_cache()
    provider = provider.lower()
    if provider == "nominatim":
        geolocator = Nominatim(user_agent=user_agent, timeout=20)
        geocode = RateLimiter(
            geolocator.geocode,
            min_delay_seconds=min_delay_sec,
            max_retries=2,
            swallow_exceptions=False,
        )
    elif provider == "arcgis":
        geolocator = ArcGIS(timeout=20)
        geocode = RateLimiter(
            geolocator.geocode,
            min_delay_seconds=max(0.2, min_delay_sec),
            max_retries=2,
            swallow_exceptions=False,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    rows = addresses[["school_id", address_col]].dropna().copy()
    rows = rows.rename(columns={address_col: "query"})
    if limit is not None:
        rows = rows.head(limit)

    results = []
    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="geocoding"):
        q = r["query"]
        cache_key = f"{provider}|{q}"
        if cache_key in cache:
            flat = cache[cache_key]
        else:
            try:
                if provider == "nominatim":
                    res = geocode(q, addressdetails=True, language="ru", country_codes="ru")
                else:
                    res = geocode(f"{q}, Россия")
                flat = _flatten(res, provider=provider)
            except (GeocoderTimedOut, GeocoderServiceError, GeocoderQuotaExceeded):
                time.sleep(5)
                try:
                    if provider == "nominatim":
                        res = geocode(q, addressdetails=True, language="ru", country_codes="ru")
                    else:
                        res = geocode(f"{q}, Россия")
                    flat = _flatten(res, provider=provider)
                except GeocoderInsufficientPrivileges:
                    flat = _flatten(None, provider=provider)
                except Exception:
                    flat = _flatten(None, provider=provider)
            except GeocoderInsufficientPrivileges:
                flat = _flatten(None, provider=provider)
            flat["cache_key"] = cache_key
            flat["query"] = q
            _append_cache(flat)
            cache[cache_key] = flat
        results.append({"school_id": r["school_id"], **flat})

    return pd.DataFrame(results)


def extract_admin_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Извлекает из ``address`` (dict) поля ``state``, ``county``, ``municipality``,
    ``city``, ``town``, ``village`` в отдельные колонки."""
    fields = [
        "state",
        "region",
        "county",
        "municipality",
        "city_district",
        "city",
        "town",
        "village",
        "hamlet",
        "suburb",
        "postcode",
    ]
    out = df.copy()
    for fld in fields:
        out[f"osm_{fld}"] = out["address"].map(
            lambda x, f=fld: x.get(f) if isinstance(x, dict) else None
        )
    # «Лучшее» имя населённого пункта
    out["osm_settlement"] = (
        out["osm_city"]
        .fillna(out["osm_town"])
        .fillna(out["osm_village"])
        .fillna(out["osm_hamlet"])
        .fillna(out["osm_suburb"])
    )
    return out
