"""Загрузка и нормализация данных по ОО: контекст + адреса."""
from __future__ import annotations

import re

import pandas as pd

from .config import ADDRESS_XLSX, CONTEXT_XLSX


CTX_RENAME = {
    "Логин ОО": "school_id",
    "Где расположена образовательная организация?": "settlement_type_raw",
    "Наименование населенного пункта": "settlement_name_ctx",
    "Размер населенного пункта": "settlement_size_raw",
    "ОО является специальной (коррекционной)": "is_special_raw",
    "Количество обучающихся в ОО (в сумме по всем классам)": "n_pupils_total",
}

ADDR_RENAME = {"Логин ОО": "school_id", "Адрес": "address_raw"}


# Тип НП: код 1..4 из категории «Где расположена образовательная организация?».
SETTLEMENT_TYPE_CODES = {
    "1. Столица субъекта РФ": 1,
    "2. Город": 2,
    "3. Населенный пункт городского типа (рабочий поселок, поселок городского типа и пр.)": 3,
    "4. Населенный пункт сельского типа (село, хутор, деревня и пр.)": 4,
}

# Размер НП: код 1..8 (по порядку из источника) + представительная численность
# (медиана интервала, для построения численного признака).
SETTLEMENT_SIZE_CODES = {
    "1. Менее 1 тыс. человек": (1, 500),
    "2. 1–5 тыс. человек": (2, 3_000),
    "3. 5–10 тыс. чел": (3, 7_500),
    "4. 10–50 тыс. человек": (4, 30_000),
    "5. 50–100 тыс. человек": (5, 75_000),
    "6. 100–450 тыс. человек": (6, 275_000),
    "7. 450–680 тыс. человек": (7, 565_000),
    "8. Более 680 тыс. человек": (8, 1_000_000),
}


def load_context(path=CONTEXT_XLSX) -> pd.DataFrame:
    """Читает контекстные данные ОО (лист 1) с корректными заголовками."""
    df = pd.read_excel(path, sheet_name="Лист1", header=0)

    # Первая строка после заголовка — иногда повторённые заголовки; страхуемся.
    if df.iloc[0, 0] == "Логин ОО":
        df = df.iloc[1:].reset_index(drop=True)

    df = df.rename(columns=CTX_RENAME)
    df["school_id"] = df["school_id"].astype("string").str.strip()
    df = df.dropna(subset=["school_id"]).copy()

    df["settlement_type"] = df["settlement_type_raw"].map(SETTLEMENT_TYPE_CODES).astype("Int8")
    size = df["settlement_size_raw"].map(SETTLEMENT_SIZE_CODES)
    df["settlement_size_code"] = size.map(lambda x: x[0] if isinstance(x, tuple) else None).astype(
        "Int8"
    )
    df["settlement_size_mid"] = size.map(
        lambda x: x[1] if isinstance(x, tuple) else None
    ).astype("Float64")

    is_special = df["is_special_raw"].astype("string").str.strip().str.lower()
    df["is_special"] = (is_special == "да").astype("Int8")

    df["n_pupils_total"] = pd.to_numeric(df["n_pupils_total"], errors="coerce").astype("Int64")

    keep = [
        "school_id",
        "settlement_type",
        "settlement_type_raw",
        "settlement_name_ctx",
        "settlement_size_code",
        "settlement_size_mid",
        "is_special",
        "n_pupils_total",
    ]
    return df[keep]


_RE_POSTAL = re.compile(r"\b\d{6}\b")


def load_addresses(path=ADDRESS_XLSX) -> pd.DataFrame:
    """Читает сырые адреса ОО."""
    df = pd.read_excel(path, sheet_name="Лист3", header=0)
    df = df.rename(columns=ADDR_RENAME)
    df["school_id"] = df["school_id"].astype("string").str.strip()
    df["address_raw"] = df["address_raw"].astype("string").str.strip()
    df = df.dropna(subset=["school_id", "address_raw"]).copy()
    return df


def parse_address(addr: str) -> dict:
    """Грубый разбор адреса: почтовый индекс + чистая строка без индекса.

    Полный парсинг района/населённого пункта делегируем Nominatim на этапе
    геокодирования — он вернёт структурированные поля в ``addresstype``/``address``.
    """
    if not isinstance(addr, str):
        return {"postal_code": None, "clean": None}
    s = addr.strip()
    postal = None
    m = _RE_POSTAL.search(s)
    if m:
        postal = m.group(0)
        s = (s[: m.start()] + s[m.end() :]).strip(" ,")
    return {"postal_code": postal, "clean": s}


def enrich_addresses(addresses: pd.DataFrame) -> pd.DataFrame:
    parsed = addresses["address_raw"].map(parse_address).apply(pd.Series)
    return pd.concat([addresses, parsed], axis=1)
