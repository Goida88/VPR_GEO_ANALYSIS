"""Утилиты чтения/записи и справочники."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import REFERENCES_DOCX


def load_region_dict() -> pd.DataFrame:
    """Возвращает справочник кодов субъектов РФ.

    Источник: первая таблица из `Справочники_2023.docx`.
    Колонки: ``region_code`` (int), ``region_name`` (str).
    """
    import docx  # python-docx

    doc = docx.Document(str(REFERENCES_DOCX))
    rows = []
    # Первая таблица — регионы; вторая (если есть) — предметы.
    if not doc.tables:
        raise RuntimeError("В справочнике нет таблиц")
    for row in doc.tables[0].rows:
        cells = [c.text.strip() for c in row.cells]
        if len(cells) < 2:
            continue
        code_txt, name = cells[0], cells[1]
        if not code_txt.isdigit():
            continue
        rows.append((int(code_txt), name))
    return pd.DataFrame(rows, columns=["region_code", "region_name"])


def parse_school_login(login: pd.Series) -> pd.DataFrame:
    """Разбирает логин ``schRRKKKNNNN`` на части.

    Формат: ``sch`` + 2 цифры кода региона + далее внутренний код.
    Возвращает DataFrame с колонками: ``school_id``, ``region_code``.
    """
    s = login.astype("string").str.strip()
    code = s.str.extract(r"^sch(\d{2})", expand=False)
    return pd.DataFrame(
        {
            "school_id": s,
            "region_code": pd.to_numeric(code, errors="coerce").astype("Int64"),
        }
    )


_RE_INT = re.compile(r"-?\d+")


def coerce_int(series: pd.Series) -> pd.Series:
    """Аккуратно приводит к ``Int64``: оставляет NA на мусорных строках."""
    if pd.api.types.is_integer_dtype(series):
        return series.astype("Int64")
    as_str = series.astype("string").str.strip()
    extracted = as_str.str.extract(r"^(-?\d+)$", expand=False)
    return pd.to_numeric(extracted, errors="coerce").astype("Int64")


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
