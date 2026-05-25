"""Загрузка, очистка и агрегация записей учеников до уровня школы."""
from __future__ import annotations

import pandas as pd

from .config import MAX_SCORES, PUPILS_CSV, SUBJECT_NAMES
from .io_utils import coerce_int, parse_school_login


RAW_COLUMNS = ["Класс", "Код_предмета", "ЛогинОО", "Код_ученика", "Балл", "Отметка", "Year"]
RENAME = {
    "Класс": "grade",
    "Код_предмета": "subject_code",
    "ЛогинОО": "school_id",
    "Код_ученика": "pupil_id",
    "Балл": "score",
    "Отметка": "mark",
    "Year": "year",
}


def load_pupils_raw(path=PUPILS_CSV) -> pd.DataFrame:
    """Читает CSV как есть (с типами), без очистки."""
    df = pd.read_csv(
        path,
        encoding="utf-8",
        dtype="string",
        na_values=[" ", ""],
    )
    df = df[RAW_COLUMNS].rename(columns=RENAME)
    return df


def clean_pupils(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит типы и отфильтровывает мусорные строки."""
    out = df.copy()
    for col in ("grade", "subject_code", "pupil_id", "score", "mark", "year"):
        out[col] = coerce_int(out[col])

    # школу оставляем как строку
    out["school_id"] = out["school_id"].astype("string").str.strip()

    # допустимые значения
    mask = (
        out["grade"].isin([4, 5, 6])
        & out["subject_code"].isin([1, 2])
        & out["school_id"].str.startswith("sch", na=False)
        & out["score"].notna()
        & out["mark"].between(2, 5, inclusive="both")
        & out["year"].isin([2019, 2020])
    )
    dropped = (~mask).sum()
    out = out.loc[mask].copy()
    out.attrs["dropped_rows"] = int(dropped)

    # нормированный балл: доля от максимума по (класс, предмет)
    max_map = pd.Series(MAX_SCORES)
    key = list(zip(out["grade"].astype(int), out["subject_code"].astype(int)))
    out["max_score"] = [max_map.get(k, pd.NA) for k in key]
    out["max_score"] = pd.to_numeric(out["max_score"], errors="coerce").astype("Int64")
    out["score_norm"] = out["score"].astype("Float64") / out["max_score"].astype("Float64")
    # отбрасываем заведомо невалидные score > max_score
    out = out[(out["score_norm"].notna()) & (out["score_norm"] <= 1.0)].copy()

    out["passed"] = (out["mark"] >= 3).astype("Int8")
    out["excellent"] = (out["mark"] >= 4).astype("Int8")

    # регион из логина
    reg = parse_school_login(out["school_id"])
    out["region_code"] = reg["region_code"].values

    out["subject"] = out["subject_code"].map(SUBJECT_NAMES)

    return out.reset_index(drop=True)


def aggregate_to_school(pupils_clean: pd.DataFrame) -> pd.DataFrame:
    """Агрегирует до уровня `(school, year)`: средние показатели + по каждому предмету/классу.

    Возвращает «широкую» таблицу: по одной строке на школу×год,
    с префиксами ``all_``, ``ru4_``, ``ma5_`` и т.д.
    """
    d = pupils_clean

    def agg_block(subset: pd.DataFrame, prefix: str) -> pd.DataFrame:
        if subset.empty:
            return pd.DataFrame(columns=["school_id", "year"]).astype(
                {"school_id": "string", "year": "Int64"}
            )
        g = subset.groupby(["school_id", "year"], observed=True)
        out = g.agg(
            **{
                f"{prefix}_n_pupils": ("pupil_id", "count"),
                f"{prefix}_score_norm_mean": ("score_norm", "mean"),
                f"{prefix}_score_norm_median": ("score_norm", "median"),
                f"{prefix}_mark_mean": ("mark", "mean"),
                f"{prefix}_passed_rate": ("passed", "mean"),
                f"{prefix}_excellent_rate": ("excellent", "mean"),
            }
        ).reset_index()
        return out

    base = agg_block(d, "all")

    blocks = [base]
    for (grade, subj), sub in d.groupby(["grade", "subject_code"], observed=True):
        prefix = f"{SUBJECT_NAMES[int(subj)].lower()}{int(grade)}"
        blocks.append(agg_block(sub, prefix))

    school = blocks[0]
    for block in blocks[1:]:
        school = school.merge(block, on=["school_id", "year"], how="left")

    reg = parse_school_login(school["school_id"])
    school["region_code"] = reg["region_code"].values

    return school.reset_index(drop=True)
