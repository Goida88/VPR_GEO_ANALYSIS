"""Пути и константы проекта."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS = REPORTS / "metrics"

for _p in (INTERIM, PROCESSED, EXTERNAL, FIGURES, METRICS):
    _p.mkdir(parents=True, exist_ok=True)

PUPILS_CSV = RAW / "pupils_ruma456_2019_2020.csv"
CONTEXT_XLSX = RAW / "Конт_данныеОО.xlsx"
ADDRESS_XLSX = RAW / "ОО_адрес_ВКРБ_ОО-1.xlsx"
REFERENCES_DOCX = RAW / "Справочники_2023.docx"

# Максимальные баллы за КИМ (из База.txt).
# Ключ: (класс, код_предмета), значение: максимальный балл.
# 1 — Русский язык, 2 — Математика.
MAX_SCORES: dict[tuple[int, int], int] = {
    (4, 1): 38,
    (5, 1): 45,
    (6, 1): 45,
    (4, 2): 20,
    (5, 2): 20,
    (6, 2): 20,
}

SUBJECT_NAMES = {1: "RU", 2: "MA"}

# Сколько децилей (обычно 10).
N_QUANTILES = 10

RANDOM_SEED = 42

BEST_CLF_MODEL = "lightgbm_tuned"
