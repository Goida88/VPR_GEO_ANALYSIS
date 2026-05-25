"""Единая палитра графиков для ВКР: спокойные синие/бирюзовые тона, без «кислотной» радуги."""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

# Текст и сетка
TEXT = "#1e293b"
GRID = "#e2e8f0"
AXIS = "#94a3b8"

# Три ряда столбиков (Accuracy / Within±1 / Within±2)
BLUE = "#1e4a7a"
TEAL = "#0d6b5c"
AMBER = "#9a6b2d"

# Квинтили — градиент одного синего (от тёмного к светлому)
QUINTILE_BARS = ["#0f2744", "#1e4a7a", "#2a6fa0", "#5a8fc4", "#8eb4d9"]

# Линии моделей на CV (устойчивые к перестановке порядка)
LINE_DUMMY = "#64748b"
LINE_RF = "#1e4a7a"
LINE_LGBM = "#0d6b5c"
LINE_EXTRA = "#6b4c7a"

# Вспомогательные линии на barh
REF_LINE = "#b45309"

# Тепловая карта ошибок (белый → синий)
CMAP_CONFUSION = LinearSegmentedColormap.from_list(
    "thesis_blues",
    ["#f8fafc", "#dbeafe", "#60a5fa", "#1e40af", "#172554"],
)

# Слайд «геофакторы»: три панели различаются оттенками одной гаммы
SLIDE_BAR = "#2a5580"
SLIDE_SCATTER_A = "#1e4a7a"
SLIDE_SCATTER_B = "#2f6d8f"

# Baseline столбец (MAE и т.п.)
BAR_MUTED = "#94a3b8"


def model_line_color(model_name: str) -> str:
    n = model_name.lower()
    if "dummy" in n:
        return LINE_DUMMY
    if "random_forest" in n or n == "random_forest":
        return LINE_RF
    if "lightgbm" in n:
        return LINE_LGBM
    if "extra" in n:
        return LINE_EXTRA
    return LINE_RF


def apply_matplotlib_defaults() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "grid.color": GRID,
            "grid.alpha": 1.0,
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
        }
    )


# Подписи признаков для графика важности (как в таблице признаков ВКР)
FEATURE_LABEL_RU: dict[str, str] = {
    "settlement_type": "Тип поселения (код)",
    "settlement_size_code": "Размер НП (код)",
    "settlement_size_mid": "Численность НП (середина интервала)",
    "is_special": "Коррекционная школа",
    "n_pupils_total": "Число обучающихся",
    "region_code": "Код региона",
    "lat": "Широта",
    "lon": "Долгота",
    "lat_missing": "Пропуск широты",
    "lon_missing": "Пропуск долготы",
    "lat_filled": "Широта (с заполнением)",
    "lon_filled": "Долгота (с заполнением)",
    "dist_to_region_centroid_km": "Расстояние до центроида региона, км",
    "population": "Население региона",
    "area_km2": "Площадь региона, км²",
    "urban_share": "Доля городского населения, %",
    "gdp_per_capita": "ВРП на душу населения",
    "avg_salary": "Средняя зарплата по региону",
    "pop_density": "Плотность населения",
    "log_n_pupils_total": "log(число обучающихся)",
    "mun_salary_enterprise_median": "Мед. зарплата на предприятиях (мун.)",
    "mun_road_bad_share_median": "Мед. доля дорог с плохим покрытием (мун.)",
    "mun_sme_per_10k_median": "МСП на 10 тыс. населения (мун.)",
    "mun_budget_income_median": "Мед. доход местного бюджета (мун.)",
    "mun_tax_income_share_median": "Доля налоговых доходов бюджета (мун.)",
    "mun_phone_villages_median": "Доля сёл с телефонной связью (мун.)",
    "mun_road_len_median": "Мед. длина дорог (мун.)",
    "mun_budget_income_log": "log(доход бюджета МО)",
    "settlement_type_raw": "Тип поселения (текст)",
    "settlement_name_ctx": "Название населённого пункта",
    "muni_id": "Идентификатор муниципалитета",
    "geo_cell_1deg": "Географическая ячейка 1°×1°",
    "region_code_str": "Код региона (строка)",
    "settlement_type_str": "Тип поселения (строка)",
    "settlement_size_str": "Размер НП (строка)",
    "region_x_settlement_type": "Регион × тип поселения",
    "region_x_settlement_size": "Регион × размер НП",
}


def translate_feature_name(name: str, *, ohe_suffix_max: int = 38) -> str:
    """Переводит имя признака после препроцессора (в т.ч. OHE) в короткую русскую подпись."""
    s = str(name).strip()
    for prefix in ("num__", "cat__", "te__", "remainder__"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    if s in FEATURE_LABEL_RU:
        return FEATURE_LABEL_RU[s]
    if "__" in s:
        tail = s.split("__", 1)[-1]
        if tail in FEATURE_LABEL_RU:
            return FEATURE_LABEL_RU[tail]
        s = tail
    for k, v in sorted(FEATURE_LABEL_RU.items(), key=lambda kv: -len(kv[0])):
        pref = k + "_"
        if s.startswith(pref):
            rest = s[len(pref) :]
            if len(rest) > ohe_suffix_max:
                rest = rest[: ohe_suffix_max - 1] + "…"
            return f"{v}: {rest}"
    if len(s) > 55:
        return s[:52] + "…"
    return s
