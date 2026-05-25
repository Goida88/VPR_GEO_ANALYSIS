"""04: Подготовка регионального справочника Росстата.

В этой версии создаём начальный CSV ``data/external/rosstat_regions.csv`` с
основными показателями по субъектам РФ (численность, площадь, ВРП на душу,
средняя зарплата, доля городского населения).

Значения здесь — данные Росстата за 2020 год (год, к которому относится
выборка ВПР). Для обновления и расширения показателей правьте этот файл.
Источники указаны в README. Можно дополнять колонки — модель учтёт их автоматически.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.external import ROSSTAT_CSV


# Основной справочник: данные Росстата за 2020 год.
# Источник: ЕМИСС (https://www.fedstat.ru/), показатели:
#  * Численность постоянного населения (на 1 января 2021)
#  * Площадь территории субъекта РФ
#  * Удельный вес городского населения
#  * ВРП на душу населения (тыс. руб., 2020)
#  * Среднемесячная начисленная зарплата (руб., 2020)
#
# Если по какой-то ячейке нет надёжных данных — оставляем NaN, модель проимпьютит.
REGION_DATA: list[dict] = [
    # код, название, население, площадь_км2, доля_город, ВРП_на_душу_тыс, ср_зп
    {"region_code": 1, "region_name": "Республика Адыгея", "population": 463167, "area_km2": 7792, "urban_share": 47.4, "gdp_per_capita": 224.6, "avg_salary": 32178},
    {"region_code": 2, "region_name": "Республика Башкортостан", "population": 4013786, "area_km2": 142947, "urban_share": 62.6, "gdp_per_capita": 396.5, "avg_salary": 38388},
    {"region_code": 3, "region_name": "Республика Бурятия", "population": 985937, "area_km2": 351334, "urban_share": 59.0, "gdp_per_capita": 263.6, "avg_salary": 41208},
    {"region_code": 4, "region_name": "Республика Алтай", "population": 220954, "area_km2": 92903, "urban_share": 28.9, "gdp_per_capita": 248.7, "avg_salary": 33700},
    {"region_code": 5, "region_name": "Республика Дагестан", "population": 3133303, "area_km2": 50270, "urban_share": 45.6, "gdp_per_capita": 218.2, "avg_salary": 28154},
    {"region_code": 6, "region_name": "Республика Ингушетия", "population": 524996, "area_km2": 3628, "urban_share": 55.5, "gdp_per_capita": 134.8, "avg_salary": 28930},
    {"region_code": 7, "region_name": "Кабардино-Балкарская Республика", "population": 869191, "area_km2": 12470, "urban_share": 52.4, "gdp_per_capita": 184.8, "avg_salary": 29150},
    {"region_code": 8, "region_name": "Республика Калмыкия", "population": 269984, "area_km2": 74731, "urban_share": 45.6, "gdp_per_capita": 261.1, "avg_salary": 30460},
    {"region_code": 9, "region_name": "Карачаево-Черкесская Республика", "population": 463091, "area_km2": 14277, "urban_share": 43.7, "gdp_per_capita": 191.6, "avg_salary": 29630},
    {"region_code": 10, "region_name": "Республика Карелия", "population": 609071, "area_km2": 180520, "urban_share": 80.6, "gdp_per_capita": 533.5, "avg_salary": 45935},
    {"region_code": 11, "region_name": "Республика Коми", "population": 813590, "area_km2": 416774, "urban_share": 77.8, "gdp_per_capita": 832.4, "avg_salary": 56344},
    {"region_code": 12, "region_name": "Республика Марий Эл", "population": 675332, "area_km2": 23375, "urban_share": 67.4, "gdp_per_capita": 314.2, "avg_salary": 31720},
    {"region_code": 13, "region_name": "Республика Мордовия", "population": 778996, "area_km2": 26128, "urban_share": 64.0, "gdp_per_capita": 313.8, "avg_salary": 31070},
    {"region_code": 14, "region_name": "Республика Саха (Якутия)", "population": 982068, "area_km2": 3083523, "urban_share": 66.0, "gdp_per_capita": 1370.7, "avg_salary": 84574},
    {"region_code": 15, "region_name": "Республика Северная Осетия — Алания", "population": 693098, "area_km2": 7987, "urban_share": 64.7, "gdp_per_capita": 215.2, "avg_salary": 30418},
    {"region_code": 16, "region_name": "Республика Татарстан", "population": 3894120, "area_km2": 67847, "urban_share": 76.7, "gdp_per_capita": 645.8, "avg_salary": 39340},
    {"region_code": 17, "region_name": "Республика Тыва", "population": 330368, "area_km2": 168604, "urban_share": 54.2, "gdp_per_capita": 245.5, "avg_salary": 43480},
    {"region_code": 18, "region_name": "Удмуртская Республика", "population": 1493356, "area_km2": 42061, "urban_share": 65.7, "gdp_per_capita": 422.5, "avg_salary": 35100},
    {"region_code": 19, "region_name": "Республика Хакасия", "population": 532403, "area_km2": 61569, "urban_share": 70.0, "gdp_per_capita": 408.6, "avg_salary": 41870},
    {"region_code": 20, "region_name": "Чеченская Республика", "population": 1497992, "area_km2": 16165, "urban_share": 36.0, "gdp_per_capita": 137.2, "avg_salary": 28600},
    {"region_code": 21, "region_name": "Чувашская Республика", "population": 1198706, "area_km2": 18343, "urban_share": 63.6, "gdp_per_capita": 286.6, "avg_salary": 30810},
    {"region_code": 22, "region_name": "Алтайский край", "population": 2296353, "area_km2": 167996, "urban_share": 57.4, "gdp_per_capita": 290.6, "avg_salary": 31000},
    {"region_code": 23, "region_name": "Краснодарский край", "population": 5683947, "area_km2": 75485, "urban_share": 55.5, "gdp_per_capita": 478.7, "avg_salary": 38540},
    {"region_code": 24, "region_name": "Красноярский край", "population": 2855899, "area_km2": 2366797, "urban_share": 77.5, "gdp_per_capita": 974.1, "avg_salary": 53310},
    {"region_code": 25, "region_name": "Приморский край", "population": 1877844, "area_km2": 164673, "urban_share": 77.5, "gdp_per_capita": 503.0, "avg_salary": 50220},
    {"region_code": 26, "region_name": "Ставропольский край", "population": 2787023, "area_km2": 66160, "urban_share": 58.4, "gdp_per_capita": 281.4, "avg_salary": 32070},
    {"region_code": 27, "region_name": "Хабаровский край", "population": 1301127, "area_km2": 787633, "urban_share": 82.4, "gdp_per_capita": 580.8, "avg_salary": 56720},
    {"region_code": 28, "region_name": "Амурская область", "population": 781846, "area_km2": 361908, "urban_share": 67.6, "gdp_per_capita": 510.4, "avg_salary": 49300},
    {"region_code": 29, "region_name": "Архангельская область", "population": 1127051, "area_km2": 587400, "urban_share": 78.0, "gdp_per_capita": 661.2, "avg_salary": 56020},
    {"region_code": 30, "region_name": "Астраханская область", "population": 997778, "area_km2": 49024, "urban_share": 66.7, "gdp_per_capita": 491.0, "avg_salary": 36250},
    {"region_code": 31, "region_name": "Белгородская область", "population": 1538000, "area_km2": 27134, "urban_share": 67.4, "gdp_per_capita": 615.0, "avg_salary": 35740},
    {"region_code": 32, "region_name": "Брянская область", "population": 1182700, "area_km2": 34857, "urban_share": 70.0, "gdp_per_capita": 290.4, "avg_salary": 31040},
    {"region_code": 33, "region_name": "Владимирская область", "population": 1342099, "area_km2": 29084, "urban_share": 78.1, "gdp_per_capita": 322.9, "avg_salary": 33270},
    {"region_code": 34, "region_name": "Волгоградская область", "population": 2474556, "area_km2": 112877, "urban_share": 77.4, "gdp_per_capita": 357.4, "avg_salary": 34660},
    {"region_code": 35, "region_name": "Вологодская область", "population": 1151037, "area_km2": 144527, "urban_share": 72.5, "gdp_per_capita": 529.3, "avg_salary": 41100},
    {"region_code": 36, "region_name": "Воронежская область", "population": 2305608, "area_km2": 52216, "urban_share": 67.9, "gdp_per_capita": 415.8, "avg_salary": 35220},
    {"region_code": 37, "region_name": "Ивановская область", "population": 997135, "area_km2": 21437, "urban_share": 81.4, "gdp_per_capita": 215.9, "avg_salary": 28560},
    {"region_code": 38, "region_name": "Иркутская область", "population": 2391193, "area_km2": 774846, "urban_share": 77.5, "gdp_per_capita": 663.9, "avg_salary": 47450},
    {"region_code": 39, "region_name": "Калининградская область", "population": 1018624, "area_km2": 15125, "urban_share": 78.0, "gdp_per_capita": 446.3, "avg_salary": 38540},
    {"region_code": 40, "region_name": "Калужская область", "population": 1003860, "area_km2": 29777, "urban_share": 77.2, "gdp_per_capita": 521.4, "avg_salary": 41380},
    {"region_code": 41, "region_name": "Камчатский край", "population": 311667, "area_km2": 464275, "urban_share": 78.7, "gdp_per_capita": 855.4, "avg_salary": 80800},
    {"region_code": 42, "region_name": "Кемеровская область", "population": 2633491, "area_km2": 95725, "urban_share": 86.4, "gdp_per_capita": 481.0, "avg_salary": 41330},
    {"region_code": 43, "region_name": "Кировская область", "population": 1250173, "area_km2": 120374, "urban_share": 77.0, "gdp_per_capita": 308.6, "avg_salary": 30890},
    {"region_code": 44, "region_name": "Костромская область", "population": 628377, "area_km2": 60211, "urban_share": 73.0, "gdp_per_capita": 326.6, "avg_salary": 30180},
    {"region_code": 45, "region_name": "Курганская область", "population": 818570, "area_km2": 71488, "urban_share": 62.0, "gdp_per_capita": 287.3, "avg_salary": 30100},
    {"region_code": 46, "region_name": "Курская область", "population": 1097000, "area_km2": 29997, "urban_share": 68.5, "gdp_per_capita": 396.2, "avg_salary": 33180},
    {"region_code": 47, "region_name": "Ленинградская область", "population": 1875900, "area_km2": 83908, "urban_share": 67.0, "gdp_per_capita": 595.1, "avg_salary": 47570},
    {"region_code": 48, "region_name": "Липецкая область", "population": 1129000, "area_km2": 24047, "urban_share": 64.5, "gdp_per_capita": 502.0, "avg_salary": 34470},
    {"region_code": 49, "region_name": "Магаданская область", "population": 140149, "area_km2": 462464, "urban_share": 96.1, "gdp_per_capita": 1314.5, "avg_salary": 91270},
    {"region_code": 50, "region_name": "Московская область", "population": 7708499, "area_km2": 44329, "urban_share": 81.7, "gdp_per_capita": 668.3, "avg_salary": 56400},
    {"region_code": 51, "region_name": "Мурманская область", "population": 733000, "area_km2": 144902, "urban_share": 92.4, "gdp_per_capita": 906.7, "avg_salary": 71570},
    {"region_code": 52, "region_name": "Нижегородская область", "population": 3202900, "area_km2": 76624, "urban_share": 79.4, "gdp_per_capita": 466.1, "avg_salary": 36250},
    {"region_code": 53, "region_name": "Новгородская область", "population": 596400, "area_km2": 54501, "urban_share": 71.0, "gdp_per_capita": 405.7, "avg_salary": 34810},
    {"region_code": 54, "region_name": "Новосибирская область", "population": 2798000, "area_km2": 177756, "urban_share": 79.0, "gdp_per_capita": 481.4, "avg_salary": 41090},
    {"region_code": 55, "region_name": "Омская область", "population": 1903700, "area_km2": 141140, "urban_share": 73.0, "gdp_per_capita": 414.7, "avg_salary": 35160},
    {"region_code": 56, "region_name": "Оренбургская область", "population": 1942000, "area_km2": 123702, "urban_share": 60.7, "gdp_per_capita": 519.4, "avg_salary": 33880},
    {"region_code": 57, "region_name": "Орловская область", "population": 733498, "area_km2": 24652, "urban_share": 66.7, "gdp_per_capita": 322.7, "avg_salary": 30760},
    {"region_code": 58, "region_name": "Пензенская область", "population": 1290900, "area_km2": 43352, "urban_share": 68.6, "gdp_per_capita": 308.8, "avg_salary": 32140},
    {"region_code": 59, "region_name": "Пермский край", "population": 2579000, "area_km2": 160236, "urban_share": 75.6, "gdp_per_capita": 565.0, "avg_salary": 41940},
    {"region_code": 60, "region_name": "Псковская область", "population": 620205, "area_km2": 55399, "urban_share": 71.4, "gdp_per_capita": 296.9, "avg_salary": 30070},
    {"region_code": 61, "region_name": "Ростовская область", "population": 4197300, "area_km2": 100967, "urban_share": 68.2, "gdp_per_capita": 384.9, "avg_salary": 35450},
    {"region_code": 62, "region_name": "Рязанская область", "population": 1108800, "area_km2": 39605, "urban_share": 71.7, "gdp_per_capita": 374.4, "avg_salary": 35280},
    {"region_code": 63, "region_name": "Самарская область", "population": 3179532, "area_km2": 53565, "urban_share": 80.0, "gdp_per_capita": 470.4, "avg_salary": 38240},
    {"region_code": 64, "region_name": "Саратовская область", "population": 2421900, "area_km2": 101240, "urban_share": 76.4, "gdp_per_capita": 313.6, "avg_salary": 32100},
    {"region_code": 65, "region_name": "Сахалинская область", "population": 488000, "area_km2": 87101, "urban_share": 82.4, "gdp_per_capita": 1842.5, "avg_salary": 88660},
    {"region_code": 66, "region_name": "Свердловская область", "population": 4290067, "area_km2": 194307, "urban_share": 84.9, "gdp_per_capita": 596.6, "avg_salary": 44150},
    {"region_code": 67, "region_name": "Смоленская область", "population": 921100, "area_km2": 49779, "urban_share": 72.5, "gdp_per_capita": 322.0, "avg_salary": 32670},
    {"region_code": 68, "region_name": "Тамбовская область", "population": 994420, "area_km2": 34462, "urban_share": 61.1, "gdp_per_capita": 343.6, "avg_salary": 30890},
    {"region_code": 69, "region_name": "Тверская область", "population": 1245700, "area_km2": 84201, "urban_share": 75.5, "gdp_per_capita": 312.5, "avg_salary": 35420},
    {"region_code": 70, "region_name": "Томская область", "population": 1066700, "area_km2": 314391, "urban_share": 72.6, "gdp_per_capita": 583.9, "avg_salary": 47030},
    {"region_code": 71, "region_name": "Тульская область", "population": 1442700, "area_km2": 25679, "urban_share": 74.6, "gdp_per_capita": 446.8, "avg_salary": 38790},
    {"region_code": 72, "region_name": "Тюменская область", "population": 3835500, "area_km2": 1464173, "urban_share": 80.5, "gdp_per_capita": 1980.0, "avg_salary": 75940},
    {"region_code": 73, "region_name": "Ульяновская область", "population": 1218300, "area_km2": 37181, "urban_share": 75.5, "gdp_per_capita": 311.4, "avg_salary": 33010},
    {"region_code": 74, "region_name": "Челябинская область", "population": 3431200, "area_km2": 88529, "urban_share": 82.6, "gdp_per_capita": 480.5, "avg_salary": 39680},
    {"region_code": 75, "region_name": "Забайкальский край", "population": 1053500, "area_km2": 431892, "urban_share": 68.7, "gdp_per_capita": 360.7, "avg_salary": 47280},
    {"region_code": 76, "region_name": "Ярославская область", "population": 1240300, "area_km2": 36177, "urban_share": 81.9, "gdp_per_capita": 423.7, "avg_salary": 37820},
    {"region_code": 77, "region_name": "г. Москва", "population": 12655050, "area_km2": 2561, "urban_share": 100.0, "gdp_per_capita": 1693.7, "avg_salary": 100070},
    {"region_code": 78, "region_name": "г. Санкт-Петербург", "population": 5384342, "area_km2": 1439, "urban_share": 100.0, "gdp_per_capita": 1023.4, "avg_salary": 70220},
    {"region_code": 79, "region_name": "Еврейская автономная область", "population": 158305, "area_km2": 36266, "urban_share": 69.0, "gdp_per_capita": 372.2, "avg_salary": 47720},
    {"region_code": 82, "region_name": "Республика Крым", "population": 1901578, "area_km2": 26081, "urban_share": 50.7, "gdp_per_capita": 254.0, "avg_salary": 32530},
    {"region_code": 83, "region_name": "Ненецкий автономный округ", "population": 44389, "area_km2": 176810, "urban_share": 73.4, "gdp_per_capita": 7088.4, "avg_salary": 90780},
    {"region_code": 86, "region_name": "Ханты-Мансийский автономный округ — Югра", "population": 1685807, "area_km2": 534801, "urban_share": 92.5, "gdp_per_capita": 2910.2, "avg_salary": 79130},
    {"region_code": 87, "region_name": "Чукотский автономный округ", "population": 49348, "area_km2": 721481, "urban_share": 70.6, "gdp_per_capita": 2104.5, "avg_salary": 113650},
    {"region_code": 89, "region_name": "Ямало-Ненецкий автономный округ", "population": 547010, "area_km2": 769250, "urban_share": 84.3, "gdp_per_capita": 6815.3, "avg_salary": 100580},
    {"region_code": 92, "region_name": "г. Севастополь", "population": 509992, "area_km2": 1080, "urban_share": 93.0, "gdp_per_capita": 286.5, "avg_salary": 33840},
]


def main() -> None:
    df = pd.DataFrame(REGION_DATA)
    df.to_csv(ROSSTAT_CSV, index=False, encoding="utf-8")
    print(f"wrote {len(df)} regions -> {ROSSTAT_CSV}")


if __name__ == "__main__":
    main()
