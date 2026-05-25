# Исследование влияния геофакторов на успеваемость образовательных организаций

Дипломный проект. Практическая часть: построение ML-модели, прогнозирующей успеваемость
школы (дециль среднего балла ВПР РУ/МА 4–6 кл, 2019–2020 гг.) по геофакторам:
адресу ОО и открытым данным по соответствующей административной территории.

## Структура

```
data/
  raw/          # исходные файлы от научрука (в .gitignore)
  interim/      # промежуточные артефакты (пупилс→школа, парсинг адресов)
  processed/    # итоговые датасеты для обучения
  external/     # внешние данные (Росстат, геокодинг)
src/            # переиспользуемые модули
scripts/        # пошаговые скрипты пайплайна (01_..., 02_..., ...)
notebooks/      # итоговый отчёт с графиками
reports/
  figures/
  metrics/
```

## Как воспроизвести

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# пайплайн
python scripts\01_prepare_pupils.py
python scripts\02_prepare_schools.py
python scripts\03_geocode.py          # долгий: Nominatim rate-limit 1 req/sec
python scripts\04_external_rosstat.py
python scripts\04b_external_municipal.py  # муниципальные socio-economic индикаторы (BDMO)
python scripts\05_build_features.py
python scripts\06_train_models.py
python scripts\07_evaluate.py

# итоговый ноутбук
jupyter lab notebooks\report.ipynb
```

## Уровни анализа

- Школа (primary)
- Муниципалитет (агрегат школ в одном МО)
- Регион — только как справочная агрегация (слишком крупно для ML)

## Целевая переменная

Дециль школы по среднему нормированному баллу. Нормировка относит балл к максимуму
для данного `(класс, предмет)` (из `База.txt`): РУ 4 кл — 38, РУ 5/6 — 45, МА все — 20.
