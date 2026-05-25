"""06: Обучение моделей на уровне школы.

Артефакты:
  reports/metrics/cv_results_clf.csv
  reports/metrics/cv_results_quintile.csv
  reports/metrics/cv_results_reg.csv
  reports/metrics/model_feature_columns.json
  reports/metrics/best_model_info.json
  reports/metrics/best_clf_model.pkl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BEST_CLF_MODEL, METRICS, PROCESSED
from src.modeling import FeatureSpec, cv_evaluate, default_models, fit_pipeline

# Для кросс-валидации — модели с презентации (в т.ч. ExtraTrees) плюс baseline.
# Финальный ансамбль из всех моделей строится в 07_evaluate.py на holdout.
CV_MODELS_CLF = {"dummy_most_frequent", "extra_trees", "random_forest", "lightgbm_tuned"}
CV_MODELS_REG = {"dummy_mean", "random_forest", "lightgbm"}


def pick_features(df: pd.DataFrame) -> FeatureSpec:
    """Автоматически распределяет колонки по типам признаков.

    Большинство категориальных гео-переменных идут в OHE — для LightGBM это
    эффективнее target encoding на этих данных.
    Только ``geo_cell_05deg`` (слишком высокая кардинальность для OHE)
    отправляется в target encoding.
    """
    min_coverage = 0.2
    # target_encode не используем — OHE гео-переменных даёт лучший результат для LGBM.
    FORCE_TARGET_ENCODE: set[str] = set()
    # Колонки, которые полностью исключаем из признаков.
    EXCLUDE = {
        "school_id",
        "decile_score",
        "decile_passed",
        "quintile_score",
        "quintile_passed",
        "score_norm",
        "score_norm_eb",
        "passed_rate",
        "passed_rate_eb",
        "excellent_rate",
        "mark_mean",
        "n_pupils",
        "n_years",
    }
    numeric = []
    categorical = []
    target_encode: list[str] = []
    for col in df.columns:
        if col in EXCLUDE:
            continue
        coverage = float(df[col].notna().mean())
        if coverage < min_coverage:
            continue
        if col in FORCE_TARGET_ENCODE:
            target_encode.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return FeatureSpec(numeric=numeric, categorical=categorical, target_encode=target_encode)


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED / "school_model_dataset.parquet")

    spec = pick_features(df)
    X = df[spec.all].copy()
    # Нормализуем пропуски: приводим pandas.NA к np.nan.
    X = X.astype("object").where(pd.notna(X), np.nan)
    if spec.numeric:
        for col in spec.numeric:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    cat_like = spec.categorical + spec.target_encode
    if cat_like:
        for col in cat_like:
            s = X[col].astype("object")
            s[pd.isna(s)] = np.nan
            X[col] = s
    X = X.replace({pd.NA: np.nan})

    y_clf = df["decile_score"].astype("Int64")
    clf_mask = y_clf.notna()
    X_clf = X.loc[clf_mask].reset_index(drop=True)
    y_clf = y_clf.loc[clf_mask].astype(int).reset_index(drop=True)
    groups = (
        df.loc[clf_mask, "region_code"].astype("Int64").fillna(-1).astype(int).reset_index(drop=True)
    )

    print(f"classification rows: {len(X_clf):,}")
    clf_cv_models = {k: v for k, v in default_models("clf").items() if k in CV_MODELS_CLF}
    cv_clf = cv_evaluate(X_clf, y_clf, spec=spec, task="clf", groups=groups, n_splits=5, models=clf_cv_models)
    cv_clf.to_csv(METRICS / "cv_results_clf.csv", index=False)
    print("saved cv_results_clf.csv")

    y_q = df["quintile_score"].astype("Int64")
    q_mask = y_q.notna()
    X_q = X.loc[q_mask].reset_index(drop=True)
    y_q = y_q.loc[q_mask].astype(int).reset_index(drop=True)
    groups_q = df.loc[q_mask, "region_code"].astype("Int64").fillna(-1).astype(int).reset_index(drop=True)
    cv_q = cv_evaluate(X_q, y_q, spec=spec, task="clf", groups=groups_q, n_splits=5, models=clf_cv_models)
    cv_q.to_csv(METRICS / "cv_results_quintile.csv", index=False)
    print("saved cv_results_quintile.csv")

    y_reg = df["score_norm"].astype("Float64")
    reg_mask = y_reg.notna()
    X_reg = X.loc[reg_mask].reset_index(drop=True)
    y_reg = y_reg.loc[reg_mask].astype(float).reset_index(drop=True)
    groups_reg = (
        df.loc[reg_mask, "region_code"].astype("Int64").fillna(-1).astype(int).reset_index(drop=True)
    )

    print(f"regression rows: {len(X_reg):,}")
    reg_cv_models = {k: v for k, v in default_models("reg").items() if k in CV_MODELS_REG}
    cv_reg = cv_evaluate(X_reg, y_reg, spec=spec, task="reg", groups=groups_reg, n_splits=5, models=reg_cv_models)
    cv_reg.to_csv(METRICS / "cv_results_reg.csv", index=False)
    print("saved cv_results_reg.csv")

    models = default_models("clf")
    if BEST_CLF_MODEL in models:
        chosen_name = BEST_CLF_MODEL
    else:
        cv_mean = cv_clf.groupby("model", as_index=False)["accuracy"].mean()
        cv_mean = cv_mean[~cv_mean["model"].str.startswith("dummy")]
        chosen_name = str(cv_mean.sort_values("accuracy", ascending=False).iloc[0]["model"])
    best_pipe = fit_pipeline(X_clf, y_clf, spec=spec, estimator=models[chosen_name])
    joblib.dump(best_pipe, METRICS / "best_clf_model.pkl")

    (METRICS / "model_feature_columns.json").write_text(
        json.dumps(
            {
                "numeric": spec.numeric,
                "categorical": spec.categorical,
                "target_encode": spec.target_encode,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (METRICS / "best_model_info.json").write_text(
        json.dumps({"task": "classification", "model": chosen_name}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"best model trained and saved: {chosen_name}")


if __name__ == "__main__":
    main()
