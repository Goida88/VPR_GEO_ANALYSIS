"""Обучение и оценка моделей прогноза дециля успеваемости ОО."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import RANDOM_SEED

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False


@dataclass
class FeatureSpec:
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    target_encode: list[str] = field(default_factory=list)

    @property
    def all(self) -> list[str]:
        return self.numeric + self.categorical + self.target_encode


class TargetMeanEncoder(BaseEstimator, TransformerMixin):
    """Простое сглаженное target encoding для категориальных признаков."""

    def __init__(self, smoothing: float = 20.0) -> None:
        self.smoothing = smoothing
        self.global_mean_: float = 0.0
        self.maps_: dict[str, dict[str, float]] = {}
        self.columns_: list[str] = []

    def fit(self, X, y):
        frame = pd.DataFrame(X).copy()
        frame.columns = [str(c) for c in frame.columns]
        self.columns_ = list(frame.columns)
        self.feature_names_in_ = np.array(self.columns_, dtype=object)
        y_s = pd.Series(y).astype(float)
        self.global_mean_ = float(y_s.mean())
        self.maps_ = {}
        for col in self.columns_:
            s = frame[col].astype("string").fillna("__MISSING__")
            grp = pd.DataFrame({"cat": s, "y": y_s}).groupby("cat")["y"].agg(["mean", "count"])
            smooth = (grp["mean"] * grp["count"] + self.global_mean_ * self.smoothing) / (
                grp["count"] + self.smoothing
            )
            self.maps_[col] = smooth.to_dict()
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        frame.columns = [str(c) for c in frame.columns]
        out = []
        for col in self.columns_:
            s = frame[col].astype("string").fillna("__MISSING__")
            mapped = s.map(self.maps_.get(col, {})).fillna(self.global_mean_).astype(float)
            out.append(mapped.to_numpy())
        if not out:
            return np.empty((len(frame), 0), dtype=float)
        return np.column_stack(out)

    def get_feature_names_out(self, input_features=None):
        cols = list(input_features) if input_features is not None else self.columns_
        return np.array([f"te__{c}" for c in cols], dtype=object)


def make_preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    te_pipe = Pipeline([("te", TargetMeanEncoder(smoothing=20.0))])
    transformers = []
    if spec.numeric:
        transformers.append(("num", num_pipe, spec.numeric))
    if spec.categorical:
        transformers.append(("cat", cat_pipe, spec.categorical))
    if spec.target_encode:
        transformers.append(("te", te_pipe, spec.target_encode))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3, verbose_feature_names_out=False)


def default_models(task: str) -> dict[str, object]:
    """Возвращает словарь ``name -> estimator`` под задачу ``'clf'`` или ``'reg'``."""
    if task == "clf":
        models = {
            "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
            "random_forest": RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            "random_forest_deep": RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=2,
                max_depth=None,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        }
        if HAS_LGBM:
            models["lightgbm"] = LGBMClassifier(
                n_estimators=600,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=20,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
            models["lightgbm_tuned"] = LGBMClassifier(
                n_estimators=1500,
                learning_rate=0.02,
                num_leaves=63,
                max_depth=8,
                min_child_samples=20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
            # LightGBM с большим числом листьев — ловит тонкие гео-паттерны.
            models["lightgbm_geo"] = LGBMClassifier(
                n_estimators=1000,
                learning_rate=0.05,
                num_leaves=127,
                max_depth=10,
                min_child_samples=15,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.7,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
        # ExtraTrees быстрее обучается и хорошо дополняет бустинг в ансамбле.
        models["extra_trees"] = ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        return models
    if task == "reg":
        models = {
            "dummy_mean": DummyRegressor(strategy="mean"),
            "random_forest": RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        }
        if HAS_LGBM:
            models["lightgbm"] = LGBMRegressor(
                n_estimators=800,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=20,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
        return models
    raise ValueError(task)


def cv_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    spec: FeatureSpec,
    task: str,
    groups: pd.Series | None = None,
    n_splits: int = 5,
    models: dict | None = None,
) -> pd.DataFrame:
    """Кросс-валидация моделей. Если передан ``groups`` — ``GroupKFold`` (рек. для региона).

    Возвращает DataFrame с усреднёнными метриками по фолдам.
    """
    models = models or default_models(task)

    if groups is not None:
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y, groups=groups))
    else:
        if task == "clf":
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
            splits = list(splitter.split(X, y))
        else:
            from sklearn.model_selection import KFold

            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
            splits = list(splitter.split(X, y))

    rows = []
    for name, est in models.items():
        fold_metrics: list[dict[str, float]] = []
        for fold_idx, (tr, te) in enumerate(splits):
            pipe = Pipeline(
                [
                    ("pre", make_preprocessor(spec)),
                    ("est", est),
                ]
            )
            pipe.fit(X.iloc[tr], y.iloc[tr])
            y_pred = pipe.predict(X.iloc[te])
            if task == "clf":
                y_true = y.iloc[te].astype(float)
                y_hat = y_pred.astype(float)
                fold_metrics.append(
                    {
                        "fold": fold_idx,
                        "accuracy": accuracy_score(y_true, y_hat),
                        "f1_macro": f1_score(y_true, y_hat, average="macro"),
                        "mae_class": mean_absolute_error(y_true, y_hat),
                        "within_1": float(np.mean(np.abs(y_true - y_hat) <= 1.0)),
                        "within_2": float(np.mean(np.abs(y_true - y_hat) <= 2.0)),
                    }
                )
            else:
                fold_metrics.append(
                    {
                        "fold": fold_idx,
                        "mae": mean_absolute_error(y.iloc[te], y_pred),
                        "rmse": float(np.sqrt(mean_squared_error(y.iloc[te], y_pred))),
                        "r2": r2_score(y.iloc[te], y_pred),
                    }
                )
        df = pd.DataFrame(fold_metrics).assign(model=name)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def fit_pipeline(X: pd.DataFrame, y: pd.Series, *, spec: FeatureSpec, estimator: object) -> Pipeline:
    """Обучает единый pipeline `preprocess + estimator`."""
    pipe = Pipeline([("pre", make_preprocessor(spec)), ("est", estimator)])
    pipe.fit(X, y)
    return pipe
