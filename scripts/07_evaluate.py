"""07: Итоговая оценка и интерпретация модели.

Артефакты:
  reports/metrics/final_holdout_metrics.json
  reports/metrics/holdout_predictions.csv
  reports/figures/feature_importance_top20.png

Стратегии предсказания:
  1. best_clf          — лучший одиночный классификатор (по CV)
  2. ensemble          — усреднённые вероятности LightGBM + RF + ExtraTrees
  3. two_stage         — сначала терциль (low/mid/high), потом дециль внутри группы
  4. quintile          — дополнительная цель: квинтиль
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIGURES, METRICS, PROCESSED, RANDOM_SEED
from src.modeling import FeatureSpec, default_models, fit_pipeline, make_preprocessor
from src.viz_style import apply_matplotlib_defaults, translate_feature_name

apply_matplotlib_defaults()


def cls_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true_f = np.asarray(y_true, dtype=float)
    y_pred_f = np.asarray(y_pred, dtype=float)
    return {
        "accuracy": float(accuracy_score(y_true_f, y_pred_f)),
        "f1_macro": float(f1_score(y_true_f, y_pred_f, average="macro", zero_division=0)),
        "mae_class": float(mean_absolute_error(y_true_f, y_pred_f)),
        "within_1": float(np.mean(np.abs(y_true_f - y_pred_f) <= 1.0)),
        "within_2": float(np.mean(np.abs(y_true_f - y_pred_f) <= 2.0)),
    }


def _prep_X(df: pd.DataFrame, cols: list[str], feat_spec: dict) -> pd.DataFrame:
    """Нормализует типы данных в X перед подачей в pipeline."""
    X = df[cols].copy()
    X = X.astype("object").where(pd.notna(X), np.nan)
    for col in feat_spec.get("numeric", []):
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    for col in feat_spec.get("categorical", []) + feat_spec.get("target_encode", []):
        if col in X.columns:
            s = X[col].astype("object")
            s[pd.isna(s)] = np.nan
            X[col] = s
    return X.replace({pd.NA: np.nan})


def _ensemble_predict(pipes: list, X: pd.DataFrame, n_classes: int) -> np.ndarray:
    """Усредняет predict_proba от нескольких pipeline и возвращает argmax."""
    proba_sum = np.zeros((len(X), n_classes), dtype=float)
    for pipe in pipes:
        if hasattr(pipe.named_steps["est"], "predict_proba"):
            p = pipe.predict_proba(X)
            # Выравниваем по n_classes на случай разного числа уникальных классов.
            if p.shape[1] < n_classes:
                padded = np.zeros((p.shape[0], n_classes), dtype=float)
                padded[:, : p.shape[1]] = p
                p = padded
            proba_sum += p
        else:
            # Fallback: добавляем «голос» по предсказанному классу.
            preds = pipe.predict(X)
            for i, c in enumerate(preds):
                idx = int(c)
                if 0 <= idx < n_classes:
                    proba_sum[i, idx] += 1.0
    return np.argmax(proba_sum, axis=1).astype(int)


def _two_stage_predict(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    spec: FeatureSpec,
    models_dict: dict,
    n_deciles: int = 10,
) -> np.ndarray:
    """2-ступенчатое предсказание:
    Stage 1: терциль (low/mid/high) — 3 класса
    Stage 2: внутри каждого терциля предсказываем точный дециль.
    """
    # Tertile = floor(decile / (n_deciles / 3))  →  0, 1, 2
    n_tiers = 3
    y_tier_train = np.minimum((y_train.astype(int) * n_tiers) // n_deciles, n_tiers - 1)
    tier_est = models_dict.get("lightgbm_tuned") or models_dict.get("lightgbm") or models_dict.get("random_forest")
    tier_pipe = fit_pipeline(X_train, pd.Series(y_tier_train, index=y_train.index), spec=spec, estimator=tier_est)
    tier_pred = tier_pipe.predict(X_test)

    # Stage 2: для каждого терциля обучаем отдельный классификатор.
    final_pred = np.full(len(X_test), fill_value=int(y_train.median()), dtype=int)
    for tier_id in range(n_tiers):
        train_mask = y_tier_train == tier_id
        if train_mask.sum() < 30:
            continue
        X_tr_t = X_train.loc[y_train.index[train_mask]]
        y_tr_t = y_train.iloc[train_mask]

        test_mask = tier_pred == tier_id
        if test_mask.sum() == 0:
            continue
        X_te_t = X_test.iloc[test_mask] if hasattr(X_test, "iloc") else X_test[test_mask]

        fine_est = models_dict.get("lightgbm_tuned") or models_dict.get("lightgbm") or models_dict.get("random_forest")
        fine_pipe = fit_pipeline(X_tr_t, y_tr_t, spec=spec, estimator=fine_est)
        preds = fine_pipe.predict(X_te_t)
        if hasattr(X_test, "iloc"):
            final_pred[np.where(test_mask)[0]] = preds.astype(int)
        else:
            final_pred[test_mask] = preds.astype(int)

    return final_pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--with-shap",
        action="store_true",
        help="построить SHAP-beeswarm (может быть очень медленно на больших данных)",
    )
    args = parser.parse_args()

    FIGURES.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED / "school_model_dataset.parquet")
    feat_spec = json.loads((METRICS / "model_feature_columns.json").read_text(encoding="utf-8"))
    cols = feat_spec["numeric"] + feat_spec["categorical"] + feat_spec.get("target_encode", [])

    y_dec = df["decile_score"].astype("Int64")
    y_qu = df["quintile_score"].astype("Int64")
    mask = y_dec.notna() & y_qu.notna()

    X = _prep_X(df.loc[mask], cols, feat_spec)
    y_dec = y_dec.loc[mask].astype(int)
    y_qu = y_qu.loc[mask].astype(int)

    idx_all = X.index.to_series()
    idx_train, idx_test = train_test_split(
        idx_all,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y_dec,
    )
    X_train, X_test = X.loc[idx_train], X.loc[idx_test]
    y_dec_train, y_dec_test = y_dec.loc[idx_train], y_dec.loc[idx_test]
    y_qu_train, y_qu_test = y_qu.loc[idx_train], y_qu.loc[idx_test]

    spec = FeatureSpec(
        numeric=feat_spec["numeric"],
        categorical=feat_spec["categorical"],
        target_encode=feat_spec.get("target_encode", []),
    )
    model_info = json.loads((METRICS / "best_model_info.json").read_text(encoding="utf-8"))
    model_name = model_info.get("model", "lightgbm_tuned")
    all_models = default_models("clf")
    estimator = all_models.get(model_name, all_models.get("lightgbm_tuned", all_models["random_forest"]))

    # --- 1. Лучший одиночный классификатор ---
    print(f"Training best_clf ({model_name})...")
    pipe = fit_pipeline(X_train, y_dec_train, spec=spec, estimator=estimator)
    y_dec_pred = pipe.predict(X_test)
    dec_metrics = cls_metrics(y_dec_test, y_dec_pred)
    print(f"  decile accuracy={dec_metrics['accuracy']:.4f}  within_1={dec_metrics['within_1']:.4f}")

    # --- 2. Ансамбль: LightGBM + LightGBM_geo + ExtraTrees ---
    print("Training ensemble (lgbm_tuned + lgbm_geo + extra_trees)...")
    ens_names = ["lightgbm_tuned", "lightgbm_geo", "extra_trees"]
    ens_pipes = []
    for nm in ens_names:
        if nm in all_models:
            ep = fit_pipeline(X_train, y_dec_train, spec=spec, estimator=all_models[nm])
            ens_pipes.append(ep)
    if not ens_pipes:
        ens_pipes = [pipe]
    n_classes = int(y_dec_train.max()) + 1
    y_ens_pred = _ensemble_predict(ens_pipes, X_test, n_classes)
    ens_metrics = cls_metrics(y_dec_test, y_ens_pred)
    print(f"  ensemble accuracy={ens_metrics['accuracy']:.4f}  within_1={ens_metrics['within_1']:.4f}")

    # --- 3a. Регрессия на непрерывный score_norm_eb → ранговое присвоение дециля ---
    # Регрессор предсказывает непрерывный балл; пороги берутся из тренировочного распределения.
    print("Training regression → rank-based decile...")
    y_score_train = df.loc[idx_train, "score_norm_eb"].astype(float)
    y_score_test = df.loc[idx_test, "score_norm_eb"].astype(float)
    reg_est_all = default_models("reg")
    reg_est = reg_est_all.get("lightgbm") or reg_est_all["random_forest"]
    reg_pipe = fit_pipeline(X_train, y_score_train, spec=spec, estimator=reg_est)
    y_score_pred = reg_pipe.predict(X_test)
    # Вычисляем пороги дециля по ТРЕНИРОВОЧНЫМ меткам (истинным).
    dec_thresholds = np.nanquantile(y_score_train.values, np.linspace(0, 1, 11))
    y_dec_reg_rank = np.digitize(y_score_pred, dec_thresholds[1:-1]).clip(0, 9).astype(int)
    reg_rank_metrics = cls_metrics(y_dec_test, y_dec_reg_rank)
    print(f"  reg_rank accuracy={reg_rank_metrics['accuracy']:.4f}  within_1={reg_rank_metrics['within_1']:.4f}")

    # Бленд: вероятности классификатора + ранг регрессора.
    if hasattr(pipe.named_steps["est"], "predict_proba"):
        proba_clf = pipe.predict_proba(X_test)
        n_cls = proba_clf.shape[1]
        # Квантильные пороги регрессора из тренировочного множества.
        reg_score_pred = reg_pipe.predict(X_test)
        reg_bin = np.digitize(reg_score_pred, dec_thresholds[1:-1]).clip(0, 9).astype(float)
        # Ожидаемый класс от классификатора.
        clf_expect = (proba_clf * np.arange(n_cls)[None, :]).sum(axis=1)
        # Линейный бленд (0.5 clf, 0.5 reg).
        blend_val = np.clip(np.rint(0.5 * clf_expect + 0.5 * reg_bin), 0, 9).astype(int)
        blend_metrics = cls_metrics(y_dec_test, blend_val)
    else:
        blend_metrics = dec_metrics
        blend_val = y_dec_pred
    print(f"  clf_reg_blend accuracy={blend_metrics['accuracy']:.4f}  within_1={blend_metrics['within_1']:.4f}")

    # --- 3b. Two-stage: терциль → дециль ---
    print("Training two-stage model...")
    y_2s_pred = _two_stage_predict(X_train, y_dec_train, X_test, spec, all_models)
    two_stage_metrics = cls_metrics(y_dec_test, y_2s_pred)
    print(f"  two_stage accuracy={two_stage_metrics['accuracy']:.4f}  within_1={two_stage_metrics['within_1']:.4f}")

    # --- 4. Квинтиль ---
    print("Training quintile classifier...")
    q_pipe = fit_pipeline(X_train, y_qu_train, spec=spec, estimator=all_models.get(model_name, estimator))
    y_qu_pred = q_pipe.predict(X_test)
    q_metrics = cls_metrics(y_qu_test, y_qu_pred)
    print(f"  quintile accuracy={q_metrics['accuracy']:.4f}  within_1={q_metrics['within_1']:.4f}")

    # Лучшее предсказание дециля — по within_1.
    best_dec_within1 = max(
        [
            ("best_clf", dec_metrics),
            ("ensemble", ens_metrics),
            ("reg_rank", reg_rank_metrics),
            ("clf_reg_blend", blend_metrics),
            ("two_stage", two_stage_metrics),
        ],
        key=lambda t: t[1]["within_1"],
    )
    print(f"\nBest strategy by within_1: {best_dec_within1[0]}")

    metrics = {
        **dec_metrics,  # top-level для обратной совместимости
        "n_test": int(len(y_dec_test)),
        "decile": dec_metrics,
        "ensemble": ens_metrics,
        "reg_rank": reg_rank_metrics,
        "clf_reg_blend": blend_metrics,
        "two_stage": two_stage_metrics,
        "quintile": q_metrics,
        "_best_strategy": best_dec_within1[0],
    }
    (METRICS / "final_holdout_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Сохраняем предсказания.
    pred_df = X_test[feat_spec["numeric"][:5] if feat_spec["numeric"] else []].copy()
    pred_df["decile_true"] = y_dec_test.values
    pred_df["decile_pred_best_clf"] = y_dec_pred
    pred_df["decile_pred_ensemble"] = y_ens_pred
    pred_df["decile_pred_two_stage"] = y_2s_pred
    pred_df["quintile_true"] = y_qu_test.values
    pred_df["quintile_pred"] = y_qu_pred
    pred_df.to_csv(METRICS / "holdout_predictions.csv", index=False, encoding="utf-8")

    # Интерпретация: feature importance из основной модели.
    pre = pipe.named_steps["pre"]
    est = pipe.named_steps["est"]
    feat_names = pre.get_feature_names_out()
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, dtype=float)
        top_idx = np.argsort(imp)[-20:][::-1]
        names = np.array(feat_names)[top_idx]
        vals = imp[top_idx]

        plt.figure(figsize=(10, 7), facecolor="white")
        colors = plt.cm.Blues(np.linspace(0.35, 0.85, len(vals)))[::-1]
        plt.barh(range(len(vals)), vals[::-1], color=colors, edgecolor="white", linewidth=0.4)
        labels_ru = [translate_feature_name(n) for n in names[::-1]]
        plt.yticks(range(len(vals)), labels_ru, fontsize=7)
        plt.xlabel("Важность признака (gain)")
        plt.ylabel("Признак")
        plt.title("Топ-20 признаков по важности (LightGBM)")
        plt.axvline(0, color="#e2e8f0", linewidth=0.8)
        plt.tight_layout()
        plt.savefig(FIGURES / "feature_importance_top20.png", dpi=160, facecolor="white")
        plt.close()

    if args.with_shap:
        import shap

        X_test_t = pre.transform(X_test)
        X_test_arr = X_test_t.toarray() if hasattr(X_test_t, "toarray") else np.asarray(X_test_t)
        X_test_arr = X_test_arr.astype(float, copy=False)
        n_sample = min(800, X_test_arr.shape[0])
        X_shap = X_test_arr[:n_sample]
        explainer = shap.TreeExplainer(est)
        vals = explainer.shap_values(X_shap)
        if isinstance(vals, list):
            vals = np.mean(np.abs(np.stack(vals, axis=0)), axis=0)
        plt.figure(figsize=(12, 7))
        shap.summary_plot(vals, X_shap, feature_names=feat_names, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(FIGURES / "shap_beeswarm.png", dpi=160)
        plt.close()

    print("\nsaved final metrics + holdout predictions + importance plot")


if __name__ == "__main__":
    main()
