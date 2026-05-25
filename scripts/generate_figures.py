"""
Generate all diploma figures from existing data.
Output: reports/figures/fig_XX_*.png
"""
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.viz_style import (  # noqa: E402
    AMBER,
    BAR_MUTED,
    BLUE,
    CMAP_CONFUSION,
    QUINTILE_BARS,
    REF_LINE,
    TEAL,
    apply_matplotlib_defaults,
    model_line_color,
)

apply_matplotlib_defaults()

FIG_DIR = os.path.join(ROOT, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

METRICS_PATH = os.path.join(ROOT, "reports", "metrics", "final_holdout_metrics.json")
PREDS_PATH   = os.path.join(ROOT, "reports", "metrics", "holdout_predictions.csv")
CV_CLF_PATH  = os.path.join(ROOT, "reports", "metrics", "cv_results_clf.csv")
CV_QUI_PATH  = os.path.join(ROOT, "reports", "metrics", "cv_results_quintile.csv")
CV_REG_PATH  = os.path.join(ROOT, "reports", "metrics", "cv_results_reg.csv")

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
    }
)

def save(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {name}")


# ── Fig 1: Comparison of prediction strategies (decile) ──────────────────────
print("Fig 1 – Strategy comparison (decile)...")
with open(METRICS_PATH) as f:
    m = json.load(f)

strategies = {
    "Baseline\n(случайный)":    {"accuracy": 0.100, "within_1": 0.190, "within_2": 0.360},
    "Прямая\nклассификация":    m["decile"],
    "Ансамбль":                 m["ensemble"],
    "Регрессия\n+ ранг":        m["reg_rank"],
    "Двухступенчатая\nмодель":  m["two_stage"],
}

labels   = list(strategies.keys())
acc      = [v["accuracy"]  for v in strategies.values()]
within1  = [v["within_1"]  for v in strategies.values()]
within2  = [v["within_2"]  for v in strategies.values()]

x = np.arange(len(labels))
w = 0.26

fig, ax = plt.subplots(figsize=(10, 5))
b1 = ax.bar(x - w, acc,     w, label="Accuracy",  color=BLUE, alpha=0.92)
b2 = ax.bar(x,     within1, w, label="Within ±1", color=TEAL, alpha=0.92)
b3 = ax.bar(x + w, within2, w, label="Within ±2", color=AMBER, alpha=0.92)

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                f"{h:.2f}", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Значение метрики")
ax.set_title("Сравнение стратегий предсказания дециля успеваемости\n(holdout-оценка, n = 7 188)", pad=12)
ax.set_ylim(0, 0.85)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.legend(loc="upper left", fontsize=9)
ax.axhline(0.10, color=BAR_MUTED, linestyle="--", linewidth=0.9, label="Baseline accuracy")
save("fig_01_strategy_comparison_decile.png")


# ── Fig 2: Quintile metrics ───────────────────────────────────────────────────
print("Fig 2 – Quintile metrics...")
qui = m["quintile"]
q_labels = ["Baseline\n(случайный)", "LightGBM\n(квинтиль)"]
q_acc     = [0.200,          qui["accuracy"]]
q_w1      = [0.360,          qui["within_1"]]
q_w2      = [0.640,          qui["within_2"]]

x = np.arange(len(q_labels))
fig, ax = plt.subplots(figsize=(6, 5))
b1 = ax.bar(x - w, q_acc, w, label="Accuracy",  color=BLUE, alpha=0.92)
b2 = ax.bar(x,     q_w1,  w, label="Within ±1", color=TEAL, alpha=0.92)
b3 = ax.bar(x + w, q_w2,  w, label="Within ±2", color=AMBER, alpha=0.92)

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.2f}", ha="center", va="bottom", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(q_labels, fontsize=10)
ax.set_ylabel("Значение метрики")
ax.set_title("Метрики качества модели\nдля задачи квинтиля успеваемости", pad=12)
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.legend(fontsize=9)
save("fig_02_quintile_metrics.png")


# ── Fig 3: Confusion matrix – quintile ───────────────────────────────────────
print("Fig 3 – Confusion matrix (quintile)...")
df = pd.read_csv(PREDS_PATH)
cm = confusion_matrix(df["quintile_true"], df["quintile_pred"], labels=[1,2,3,4,5])
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm_norm, cmap=CMAP_CONFUSION, vmin=0, vmax=0.6)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format="%.2f")

for i in range(5):
    for j in range(5):
        val = cm_norm[i, j]
        color = "white" if val > 0.35 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)

ax.set_xticks(range(5))
ax.set_yticks(range(5))
ax.set_xticklabels([f"Q{k}" for k in range(1, 6)])
ax.set_yticklabels([f"Q{k}" for k in range(1, 6)])
ax.set_xlabel("Предсказанный квинтиль")
ax.set_ylabel("Фактический квинтиль")
ax.set_title("Матрица ошибок классификации по квинтилям\n(нормировано по строкам)", pad=12)
save("fig_03_confusion_matrix_quintile.png")


# ── Fig 4: Confusion matrix – decile ─────────────────────────────────────────
print("Fig 4 – Confusion matrix (decile)...")
cm_d = confusion_matrix(df["decile_true"], df["decile_pred_best_clf"],
                        labels=list(range(1, 11)))
cm_d_norm = cm_d.astype(float) / cm_d.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm_d_norm, cmap=CMAP_CONFUSION, vmin=0, vmax=0.5)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format="%.2f")

for i in range(10):
    for j in range(10):
        val = cm_d_norm[i, j]
        color = "white" if val > 0.3 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=color)

ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xticklabels([f"D{k}" for k in range(1, 11)], fontsize=8)
ax.set_yticklabels([f"D{k}" for k in range(1, 11)], fontsize=8)
ax.set_xlabel("Предсказанный дециль")
ax.set_ylabel("Фактический дециль")
ax.set_title("Матрица ошибок классификации по децилям\n(нормировано по строкам)", pad=12)
save("fig_04_confusion_matrix_decile.png")


# ── Fig 5: Error distribution by settlement type ─────────────────────────────
print("Fig 5 – Error by settlement type...")
df["error"] = (df["quintile_pred"] - df["quintile_true"]).abs()
df["correct"] = df["error"] == 0

type_map = {
    "city":    "Городской округ",
    "urban":   "Пгт / рабочий посёлок",
    "rural":   "Сельское поселение",
    "town":    "Малый город",
}

if "settlement_type" in df.columns:
    df["stype_ru"] = df["settlement_type"].map(type_map).fillna(df["settlement_type"])
    grp = df.groupby("stype_ru").agg(
        accuracy=("correct", "mean"),
        n=("correct", "count"),
        mae=("error", "mean")
    ).reset_index().sort_values("accuracy", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].barh(grp["stype_ru"], grp["accuracy"], color=BLUE, alpha=0.88)
    axes[0].axvline(qui["accuracy"], color=REF_LINE, linestyle="--", linewidth=1,
                    label=f'Среднее ({qui["accuracy"]:.2f})')
    axes[0].set_xlabel("Accuracy (квинтиль)")
    axes[0].set_title("Точность по типу поселения")
    axes[0].xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    axes[0].legend(fontsize=8)
    for i, (acc_val, n) in enumerate(zip(grp["accuracy"], grp["n"])):
        axes[0].text(acc_val + 0.005, i, f"n={n}", va="center", fontsize=8)

    axes[1].barh(grp["stype_ru"], grp["mae"], color=TEAL, alpha=0.88)
    axes[1].axvline(qui["mae_class"], color=REF_LINE, linestyle="--", linewidth=1,
                    label=f'Среднее ({qui["mae_class"]:.2f})')
    axes[1].set_xlabel("MAE (квинтиль)")
    axes[1].set_title("Средняя абсолютная ошибка по типу поселения")
    axes[1].legend(fontsize=8)

    fig.suptitle("Качество модели в разрезе типов поселений", fontsize=11, y=1.01)
    save("fig_05_accuracy_by_settlement.png")
else:
    print("  (settlement_type not found, skipping fig 5)")


# ── Fig 6: CV results – accuracy across folds ────────────────────────────────
print("Fig 6 – CV fold results...")
cv_files = {
    "Классификация (дециль)": CV_CLF_PATH,
    "Классификация (квинтиль)": CV_QUI_PATH,
}

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (title, path) in zip(axes, cv_files.items()):
    if not os.path.exists(path):
        ax.text(0.5, 0.5, "Нет данных", ha="center")
        continue
    cv = pd.read_csv(path)
    if "model" not in cv.columns or "accuracy" not in cv.columns:
        ax.text(0.5, 0.5, "Нет колонок", ha="center")
        continue
    models = cv["model"].unique()
    for model in models:
        sub = cv[cv["model"] == model].sort_values("fold") if "fold" in cv.columns else cv[cv["model"] == model]
        vals = sub["accuracy"].values
        folds = list(range(1, len(vals) + 1))
        ax.plot(
            folds,
            vals,
            marker="o",
            label=model,
            color=model_line_color(str(model)),
            linewidth=1.6,
        )
    ax.set_title(title)
    ax.set_xlabel("Фолд")
    ax.set_ylabel("Accuracy")
    ax.legend(fontsize=7, loc="lower right")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

fig.suptitle("Динамика accuracy по фолдам кросс-валидации (GroupKFold по региону)", fontsize=10)
save("fig_06_cv_fold_accuracy.png")


# ── Fig 7: Score distribution by quintile (from predictions) ─────────────────
print("Fig 7 – Quintile distribution...")
fig, ax = plt.subplots(figsize=(7, 4))
counts = df["quintile_true"].value_counts().sort_index()
bars = ax.bar(
    [f"Q{i}" for i in counts.index],
    counts.values,
    color=QUINTILE_BARS,
    alpha=0.92,
    edgecolor="white",
)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
            str(val), ha="center", va="bottom", fontsize=9)

ax.set_xlabel("Квинтиль успеваемости")
ax.set_ylabel("Количество школ")
ax.set_title("Распределение тестовой выборки по квинтилям успеваемости\n(n = 7 188)", pad=12)
save("fig_07_quintile_distribution.png")


# ── Fig 8: MAE comparison across strategies ──────────────────────────────────
print("Fig 8 – MAE comparison...")
mae_data = {
    "Baseline": 2.94,
    "Прямая\nклассификация": m["decile"]["mae_class"],
    "Ансамбль": m["ensemble"]["mae_class"],
    "Регрессия\n+ ранг": m["reg_rank"]["mae_class"],
    "Двухступенчатая": m["two_stage"]["mae_class"],
}

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(
    list(mae_data.keys()),
    list(mae_data.values()),
    color=[BAR_MUTED] + [BLUE] * 4,
    alpha=0.9,
)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03,
            f"{h:.2f}", ha="center", va="bottom", fontsize=9)

ax.set_ylabel("MAE (в классах дециля)")
ax.set_title("Средняя абсолютная ошибка предсказания\nпо стратегиям (задача дециля)", pad=12)
ax.set_ylim(0, 3.5)
save("fig_08_mae_comparison.png")


print("\nВсе рисунки сохранены в:", FIG_DIR)
