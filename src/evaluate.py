"""评价指标、模型比较、阈值证据与混淆矩阵。"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import cross_val_score

from src.schema import FEATURES, apply_threshold


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy 与 macro 平均的 Precision / Recall / F1。"""
    truth = np.asarray(y_true)
    pred = np.asarray(y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def compare_models(candidates: dict, X, y, cv, scoring: str = "f1_macro") -> list[dict]:
    """在相同折与相同指标下比较多个模型。"""
    rows: list[dict] = []
    for name, pipe in candidates.items():
        started = time.perf_counter()
        scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring)
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "name": name,
                "mean": float(scores.mean()),
                "std": float(scores.std()),
                "cv_seconds": round(elapsed, 3),
            }
        )
    return rows


def threshold_table(model, X, y, thresholds=(0.3, 0.5, 0.7)) -> list[dict]:
    """自主功能证据：不同阈值下的覆盖率与被覆盖样本的指标。"""
    frame = X[FEATURES]
    truth = np.asarray(y)
    proba = model.predict_proba(frame)

    rows: list[dict] = []
    for threshold in thresholds:
        preds = np.array([apply_threshold(row, threshold) for row in proba])
        covered = preds >= 0
        coverage = float(covered.mean())
        if covered.any():
            metrics = compute_metrics(truth[covered], preds[covered])
        else:
            metrics = {
                "accuracy": float("nan"),
                "precision_macro": float("nan"),
                "recall_macro": float("nan"),
                "f1_macro": float("nan"),
            }
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": coverage,
                "covered_accuracy": metrics["accuracy"],
                "covered_precision_macro": metrics["precision_macro"],
                "covered_recall_macro": metrics["recall_macro"],
                "covered_f1_macro": metrics["f1_macro"],
            }
        )
    return rows


def save_confusion_matrix(y_true, y_pred, path: Path, labels=None) -> None:
    """把最终测试集的混淆矩阵保存为图片。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    matrix = confusion_matrix(np.asarray(y_true), np.asarray(y_pred))
    figure, axes = plt.subplots(figsize=(4.8, 4))
    ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels).plot(
        ax=axes, cmap="Blues", colorbar=False
    )
    axes.set_title("Final test confusion matrix")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
