"""模型评价测试（对应 PDF：模型评价 ≥2 项）。"""

from __future__ import annotations

from sklearn.model_selection import StratifiedKFold

from src.config import CV_FOLDS, PRIMARY_METRIC, RANDOM_STATE
from src.evaluate import compare_models, compute_metrics
from src.pipeline import build_candidates


def test_compute_metrics_perfect_prediction():
    y_true = [0, 1, 2, 0, 1, 2]
    metrics = compute_metrics(y_true, y_true)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision_macro"] == 1.0
    assert metrics["recall_macro"] == 1.0
    assert metrics["f1_macro"] == 1.0


def test_two_models_compared_under_same_protocol(splitted):
    X_train, _, y_train, _ = splitted
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    rows = compare_models(build_candidates(), X_train, y_train, cv, PRIMARY_METRIC)

    assert len(rows) == 2
    assert {row["name"] for row in rows} == {"LogisticRegression", "RandomForest"}
    for row in rows:
        assert 0.0 <= row["mean"] <= 1.0
        assert row["std"] >= 0.0
        assert row["cv_seconds"] >= 0.0
