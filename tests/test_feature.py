"""自主功能测试（对应 PDF：自主功能 ≥3 项：阈值）。"""

from __future__ import annotations

import numpy as np

from src.evaluate import threshold_table
from src.pipeline import build_candidates
from src.schema import apply_threshold


def test_threshold_accepts_confident_prediction():
    proba = np.array([0.80, 0.15, 0.05])
    assert apply_threshold(proba, 0.5) == 0


def test_threshold_rejects_low_confidence():
    proba = np.array([0.40, 0.35, 0.25])
    assert apply_threshold(proba, 0.5) == -1


def test_threshold_table_shows_coverage_tradeoff(splitted):
    X_train, X_test, y_train, y_test = splitted
    model = build_candidates()["LogisticRegression"]
    model.fit(X_train, y_train)

    rows = threshold_table(model, X_test, y_test, thresholds=(0.3, 0.5, 0.7))

    assert len(rows) == 3
    coverages = [row["coverage"] for row in rows]
    assert coverages[0] >= coverages[-1]
    for row in rows:
        assert 0.0 <= row["coverage"] <= 1.0
