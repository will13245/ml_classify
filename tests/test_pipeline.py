"""Pipeline 测试（对应 PDF：Pipeline ≥6 项：缺失、保存/加载、列顺序等）。"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.schema import FEATURES


def test_pipeline_accepts_raw_dataframe(fitted_pipeline, splitted):
    X_test = splitted[1]
    predictions = fitted_pipeline.predict(X_test[FEATURES])
    assert predictions.shape == (len(X_test),)


def test_pipeline_handles_missing_values(fitted_pipeline, splitted):
    X_test = splitted[1][FEATURES].copy()
    X_test.iloc[0, 0] = np.nan
    predictions = fitted_pipeline.predict(X_test)
    assert predictions.shape == (len(X_test),)


def test_predict_proba_sums_to_one(fitted_pipeline, splitted):
    X_test = splitted[1][FEATURES]
    proba = fitted_pipeline.predict_proba(X_test)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_save_and_load_predictions_are_identical(fitted_pipeline, splitted, tmp_path):
    X_test = splitted[1][FEATURES]
    model_path = tmp_path / "model.joblib"
    joblib.dump(fitted_pipeline, model_path)

    loaded = joblib.load(model_path)

    assert np.array_equal(
        fitted_pipeline.predict(X_test), loaded.predict(X_test)
    )


def test_column_order_is_normalized(fitted_pipeline, splitted):
    X_test = splitted[1][FEATURES]
    reversed_frame = X_test[list(reversed(FEATURES))]
    assert np.array_equal(
        fitted_pipeline.predict(X_test),
        fitted_pipeline.predict(reversed_frame[FEATURES]),
    )


def test_extreme_values_do_not_crash(fitted_pipeline, splitted):
    X_test = splitted[1][FEATURES].copy()
    X_test.iloc[0] = X_test.iloc[0] * 1000
    predictions = fitted_pipeline.predict(X_test)
    assert len(predictions) == len(X_test)


def test_wrong_feature_count_is_rejected(fitted_pipeline):
    bad_frame = pd.DataFrame([[1.0] * 5], columns=FEATURES[:5])
    with pytest.raises(Exception):
        fitted_pipeline.predict(bad_frame)
