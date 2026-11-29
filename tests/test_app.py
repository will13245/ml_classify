"""应用层输入校验测试（对应 PDF：应用测试 ≥6 项：合法/非法/边界）。"""

from __future__ import annotations

import pandas as pd

from src.schema import FEATURES, validate_input


def _row(value: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame([{name: value for name in FEATURES}])


def test_valid_input_passes():
    error, warning = validate_input(_row(1.0), None)
    assert error is None
    assert warning is None


def test_missing_column_is_rejected():
    frame = _row().drop(columns=[FEATURES[0]])
    error, _ = validate_input(frame, None)
    assert error is not None
    assert FEATURES[0] in error


def test_missing_value_is_rejected():
    frame = _row()
    frame.iloc[0, 0] = None
    error, _ = validate_input(frame, None)
    assert error is not None


def test_non_numeric_value_is_rejected():
    frame = _row()
    frame[FEATURES[0]] = frame[FEATURES[0]].astype(object)
    frame.iloc[0, 0] = "not-a-number"
    error, _ = validate_input(frame, None)
    assert error is not None


def test_out_of_range_produces_warning_not_error():
    meta = {
        "feature_ranges": {
            "min": {name: 0.0 for name in FEATURES},
            "max": {name: 1.0 for name in FEATURES},
        }
    }
    frame = _row(1.0)
    frame.iloc[0, 0] = 999.0

    error, warning = validate_input(frame, meta)

    assert error is None
    assert warning is not None


def test_error_messages_do_not_leak_stacktrace():
    cases = [_row().drop(columns=[FEATURES[0]]), pd.DataFrame()]
    for frame in cases:
        error, _ = validate_input(frame, None)
        assert error
        assert "Traceback" not in error
        assert 'File "' not in error
