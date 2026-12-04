"""数据与划分测试（对应 PDF：数据/划分测试 ≥5 项）。"""

from __future__ import annotations

from src.data import load_raw, make_split
from src.schema import FEATURES


def test_dataset_shape_and_labels():
    X, y = load_raw()
    assert X.shape == (178, 13)
    assert sorted(y.unique().tolist()) == [0, 1, 2]


def test_feature_names_match_schema():
    X, _ = load_raw()
    assert list(X.columns) == FEATURES


def test_split_sizes():
    X_train, X_test, y_train, y_test = make_split()
    assert len(X_train) == 142
    assert len(X_test) == 36
    assert len(X_train) + len(X_test) == 178
    assert len(y_train) == len(X_train)


def test_split_is_reproducible():
    first = make_split()
    second = make_split()
    assert list(first[0].index) == list(second[0].index)
    assert list(first[1].index) == list(second[1].index)


def test_no_subject_overlap_between_train_and_test():
    X_train, X_test, _, _ = make_split()
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_stratified_ratio_is_preserved():
    _, _, y_train, y_test = make_split()
    for label in (0, 1, 2):
        train_ratio = float((y_train == label).mean())
        test_ratio = float((y_test == label).mean())
        assert abs(train_ratio - test_ratio) < 0.05
