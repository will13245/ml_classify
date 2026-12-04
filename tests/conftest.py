"""pytest 共享 fixture。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import make_split  # noqa: E402
from src.pipeline import build_candidates  # noqa: E402


@pytest.fixture(scope="session")
def splitted():
    """一次划分，供多个测试复用。"""
    return make_split()


@pytest.fixture(scope="session")
def fitted_pipeline(splitted):
    """在训练集上拟合的 Logistic Regression Pipeline。"""
    X_train, _, y_train, _ = splitted
    pipeline = build_candidates()["LogisticRegression"]
    pipeline.fit(X_train, y_train)
    return pipeline
