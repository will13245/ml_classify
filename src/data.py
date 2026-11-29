"""数据加载与可复现划分。"""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TEST_SIZE


def load_raw() -> tuple[pd.DataFrame, pd.Series]:
    """加载内置 Wine 数据集（无需联网）。"""
    data = load_wine(as_frame=True)
    return data.data, data.target


def make_split(
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """分层划分训练集/测试集，随机种子固定，保证可复现。"""
    X, y = load_raw()
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
