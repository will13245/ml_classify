"""Pipeline 工厂：预处理与模型焊在一起，训练/推理共用同一套规则。"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


def make_pipeline(model) -> Pipeline:
    """缺失值填补 + 标准化 + 分类器，全部放在 Pipeline 内。"""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def build_candidates() -> dict[str, Pipeline]:
    """待比较的两种算法，超参数固定以保证可复现。"""
    return {
        "LogisticRegression": make_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "RandomForest": make_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
        ),
    }
