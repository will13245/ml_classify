"""特征 Schema、输入校验与阈值判定（二次开发核心）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 与 sklearn.datasets.load_wine 的特征列顺序严格一致，测试会校验。
FEATURES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline",
]

LABELS = ["class_0", "class_1", "class_2"]


def validate_input(
    df: pd.DataFrame,
    meta: dict | None = None,
) -> tuple[str | None, str | None]:
    """校验一条输入。

    返回 (error, warning)：
    - error 非空：拒绝预测；
    - warning 非空：可以预测，但提示输入分布与训练数据差异较大。
    """
    if not isinstance(df, pd.DataFrame):
        return "输入必须是表格数据。", None
    if df.empty:
        return "输入为空，请填写所有特征。", None

    missing = [name for name in FEATURES if name not in df.columns]
    if missing:
        return f"缺少特征：{', '.join(missing)}", None

    subset = df[FEATURES]
    if subset.isna().to_numpy().any():
        return "存在缺失值，请补全所有特征。", None

    try:
        values = subset.astype(float)
    except (TypeError, ValueError):
        return "特征必须为数值。", None

    if np.isinf(values.to_numpy()).any():
        return "特征不能为无穷大。", None

    warning = None
    ranges = (meta or {}).get("feature_ranges") or {}
    mins, maxs = ranges.get("min"), ranges.get("max")
    if mins and maxs:
        row = values.iloc[0]
        for name in FEATURES:
            low, high = float(mins[name]), float(maxs[name])
            span = max(high - low, 1e-9)
            value = float(row[name])
            if value < low - 0.5 * span or value > high + 0.5 * span:
                warning = f"特征 {name} 超出训练范围 [{low:.3f}, {high:.3f}]，预测可能不可靠。"
                break

    return None, warning


def apply_threshold(proba, threshold: float = 0.5) -> int:
    """取最大概率类别；若最大概率低于阈值，返回 -1 表示拒绝预测。"""
    array = np.asarray(proba, dtype=float).ravel()
    best = int(np.argmax(array))
    if array[best] < threshold:
        return -1
    return best


def format_prediction(index: int, meta: dict | None = None) -> str:
    """把类别下标翻译为可读标签。"""
    if index < 0:
        return "置信度低于阈值，拒绝预测"
    labels = (meta or {}).get("labels") or LABELS
    if 0 <= index < len(labels):
        return labels[index]
    return f"class_{index}"
