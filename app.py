"""Streamlit 交互推理界面。

运行方式：streamlit run app.py
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
import streamlit as st

from src.config import DEFAULT_THRESHOLD, META_PATH, MODEL_PATH
from src.schema import FEATURES, apply_threshold, format_prediction, validate_input

st.set_page_config(page_title="葡萄酒品种智能分类", page_icon="🍷", layout="centered")


@st.cache_resource(show_spinner=False)
def load_model():
    """只在应用启动时加载一次固定模型，不在每次点击时重新训练。"""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("模型文件不存在，请先运行：python -m src.train")
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta


st.title("🍷 葡萄酒品种智能分类")
st.caption("scikit-learn Pipeline + Streamlit 推理演示｜仅用于课程演示")

try:
    model, meta = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.info(
    f"模型：{meta.get('model_name', '?')}｜版本：{meta.get('git_commit', 'unknown')}｜"
    f"scikit-learn {meta.get('sklearn_version', '?')}｜主指标 {meta.get('primary_metric', 'f1_macro')}"
)

ranges = meta.get("feature_ranges") or {}
mins = ranges.get("min") or {}
maxs = ranges.get("max") or {}

threshold = st.slider(
    "分类阈值（自主功能：最大置信度低于该值时拒绝预测）",
    min_value=0.1,
    max_value=0.9,
    value=float(DEFAULT_THRESHOLD),
    step=0.05,
)

with st.form("input_form"):
    columns = st.columns(2)
    values: dict[str, float] = {}
    for index, feature in enumerate(FEATURES):
        low = float(mins.get(feature, 0.0))
        high = float(maxs.get(feature, 1.0))
        midpoint = round((low + high) / 2, 3)
        target = columns[index % 2]
        values[feature] = target.number_input(
            feature,
            value=midpoint,
            format="%.3f",
            help=f"训练范围约 [{low:.3f}, {high:.3f}]",
        )
    submitted = st.form_submit_button("预测", use_container_width=True)

if submitted:
    frame = pd.DataFrame([values])[FEATURES]
    error, warning = validate_input(frame, meta)

    if error:
        st.error(error)
    else:
        if warning:
            st.warning(warning)

        proba = model.predict_proba(frame)[0]
        best = apply_threshold(proba, threshold)

        if best < 0:
            st.warning(
                f"最高置信度 {proba.max():.2%} 低于阈值 {threshold:.0%}，本次拒绝预测。"
            )
        else:
            st.success(
                f"预测类别：{format_prediction(best, meta)}（置信度 {proba[best]:.2%}）"
            )

        chart = pd.DataFrame(
            {"类别": meta.get("labels", []), "概率": proba}
        ).set_index("类别")
        st.bar_chart(chart)
        st.caption("概率反映模型在该输入下的相对倾向，不等同于事实确定性。")

with st.expander("模型元数据"):
    st.json(meta)
