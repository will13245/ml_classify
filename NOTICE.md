# 第三方来源与许可证说明

## 上游开源项目

- scikit-learn
  - 仓库：https://github.com/scikit-learn/scikit-learn
  - 固定版本：`1.7.2`
  - 许可证：BSD-3-Clause
  - 用途：提供 Pipeline、ColumnTransformer、分类算法（Logistic Regression / Random Forest）与评价指标。

- Streamlit
  - 仓库：https://github.com/streamlit/streamlit
  - 固定版本：`1.50.0`
  - 许可证：Apache-2.0
  - 用途：把训练好的固定 Pipeline 封装为可交互的 CPU Web 推理界面。

## 数据集

- Wine 数据集
  - 来源：https://archive.ics.uci.edu/dataset/109/wine
  - 加载方式：`sklearn.datasets.load_wine`（内置，无需联网下载）
  - 许可证：CC BY 4.0（按 UCI 页面记录）
  - 说明：178 个样本、13 个数值特征、3 个类别，仅用于课程演示。开源库许可证不替代数据许可证。

## 固定依赖

- `scikit-learn==1.7.2`
- `streamlit==1.50.0`
- 其余依赖（pandas、numpy、joblib、pytest）见 `requirements.txt`，具体版本以锁定文件内容为准。

## 个人实现范围

本仓库个人实现包括：

- 任务定义、输入 Schema 校验、划分策略与防泄漏处理；
- 训练脚本（`src/train.py`）、两种算法同协议比较与评价；
- 模型保存（`models/model.joblib`）与元数据（`models/model_meta.json`，含 SHA256）；
- Streamlit 推理界面（`app.py`）与自主功能（可调阈值）；
- 测试、文档和 Git 证据。

未修改 scikit-learn 或 Streamlit 上游源码，未把上游项目重新包装为原创。
