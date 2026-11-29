# 机器学习智能分类系统

一个以 scikit-learn 与 Streamlit 为开源基线的二次开发实验项目：scikit-learn 负责 Pipeline 训练、两种算法比较与评价，Streamlit 把训练好的固定模型封装成可交互的 Web 推理界面，模型与元数据落盘保证新进程加载预测一致。

> 本实验为课程作业，最终交付包含模型比较、评价、交互推理界面、测试、Git 证据与 PPT 展示。

## 功能清单

- 数据基线：使用内置 Wine 数据集（178 样本、13 数值特征、3 类别），分层划分且可复现。
- Pipeline 训练：预处理（缺失值填补 + 标准化）与模型焊在同一 Pipeline，训练/推理共用一套规则，避免数据泄漏。
- 模型比较：在相同训练折、相同主指标下交叉验证比较 Logistic Regression 与 Random Forest。
- 评价报告：输出 Accuracy、macro Precision/Recall/F1 与混淆矩阵；测试集只评价一次。
- 模型保存：导出完整 Pipeline（`models/model.joblib`）与元数据（`models/model_meta.json`，含版本、特征、标签、指标、Git Commit、SHA256）。
- 交互推理：Streamlit 界面加载固定模型，输入校验后实时预测，显示类别、概率与模型版本。
- 二次开发（自主功能）：可调分类阈值，展示不同阈值下 Precision/Recall 与混淆矩阵的变化。
- 安全边界：只加载本人训练且 SHA256 校验通过的模型，不接收用户上传的任意模型文件。

## 技术栈与固定版本

- Python：3.12
- scikit-learn：`1.7.2`（BSD-3-Clause）— Pipeline、算法、评价
- Streamlit：`1.50.0`（Apache-2.0）— 交互推理界面
- pandas / NumPy：数据处理
- joblib：模型保存与加载
- pytest：自动化测试
- 数据：Wine 数据集（UCI，CC BY 4.0），`sklearn.datasets.load_wine` 内置加载，无需联网

## 系统架构

```mermaid
flowchart LR
  Data[原始数据集 Wine] --> Split[Schema 检查 + 分层划分]
  Split --> PA[Pipeline A: 预处理+LR]
  Split --> PB[Pipeline B: 预处理+RF]
  PA --> CV[交叉验证/主指标]
  PB --> CV
  CV --> Select[选择模型与阈值]
  Select --> Test[一次最终测试]
  Test --> Save[model.joblib + model_meta.json]
  Save --> App[Streamlit 推理应用]
  User[用户输入] --> Validate[输入 Schema 校验]
  Validate --> App
  App --> Result[预测/概率/限制说明]
```

架构说明：
- 预处理器与模型保存在同一 Pipeline，训练和推理不会各写一套规则。
- 模型选择使用交叉验证，最终测试集不反复调参。
- 模型文件旁保存训练时间、版本、特征顺序、标签和指标。
- Web 应用只加载已验证模型，不在每次用户点击时重新训练。

## 环境要求

```powershell
python --version
pip --version
```

## 快速启动

1. 创建并激活虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. 安装依赖（版本固定，见 `requirements.txt`）：

```powershell
pip install -r requirements.txt
```

3. 训练模型并保存（生成 `models/model.joblib` 与 `models/model_meta.json`）：

```powershell
python -m src.train
```

4. 启动交互推理界面：

```powershell
streamlit run app.py
```

5. 浏览器打开 http://localhost:8501 ，输入 13 个化学指标数值，点击预测。

## 测试

```powershell
python -m pytest -q
```

测试覆盖（对应 PDF 第13节最低数量）：

- 数据/划分测试（5）：Schema、标签、分层、可复现、无泄漏。
- 模型评价（2）：至少两种算法同协议比较。
- Pipeline 测试（6）：缺失、未知类别、保存/加载、列顺序、原始输入可预测。
- 应用测试（6）：合法/非法/边界/批量输入，提示清楚不暴露堆栈。
- 自主功能测试（3）：阈值变化对 Precision/Recall 的影响。

测试日志输出到 `artifacts/tests/pytest.log`。

## 验证演示流程

1. 运行 `python -m src.train`，确认两模型评价表与混淆矩阵生成在 `artifacts/figures/`。
2. 运行 `streamlit run app.py`，输入一条合法样本，确认返回预测类别与概率。
3. 输入一条越界（超出训练特征范围）样本，确认出现分布差异提示。
4. 拖动阈值滑块，确认预测类别随阈值变化。
5. 重启应用，确认加载的是保存的固定模型（模型版本号一致）。

## 安全注意事项

- `joblib`/`pickle` 加载可能执行代码：只加载本人训练且 SHA256 校验通过的模型，不接收用户上传的任意模型文件。
- 模型元数据（`model_meta.json`）在加载时校验 scikit-learn 版本与特征 Schema，避免旧界面调用新模型。
- 概率输出仅作课程演示参考，不表述为事实确定性；界面标注适用限制。

## 二次开发与开源边界

- 上游固定版本：scikit-learn `1.7.2`、Streamlit `1.50.0`。
- 上游远程：`upstream=https://github.com/scikit-learn/scikit-learn.git`（归因用，不 Fork）。
- 个人仓库：`origin=https://github.com/will13245/ml_classify.git`。
- 许可证与第三方来源见 `LICENSE` 和 `NOTICE.md`。
- 业务规则取舍见 `docs/业务规则决策记录.md`。
- 模型卡见 `model_card.md`。
- Git 过程证据见 `docs/个人开发过程与Git证据.md`。

## 实测结果

- 交叉验证（5 折，macro-F1）：Logistic Regression `0.9796 ± 0.0273`，Random Forest `0.9789 ± 0.0285`。
- 选定模型：Logistic Regression（精度相当，耗时约 1/9，模型 2.7 KB vs 418.6 KB）。
- 最终测试集（仅评价一次）：Accuracy `0.9722`、macro Precision `0.9778`、macro Recall `0.9667`、macro F1 `0.9710`。
- 测试：`24 passed`。
- 证据文件：`artifacts/tests/model_comparison.json`、`artifacts/tests/threshold_evidence.json`、`artifacts/tests/pytest.log`、`artifacts/figures/confusion_matrix.png`。

## 已知限制

- 仅在普通 CPU 电脑运行，不依赖 GPU 或 Jupyter。
- 模型与数据为课程演示用途，不用于真实生产决策。
- 训练数据仅 178 条，分布外输入仅做越界提示，未实现真正的漂移检测。
