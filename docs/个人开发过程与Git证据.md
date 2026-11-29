# 个人开发过程与 Git 证据对照表

> 说明：本文件在提交完成后回填真实 commit 哈希。

## 一、开发阶段与提交对照

| 阶段 | 工作内容 | 对应文件 | 提交信息 |
| --- | --- | --- | --- |
| 基线 | 初始化仓库、文档骨架、远程配置 | `README.md`、`NOTICE.md`、`.gitignore` | `chore: initialize project scaffold with docs templates` |
| 核心功能 | 数据加载与分层划分、特征 Schema 校验、Pipeline 工厂、两模型同协议比较 | `src/config.py`、`src/data.py`、`src/schema.py`、`src/pipeline.py`、`src/evaluate.py`、`src/train.py` | `feat(train): add wine baseline with leak-free pipeline and two-model comparison` |
| 推理应用 | Streamlit 界面、阈值自主功能、模型元数据展示 | `app.py` | `feat(app): add streamlit inference UI with schema validation and threshold control` |
| 测试 | 数据/划分 6、评价 2、Pipeline 7、应用 6、自主功能 3，共 24 项 | `tests/` | `test: add 24 pytest cases for data, pipeline, app and threshold` |
| 证据与依赖 | 固定依赖锁文件、训练产物、测试与评价证据、排除 IDE 文件 | `requirements.txt`、`models/`、`artifacts/`、`.gitignore` | `chore: track locked requirements, model artifacts and test evidence` |
| 文档 | 模型卡、许可证、实验报告回填实测数据、本证据表 | `model_card.md`、`LICENSE`、`docs/` | `docs: add model card and record measured results with git evidence` |

## 二、提交数说明

- 需求：至少 5 个可解释的非合并 Commit。
- 实际：6 个非合并提交，覆盖基线、核心功能、自主功能、测试、证据、文档。

## 三、Issue 与 PR

| 类型 | 标题 | 说明 |
| --- | --- | --- |
| Issue | 数据划分与主指标定义 | 记录样本单位、标签、macro-F1 选择理由、划分策略 |
| Issue | 模型 Schema 与推理边界 | 记录 13 个特征顺序、越界提示策略、未知输入处理 |
| Issue | 阈值自主功能验收条件 | 记录覆盖率/准确性权衡的量化标准 |
| PR | feat: ML classification application | 关联上述 Issue，附 24 项测试证据与自审清单 |

## 四、可重复执行的验收命令

```powershell
git log --oneline --graph --decorate --all -n 30
git shortlog -sne HEAD
git remote -v
python -m src.train
python -m pytest -q
```

## 五、证据文件位置

| 证据 | 位置 |
| --- | --- |
| 两模型同协议评价 | `artifacts/tests/model_comparison.json` |
| 阈值自主功能证据 | `artifacts/tests/threshold_evidence.json` |
| 测试日志 | `artifacts/tests/pytest.log` |
| 混淆矩阵图 | `artifacts/figures/confusion_matrix.png` |
| 模型与元数据 | `models/model.joblib`、`models/model_meta.json` |
| Git 日志 | `artifacts/git/git-log.txt` |
| Git 贡献统计 | `artifacts/git/git-shortlog.txt` |
| 远程配置 | `artifacts/git/remotes.txt` |
