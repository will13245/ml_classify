# 模型卡（Model Card）

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 模型名称 | wine-variety-classifier |
| 任务类型 | 三分类 |
| 训练库 | scikit-learn 1.7.2 |
| 模型文件 | `models/model.joblib`（完整 Pipeline） |
| 元数据 | `models/model_meta.json`（版本、特征、标签、指标、Git Commit、SHA256） |
| 数据来源 | UCI Wine Dataset，经 `sklearn.datasets.load_wine` 内置加载 |
| 数据许可证 | CC BY 4.0（按 UCI 页面记录） |

## 用途（Intended Use）

- 课程实验演示：展示从 Pipeline 训练、两模型比较、模型保存到 Web 实时预测的完整链路。
- 教学场景下用于讲解数据泄漏防控、macro-F1 指标含义与阈值权衡。

## 非用途（Out-of-Scope Use）

- 不得用于任何真实酿酒、质检、食品安全或商业决策。
- 不得作为医疗、法律或安全相关判断依据。
- 不得用于对个人进行评估或画像。

## 样本单位

一瓶葡萄酒的一次化学测量记录。

## 特征（13 个数值特征）

`alcohol`、`malic_acid`、`ash`、`alcalinity_of_ash`、`magnesium`、`total_phenols`、
`flavanoids`、`nonflavanoid_phenols`、`proanthocyanins`、`color_intensity`、`hue`、
`od280/od315_of_diluted_wines`、`proline`

## 标签

3 个品种类别，界面显示为 `class_0`、`class_1`、`class_2`。

## 主指标

**macro-F1**。三类样本相对均衡，macro 平均对每一类同等加权，能暴露少数类被忽略的问题。

同时报告 Accuracy、macro Precision、macro Recall 与混淆矩阵；最终测试集只评价一次。

## 已知风险与限制

- **分布外输入**：训练数据仅 178 条、产地与年份范围有限；输入显著偏离训练范围时预测不可靠，界面会给出越界提示。
- **概率非确定性**：输出概率未做校准，不等同于事实确定性，界面已标注该限制。
- **小样本**：数据规模小，指标存在波动，交叉验证标准差需一并参考。
- **类别语义**：`class_0/1/2` 仅为编号，未映射到具体品种名称。
- **版本依赖**：模型文件依赖 scikit-learn 1.7.2，跨主版本不保证可反序列化；加载时校验版本与 SHA256。

## 伦理与安全

- 不收集、不存储用户真实数据；界面输入仅用于本地推理。
- 只加载本人训练且 SHA256 校验通过的模型文件，不接收用户上传的任意模型（防范 `joblib`/`pickle` 反序列化执行代码）。
