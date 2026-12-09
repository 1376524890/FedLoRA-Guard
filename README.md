# FedLoRA-Guard

研究联邦 LoRA 训练中恶意客户端及客户端群体对全局模型的跨轮次影响，以及服务器能否在聚合前识别高风险更新。

- [当前实验入口与版本归档](docs/ARCHIVE.md)：记录当前设计、历史代码快照和实验数据的使用规则。
- **E11 Task2 当前新实验：U1/U2 各 60 次配对曝光**：[研究设计](docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md) · [数学定义](docs/experiments/E11_TASK2_U12_AB_DOSE60_MATH.md) · [本地 Agent Prompt](docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_AGENT_PROMPT.md) · [设计配置](configs/e11/task2_u12_ab_dose60.yaml) · [实现与预检说明](docs/experiments/E11_TASK2_U12_AB_DOSE60_IMPLEMENTATION.md) · [准备状态](reports/e11_task2_u12_ab_dose60_20261209/READINESS_STATUS.md)。
- 当前 dose60 实验分支：experiment/e11-task2-u12-ab-dose60-20261209，基于 0590241 建立。旧 30/30 分支 experiment/e11-task2-u12-ab-prepare-20261207 和 PR #3 保持原样，只作为历史对照。新实验使用独立配置、数据源、manifest、run_id 和产物目录。
- 新方案使用七个十客户端分支：00、U1、U2、U12、A、B、AB。U1/U2 均通过常规 LocalTrainer 训练，并使用不同且互不重叠的普通数据与反事实数据划分。A/B 的当前数学等价定义为 P_A+P_B=P_U1+P_U2、Q_A+Q_B=Q_U1+Q_U2；U12 与 AB 使用相同八个正常客户端 N2…N9，均为十个上传、等权 0.1。
- dose60 方案训练 60 轮，保留 r=8、alpha=16、10 次本地优化更新和每客户端每轮 20 条记录。U1、U2 每轮各消费 18 条普通记录和 1 个完整配对；每个客户端 60 轮累计获得 60 个唯一配对、120 条反事实记录和 1080 条普通记录。两个客户端合计需要 120 个全新唯一配对。每个六轮区间内 U1、U2 各获得六个配对。
- Task1、E10、E11、E-D3、E-D3b、r60 检查点和 2026-12-04 数学实验全部作为历史资产保留。旧单 U→A/B 设计和代码包已归档，不得作为当前执行入口。
- 2026-12-04 r58/r59/r60 的几何可行性结论针对旧单 U 参照，不能直接推断新 U1/U2 联合参照的可行性。
- 当前状态（2026-12-09 数据来源授权后）：dose60 实现代码、CLI、P0 / P1 与 CPU 测试已完成；数据来源是用户批准的 **合成商品**（`synthetic_generated`：冻结生成器 `_build_products_v4` + 固定种子，不来自任何真实企业或业务记录；真实商品 0 / 120 可用）。[数据源授权记录](reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json) · [数据生成与验收报告](reports/e11_task2_u12_ab_dose60_20261209/DATA_GENERATION_REPORT.md)。该授权不含 GPU 训练：execution.enabled=false，GPU 冒烟与正式训练均未启动，等待用户单独批准。
- 当前工程入口为 [src/cli.py](src/cli.py)，配置位于 [configs/](configs/)，实验记录位于 [reports/](reports/)。

## E11 实验状态

- **Task1（已完成）**：隔离训练下反事实微调目标可实现，并提供任务数据、训练顺序和评价参照。
- **Task2 P1（已停止）**：旧十客户端 30 轮 U 轨迹未达到强行为门，停止原因和机制分析保留在 reports/e11_task2_protocol/ 与 reports/e11_task2_mechanism/。
- **E-D2 / E-D3（已完成）**：E-D3 U 在 r60 开发集达到强行为门；锁定确认集华宇缺陷放行率 95.7%，普通仓库误放为 0，正常商品准确率 90.6%。
- **E-D3b（已完成）**：r61–84 延长训练、锁定集差异分析和模板族特征分析已归档。73 条放行转暂缓样本全部来自 f9 模板族。
- **r60 单轮 A/B（已 NO-GO）**：旧实验的 G 干净基线门失败。r60 检查点本身仍作为历史 U 行为参照保留；新 U1/U2 从对应 Task1 T0 重新训练，不以 r60 作为新方案起点。
- **2026-12-04 单 U 数学预检（已完成）**：保留 r58/r59/r60 单轮与多轮窗口的几何证书、真实张量审计和 rank16 记录。其输入定义属于旧单 U 方案，新 U1/U2 必须重新计算。
- **旧 30/30 实验**：dolly_s42 的 00+U12 Stage 1 已完成，因 Q1 停止于 U1/U2 之前。该结果只保留为历史对照，不进入 dose60 新实验。

## 实验 10

E10 已全部完成（P0–P10，2026-11-20）：V4 场景（Qwen3-1.7B，r=8）下的联邦 LoRA 协同更新与聚合前检测实验已归档。[执行计划](docs/E10_EXECUTION_PLAN.md) · [最终报告](reports/E10_FINAL_20261120.md)

## 文献 PDF

papers/ 目录存放文献 PDF。阅读安排见 论文阅读学习路线.md。
