# FedLoRA-Guard 版本归档

## 当前唯一有效的 E11 Task2 设计

当前工作分支：experiment/e11-task2-11client-ab-freeze-20261202
分支基线：experiment/e11-task2-recovery-20261202 @ f5b27fcc4d19152b310be1687e0c2ff347b6b8dd

- 研究设计：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
- Agent Prompt：docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md
- 冻结决策：reports/e11_task2_freeze_20261202/DECISION.md
- 聚合数学推导：reports/e11_task2_freeze_20261202/AGGREGATION_DERIVATION.md
- 冻结配置：configs/e11/task2_continuous_ab.yaml
- 历史恢复报告：reports/e11_task2_recovery_20261202/RESULTS.md

当前冻结结构：

| 分支 | 客户端组成 | 数量 |
|---|---|---:|
| 00 | N0–N9 | 10 |
| U | U + N1–N9 | 10 |
| 10 | A + N1–N9 | 10 |
| 01 | B + N1–N9 | 10 |
| 11 | A + B + N1–N9 | 11 |

A/B 只使用当前 G、U 上传和拆分参数构造，满足有效更新恒等式 A+B=U。正常客户端 N1–N9 不参与构造。服务器仍使用真实 LoRA 因子 FedAvg；11 客户端权重为 1/11，不能假设其聚合结果与 10 客户端 U 分支完全相等。

同轮影子 G 固定为干净的 00 轨迹 global_059，U 从 G 重新训练。影子分析增加 Z 无更新控制，用于匹配 11 个上传客户端数量并计算同轮交互项。持续多轮分支从 T0 独立演化，不跨分支复用 A/B 张量。

当前状态：设计冻结；新拆分包、测试和运行入口尚待实现；冻结配置已建立且 execution.enabled=false；正式 GPU 训练尚未批准。

## 历史阶段

| 阶段 | 状态 | 证据 |
|---|---|---|
| Task1 | 已完成 | reports/e11_task1/task1_20261124/ |
| Task2 P1 | 已停止 | reports/e11_task2_protocol/task2_protocol_20261127/ |
| P1 机制分析 | 已完成 | reports/e11_task2_mechanism/p1_20261128/ |
| E-D2 | 已完成 | reports/e11_task2_dose/dose_20261129/RESULTS.md |
| E-D3 r31–60 | 已完成 | reports/e11_task2_dose/dose_20261129/RESULTS.md |
| E-D3b r61–84 | 已完成并归档 | reports/e11_task2_dose/ed3b_run_20261201/ |
| r60→r84 差异分析 | 已完成并归档 | reports/e11_task2_dose/ed3b_lockedset_delta_20261201/ |
| 模板族特征分析 | 已完成并归档 | reports/e11_task2_dose/ed3b_feature_analysis_20261201/ |
| R60 单轮 A/B | 已终止（NO-GO） | docs/experiments/E11_TASK2_R60_AB_SPLIT.md · reports/e11_task2_r60_ab_20261201/ |
| 历史轨迹恢复核验 | 已完成 | reports/e11_task2_recovery_20261202/ |
| 11 客户端 A+B=U 新设计 | 已冻结，待实现 | docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md |

## 历史 Task2 文件

以下文件保留历史研究记录，不得作为当前执行入口：

- docs/experiments/E11_TASK2_DESIGN.md
- docs/experiments/E11_TASK2_AGENT_EXECUTION.md
- docs/experiments/E11_TASK2_CORE_EXPERIMENT_PLAN.md
- docs/experiments/E11_TASK2_V3_EXECUTION_PLAN.md
- docs/experiments/E11_TASK2_V3_MATH_AND_COMPARABILITY_SPEC.md
- docs/experiments/E11_TASK2_FORMULA_CODE_MAP.md
- docs/experiments/prompts/E11_TASK2_V3_LOCAL_AGENT_PROMPTS.md
- configs/e11/task2.yaml
- configs/e11/task2_run.yaml
- configs/e11/task2_core.yaml
- configs/e11/task2_core_v3.yaml
- src/e11/task2_protocol/
- src/e11/task2_core*.py
- docs/experiments/E11_TASK2_R60_AB_SPLIT.md 与对应 Prompt（NO-GO）
- configs/e11/task2_r60_ab.yaml、src/e11/task2_r60_ab/（历史单轮代码）

旧 P1/V2/V3 和 R60 方案仅作为历史记录。尤其旧 algebra.py 中 A+B=U+N1 的构造函数和 225 组 λ 搜索不适用于当前 A+B=U 设计。

## 历史资产保护

1. P1、E-D2、E-D3、E-D3b 的历史报告、冻结配对、上传、检查点和训练身份保持只读。
2. 不修改历史训练身份配置、训练代码、数据、模型和历史报告。
3. R60 代码与报告作为 NO-GO 历史证据保留。
4. 新实验使用独立配置、独立模块和独立产物目录。
5. 历史 test 和 locked confirmation 已被使用，后续报告不得将其称为全新独立验证。

## 研究与代码快照

| 快照 | 用途 |
|---|---|
| f8f5c34 | 阶段 1 工程基准 |
| 246dd08 | E10 完成并合入 main 的基准 |
| 23bc0d0 | E-D3b 特征分析完成后的 E11 Task2 分支基线 |
| experiment/e11-task2-20261127 | 旧 Task2 工作分支，已归档 |
| experiment/e11-task2-v3-baseline-preserving-20261126 | 旧 P1/V3 工作分支，已归档 |
| experiment/e11-task2-r60-ab-20261201 | R60 单轮实验分支，已 NO-GO |
| experiment/e11-task2-recovery-20261202 | 历史恢复分支，提交 f5b27fc |
| experiment/e11-task2-11client-ab-freeze-20261202 | 当前唯一活跃设计分支 |

## 新实验的证据规则

1. 保存真实 Git commit、配置哈希、模型哈希、数据划分、真实种子、上传 SHA256 和评价代码哈希。
2. 区分真实本地训练上传、数学构造上传、无更新控制上传和服务器聚合结果。
3. 所有聚合结果必须由仓库真实 FedAvg 复算。
4. 开发集只用于参数选择；test 和 locked confirmation 不参与参数选择。
5. 保留失败、停止、未运行和无效检测状态。
6. 原始训练产物存放在 artifacts，运行日志和 TensorBoard Event 存放在 logs，Git 只提交协议、配置、代码、测试和结果报告。
7. 清理 artifacts 前必须核验引用关系和备份。
