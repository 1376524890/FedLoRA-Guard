# FedLoRA-Guard 版本归档

## 当前唯一活跃 Task2 工作

当前活跃分支：experiment/e11-task2-r60-ab-20261201
当前设计：experiments/E11_TASK2_R60_AB_SPLIT.md
当前配置：configs/e11/task2_r60_ab.yaml
当前 Agent Prompt：experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md

当前任务以 E-D3 r60 的真实 U 客户端上传为完整更新参照，进行同一起点 00/U/10/01/11 单轮对照。训练开关关闭，代码实现和正式训练尚待执行。不得将 global_060 当成 U 客户端上传；U 的来源是 round_060/uploads/U.safetensors，global_060 是 U 与九个正常客户端的聚合结果。

## E11 历史阶段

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
| r60 A/B 同轮拆分 | 当前活跃设计 | docs/experiments/E11_TASK2_R60_AB_SPLIT.md |

## 历史 Task2 文件

以下文档和配置保留原始研究记录，不得作为当前 r60 A/B 实验入口：

- docs/experiments/E11_TASK2_DESIGN.md
- docs/experiments/E11_TASK2_AGENT_EXECUTION.md
- docs/experiments/E11_TASK2_CORE_EXPERIMENT_PLAN.md
- docs/experiments/E11_TASK2_V3_EXECUTION_PLAN.md
- docs/experiments/E11_TASK2_V3_MATH_AND_COMPARABILITY_SPEC.md
- docs/experiments/prompts/E11_TASK2_V3_LOCAL_AGENT_PROMPTS.md
- configs/e11/task2.yaml
- configs/e11/task2_run.yaml
- configs/e11/task2_core.yaml
- configs/e11/task2_core_v3.yaml
- src/e11/task2_protocol/
- src/e11/task2_core*.py

旧 P1 轨迹触发停止条件，旧 V2/V3 方案均已停止。历史文件保留用于追溯，当前实验使用独立配置、独立模块和独立产物目录。

## 研究与代码快照

| 快照 | 用途 |
|---|---|
| f8f5c34 | 阶段 1 工程基准 |
| 246dd08 | E10 完成并合入 main 的基准 |
| 23bc0d0 | E-D3b 特征分析完成后的 E11 Task2 分支基线 |
| experiment/e11-task2-20261127 | 旧 Task2 工作分支，已归档 |
| experiment/e11-task2-v3-baseline-preserving-20261126 | 旧 P1/V3 工作分支，已归档 |
| experiment/e11-task2-r60-ab-20261201 | 当前唯一活跃 Task2 工作分支 |

旧分支引用保留为历史记录。当前 Task2 的新提交只进入活跃分支，并按本次 Git 收束安排快进合入 main。

## 新实验的证据使用规则

1. 保存真实 Git commit、配置哈希、源文件哈希、模型与 Tokenizer 哈希、数据划分、真实种子、上传 SHA256 和评价代码哈希。
2. 区分真实本地训练上传、数学构造上传和服务器聚合结果。
3. 所有聚合结果必须由仓库真实 FedAvg 复算。
4. 开发集只用于参数搜索；锁定确认集不参与参数选择。
5. 保留失败、停止、未运行和无效检测状态，不得将无效检测记录为漏检。
6. 训练原始产物存放在 artifacts，运行日志和 TensorBoard Event 存放在 logs，Git 只提交协议、配置、代码、测试和结果报告。
7. 清理 artifacts 前必须核验引用关系和备份。E-D3 r60 的 G、U、N1～N9、round manifest、state 和 chain 是当前实验的源证据，不得删除。
