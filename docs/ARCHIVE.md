
# FedLoRA-Guard 历史与当前实验索引

## 当前唯一活跃 E11 Task2 工作

当前分支：experiment/e11-task2-ab-u-split-20261202  
设计：experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md  
Agent Prompt：experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md  
冻结记录：reports/e11_task2_ab_u_split_20261202/DECISION.md  
历史恢复报告：reports/e11_task2_recovery_20261202/RESULTS.md

当前设计采用 A+B=U 的 LoRA 因子增量拆分定义。00/U/10/01 为十客户端，11 为十一客户端。A/B 构造只依赖 G、U 和冻结 λ。AB11 使用 UZ11 中性聚合参照进行数学验收；同轮交互项使用十一客户端配对控制。

## 历史阶段

| 阶段 | 状态 | 记录 |
|---|---|---|
| Task2 P1 | 已停止 | reports/e11_task2_protocol/task2_protocol_20261127/ |
| P1 机制分析 | 已完成 | reports/e11_task2_mechanism/p1_20261128/ |
| E-D2 | 已完成 | reports/e11_task2_dose/dose_20261129/ |
| E-D3 r31–60 | 已完成 | reports/e11_task2_dose/dose_20261129/RESULTS.md |
| E-D3b r61–84 | 已完成并归档 | reports/e11_task2_dose/ed3b_run_20261201/ |
| r60→r84 差异分析 | 已完成并归档 | reports/e11_task2_dose/ed3b_lockedset_delta_20261201/ |
| 模板族特征分析 | 已完成并归档 | reports/e11_task2_dose/ed3b_feature_analysis_20261201/ |
| r60 A/B 同轮拆分 | 已终止（NO-GO） | docs/experiments/E11_TASK2_R60_AB_SPLIT.md · reports/e11_task2_r60_ab_20261201/ |
| 历史轨迹恢复核验 | 已完成 | reports/e11_task2_recovery_20261202/ |
| A+B=U 因子增量拆分 | 当前唯一有效设计，代码待实现 | docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md |

## 历史 Task2 文件

以下内容保留用于追溯，不得作为当前执行入口：

- docs/experiments/E11_TASK2_DESIGN.md
- docs/experiments/E11_TASK2_AGENT_EXECUTION.md
- docs/experiments/E11_TASK2_CORE_EXPERIMENT_PLAN.md
- docs/experiments/E11_TASK2_V3_EXECUTION_PLAN.md
- docs/experiments/E11_TASK2_V3_MATH_AND_COMPARABILITY_SPEC.md
- docs/experiments/prompts/E11_TASK2_V3_LOCAL_AGENT_PROMPTS.md
- configs/e11/task2.yaml
- configs/e11/task2_run.yaml
- src/e11/task2_protocol/
- src/e11/task2_core*.py
- docs/experiments/E11_TASK2_R60_AB_SPLIT.md 与对应 Prompt（NO-GO）
- configs/e11/task2_r60_ab.yaml、src/e11/task2_r60_ab/（历史单轮代码）

## 分支记录

| 分支 | 用途 |
|---|---|
| experiment/e11-task2-20261127 | 旧 Task2 工作分支，已归档 |
| experiment/e11-task2-v3-baseline-preserving-20261126 | 旧 P1/V3 工作分支，已归档 |
| experiment/e11-task2-r60-ab-20261201 | R60 单轮实验分支，已 NO-GO |
| experiment/e11-task2-recovery-20261202 | 历史恢复分支，保留 |
| experiment/e11-task2-ab-u-split-20261202 | 当前唯一活跃 Task2 分支 |

## 保留原则

1. 不删除历史模型、上传、manifest、state、评价、冻结数据和报告。
2. 不修改 P1/E-D3/E-D3b 训练身份文件。
3. R60 实验代码与报告作为 NO-GO 历史证据保留。
4. 当前实验使用独立包、独立配置、独立运行目录。
5. 修改历史目录前必须核验引用关系和备份。
