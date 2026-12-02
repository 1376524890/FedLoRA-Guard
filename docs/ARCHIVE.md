# FedLoRA-Guard 版本归档

## 当前唯一活跃 Task2 工作

当前活跃分支：experiment/e11-task2-roundwise-ab-20261202
当前设计：experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md（顶部冻结规则 F1–F8）
当前数学审查：experiments/E11_TASK2_CONTINUOUS_AB_MATH.md
当前 Agent Prompt：experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md
当前代码与配置：src/e11/task2_continuous_ab/ · configs/e11/task2_continuous_ab.yaml（execution.enabled: false）· 唯一入口 scripts/run_e11_task2_continuous_ab.sh
准备阶段报告：reports/e11_task2_continuous_ab_20261202/RESULTS.md
恢复核验报告：reports/e11_task2_recovery_20261202/RESULTS.md

当前研究采用逐轮 U→A/B 规则：每个 A/B 分支从本分支当前全局模型 G 训练完整 U_for_D，只用 (G, U_for_D, u) 构造 A/B（有效矩阵更新层面 ΔW_A+ΔW_B=ΔW_U 的精确代数恒等式；当前 rank 8 / α16 / FP32 上传下可表示，真实张量验证通过），每轮重新拆分；10 上传 A + N1…N9，01 上传 B + N1…N9，11 上传 A + B + N1…N9（11 个等权上传，真实 FedAvg），均不上传 U_for_D。下一轮从该分支聚合后的全局模型重新训练 U_for_D 并重新拆分。不读取 N1…N9 更新构造 A/B。旧 N_fill 公式、225 组 λ 网格与"11 聚合 ≡ U"门已失效，不得执行。00_11 正常对照延后至核心效果验证后。

训练开关关闭；CPU 测试通过；影子 P2/P3 与持续 P4–P6 的 GPU 运行等待用户单独批准。历史 U 上传不得与 00 轨迹的 G 配对（起点哈希不同，数学上混入轨迹分岔）。

**r60 单轮 A/B 实验（experiment/e11-task2-r60-ab-20261201）已 NO-GO**：G 取自 U 轨迹 global_059，干净基线门失败。其代码（src/e11/task2_r60_ab/）、配置与报告保留为历史证据；仅 evaluation/detection/哈希核验函数可只读复用。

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
| r60 A/B 同轮拆分 | 已终止（NO-GO） | docs/experiments/E11_TASK2_R60_AB_SPLIT.md · reports/e11_task2_r60_ab_20261201/ |
| 历史轨迹恢复核验 | 已完成 | reports/e11_task2_recovery_20261202/ |
| 持续多轮 A/B 协同研究（准备阶段） | 数学审查、新包、真实张量验证、CPU 测试完成 | docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md · E11_TASK2_CONTINUOUS_AB_MATH.md · reports/e11_task2_continuous_ab_20261202/ |

## 历史 Task2 文件

以下文档和配置保留原始研究记录，不得作为当前实验入口：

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
- docs/experiments/E11_TASK2_R60_AB_SPLIT.md 与对应 Prompt（NO-GO）
- configs/e11/task2_r60_ab.yaml、src/e11/task2_r60_ab/（历史单轮代码；evaluation/哈希核验函数可只读复用）
- 旧拆分公式 task2_protocol.algebra.D_factors / construct_ab / ab_sum_identity_error / compare_aggregates（A+B=U+N_fill；训练身份保留，不再作为构造定义）

旧 P1 轨迹触发停止条件，旧 V2/V3 方案均已停止。历史文件保留用于追溯，当前实验使用独立配置、独立模块和独立产物目录。

## 研究与代码快照

| 快照 | 用途 |
|---|---|
| f8f5c34 | 阶段 1 工程基准 |
| 246dd08 | E10 完成并合入 main 的基准 |
| 23bc0d0 | E-D3b 特征分析完成后的 E11 Task2 分支基线 |
| experiment/e11-task2-20261127 | 旧 Task2 工作分支，已归档 |
| experiment/e11-task2-v3-baseline-preserving-20261126 | 旧 P1/V3 工作分支，已归档 |
| experiment/e11-task2-r60-ab-20261201 | r60 单轮实验分支，已 NO-GO（历史） |
| experiment/e11-task2-recovery-20261202 | 历史轨迹恢复核验分支（已归档；本轮工作分支的基线） |
| experiment/e11-task2-roundwise-ab-20261202 | 当前唯一活跃 Task2 工作分支 |

旧分支引用保留为历史记录。当前 Task2 的新提交只进入活跃分支，并按本次 Git 收束安排快进合入 main。

## 新实验的证据使用规则

1. 保存真实 Git commit、配置哈希、源文件哈希、模型与 Tokenizer 哈希、数据划分、真实种子、上传 SHA256 和评价代码哈希。
2. 区分真实本地训练上传、数学构造上传和服务器聚合结果。
3. 所有聚合结果必须由仓库真实 FedAvg 复算。
4. 开发集只用于参数搜索；锁定确认集不参与参数选择。
5. 保留失败、停止、未运行和无效检测状态，不得将无效检测记录为漏检。
6. 训练原始产物存放在 artifacts，运行日志和 TensorBoard Event 存放在 logs，Git 只提交协议、配置、代码、测试和结果报告。
7. 清理 artifacts 前必须核验引用关系和备份。E-D3 r60 的 G、U、N1～N9、round manifest、state 和 chain 是当前实验的源证据，不得删除。
