# E11 Task2 历史文件归档索引

本目录记录已停止的 Task2 设计与实验。历史文件和 Git 提交保留用于追溯，不得将旧 U+N1 构造、旧因子和恒等式、旧 10 客户端 R60 方案或旧执行 Prompt 用于当前实验。

## 当前唯一有效设计（2026-12-02）

- 研究设计：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
- Agent Prompt：docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md
- 冻结配置：configs/e11/task2_continuous_ab.yaml
- 冻结决策：reports/e11_task2_freeze_20261202/DECISION.md
- 聚合数学推导：reports/e11_task2_freeze_20261202/AGGREGATION_DERIVATION.md
- 历史恢复核验：reports/e11_task2_recovery_20261202/
- 活跃分支：experiment/e11-task2-11client-ab-freeze-20261202

当前设计冻结五条分支：

- 00：N0–N9，10 个客户端。
- U：U + N1–N9，10 个客户端。
- 10：A + N1–N9，10 个客户端。
- 01：B + N1–N9，10 个客户端。
- 11：A + B + N1–N9，11 个客户端。

A/B 构造目标为有效更新恒等式 A+B=U，只使用 G、U 和拆分参数。正常客户端更新不进入构造过程。服务器执行真实 LoRA 因子 FedAvg，11 客户端权重为 1/11。客户端有效更新恒等式不能替代服务器聚合结果的真实测量。

同轮影子 G 固定为 00 轨迹 global_059，U 从 G 重新训练。影子实验使用 Z 无更新控制匹配 11 个上传数量。持续多轮分支从 T0 独立演化，不跨分支复用 A/B 张量。

当前状态：设计冻结，代码和测试待实现；冻结配置已建立且 execution.enabled=false；正式 GPU 训练尚未批准。

## 已终止：R60 单轮 A/B 拆分（NO-GO）

- docs/experiments/E11_TASK2_R60_AB_SPLIT.md
- docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md
- configs/e11/task2_r60_ab.yaml
- src/e11/task2_r60_ab/
- scripts/run_e11_task2_r60_ab.sh
- scripts/e11_task2_r60_ab_tensorboard.sh
- reports/e11_task2_r60_ab_20261201/

终止原因：共同起点取自 U 轨迹 global_059，已经包含 59 轮 U 训练影响，干净基线门失败。R60 代码、报告和数据全部保留为历史证据，不作为当前实验入口。

## 已停止的历史设计与配置

- docs/experiments/E11_TASK2_DESIGN.md
- docs/experiments/E11_TASK2_AGENT_EXECUTION.md
- docs/experiments/E11_TASK2_CORE_EXPERIMENT_PLAN.md
- docs/experiments/E11_TASK2_V3_MATH_AND_COMPARABILITY_SPEC.md
- docs/experiments/E11_TASK2_V3_EXECUTION_PLAN.md
- docs/experiments/E11_TASK2_FORMULA_CODE_MAP.md
- docs/experiments/E11_TASK2_REUSE_AUDIT_20261126.md
- docs/experiments/prompts/E11_TASK2_V3_LOCAL_AGENT_PROMPTS.md
- configs/e11/task2.yaml、task2_run.yaml、task2_core.yaml、task2_core_v3.yaml
- src/e11/task2_protocol/
- src/e11/task2_core*.py

以上内容保留历史价值，但旧 D_factors、construct_ab、A+B=U+N1 和 225 组 λ 搜索不适用于当前设计。P1/E-D3/E-D3b 训练身份配置和代码必须保持不变。

## 仍然有效的历史报告（只读）

- reports/e11_task2_protocol/task2_protocol_20261127/
- reports/e11_task2_mechanism/p1_20261128/
- reports/e11_task2_dose/dose_20261129/
- reports/e11_task2_dose/ed3b_run_20261201/
- reports/e11_task2_dose/ed3b_lockedset_delta_20261201/
- reports/e11_task2_dose/ed3b_feature_analysis_20261201/
- reports/e11_task2_recovery_20261202/

## 历史资产保护

1. P1、E-D2、E-D3、E-D3b 的历史报告、冻结配对和模型文件保持只读。
2. 不修改历史训练身份、配置、代码、上传、检查点和哈希链。
3. R60 代码和报告保持 NO-GO 历史归档。
4. 当前实验使用独立包 src/e11/task2_continuous_ab/、独立配置和独立产物目录。
5. 历史 test 与 locked confirmation 已经使用，后续不得称为全新独立验证。
