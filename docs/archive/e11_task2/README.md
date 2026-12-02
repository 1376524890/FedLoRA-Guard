
# E11 Task2 历史文件归档索引

本目录记录已停止的 Task2 设计与实验。历史文件和 Git 提交保留用于追溯，不得将旧 U 定义、旧 A+B=U+N1 公式、旧十客户端 11 分支或旧 R60 执行 Prompt 用于当前实验。

## 当前唯一有效设计（2026-12-02 冻结）

- 研究设计：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
- Agent Prompt：docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md
- 冻结记录：reports/e11_task2_ab_u_split_20261202/DECISION.md
- 历史恢复核验：reports/e11_task2_recovery_20261202/
- 活跃分支：experiment/e11-task2-ab-u-split-20261202

冻结定义：
- 00/U/10/01 为十客户端。
- 11 为 A+B+九个正常客户端，共十一客户端。
- A+B=U 指 LoRA 因子增量之和相等。
- A/B 只依赖 G、U 和冻结 λ，不依赖 N1…N9 的本地上传。
- AB11 使用 UZ11=U+Z+N1…N9 进行同数量聚合验收。
- 同轮交互项使用十一客户端配对控制。

## 已终止：R60 单轮 A/B 拆分（NO-GO）

- docs/experiments/E11_TASK2_R60_AB_SPLIT.md
- docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md
- configs/e11/task2_r60_ab.yaml
- src/e11/task2_r60_ab/
- scripts/run_e11_task2_r60_ab.sh
- scripts/e11_task2_r60_ab_tensorboard.sh
- reports/e11_task2_r60_ab_20261201/

终止原因：共同起点 G 来自 U 轨迹 global_059，已含 59 轮 U 训练影响，干净基线门失败。该实验只作为历史单轮 NO-GO 证据保留。

## 仍有参考价值的历史设计

- docs/experiments/E11_TASK2_DESIGN.md
- docs/experiments/E11_TASK2_CORE_EXPERIMENT_PLAN.md
- docs/experiments/E11_TASK2_V3_MATH_AND_COMPARABILITY_SPEC.md
- docs/experiments/E11_TASK2_FORMULA_CODE_MAP.md
- docs/experiments/E11_TASK2_REUSE_AUDIT_20261126.md

这些文件中的训练历史、指标定义、检测方法和数学分析可用于参考。旧拆分公式和旧客户端槽位不得直接用于新实验。

## 保留要求

1. P1、E-D3、E-D3b 的模型、上传、manifest、state 和评价文件保持不变。
2. 冻结配对数据保持不变。
3. 旧训练身份文件保持不变。
4. 新实验使用独立包、独立配置和独立产物目录。
5. 未经用户批准不得启动正式训练。
