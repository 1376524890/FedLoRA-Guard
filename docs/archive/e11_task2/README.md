# E11 Task2 历史文件归档索引

本目录记录已停止或替换的 Task2 设计与实验。历史文件和 Git 提交保留用于追溯，不得将旧单 U 定义、旧逆 FedAvg、旧轨迹或旧执行 Prompt 用于当前实验。

## 当前唯一有效设计（2026-12-07 起）

- 研究设计：docs/experiments/E11_TASK2_U12_AB_DESIGN.md
- 数学定义：docs/experiments/E11_TASK2_U12_AB_MATH.md
- Agent Prompt：docs/experiments/prompts/E11_TASK2_U12_AB_AGENT_PROMPT.md
- 启动准备状态：reports/e11_task2_u12_ab_20261207/READINESS_STATUS.md
- 配置：configs/e11/task2_u12_ab.yaml（execution.enabled: false）
- 决策记录：reports/e11_task2_u12_ab_20261207/DESIGN_DECISION.md
- 设计分支：design/e11-task2-u12-ab-20261207（PR #2，Draft）
- 实现与预检分支：experiment/e11-task2-u12-ab-prepare-20261207

当前方案：U1、U2 均由常规 LocalTrainer 真实训练，每个客户端均包含普通数据和反事实数据，数据划分互不重叠。U1+U2+N2…N9 构成 U12。A/B 从同一轮真实 U1/U2 因子构造，满足 P_A+P_B=P_U1+P_U2、Q_A+Q_B=Q_U1+Q_U2。U12 与 AB 使用相同 N2…N9、相同十客户端数量和等权 0.1。七分支为 00/U1/U2/U12/A/B/AB。

数据预算：60 个完整配对在 U1/U2 之间分层均衡分配，各 30 个；每个连续六轮区间内各获得三个。每轮一个目标客户端消费 18 条普通记录和 2 条完整配对记录，另一个目标客户端消费 20 条普通记录。U1/U2 各使用 Task1 pool_ids 中 120 条普通记录；P0 必须确认至少有 240 条可用记录，并验证全部客户端数据互不重叠。

新方案已修订设计、数学定义和配置；代码、数据 manifest、真实张量复算和 CPU 测试尚未完成。当前启动状态为 NOT READY。正式 GPU 训练等待用户单独批准。

## 已归档：旧单 U 连续 A/B 方案（2026-12-02）

- docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
- docs/experiments/E11_TASK2_CONTINUOUS_AB_MATH.md
- docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md
- configs/e11/task2_continuous_ab.yaml
- src/e11/task2_continuous_ab/
- scripts/run_e11_task2_continuous_ab.sh
- reports/e11_task2_continuous_ab_20261202/

旧方案的核心定义为每轮训练单个 U_for_D，再构造 A/B。该方案已被 U1/U2 联合参照设计替换。旧文件保留历史结论和代码，不得作为当前执行入口。

## 已归档：2026-12-04 单 U 几何预检

- docs/experiments/E11_TASK2_SPLIT_FEASIBILITY_20261204.md
- docs/experiments/E11_TASK2_UPDATE_GEOMETRY_20261204.md
- reports/e11_task2_split_feasibility_20261204/
- reports/e11_task2_update_geometry_20261204/

该组结果使用旧单 U 及当轮正常客户端作为输入。其 r58/r59/r60 可行性证书不能直接外推到 U1/U2 联合参照。新方案必须使用真实 U1/U2 因子重新计算。

## 已终止：r60 单轮 A/B 拆分（NO-GO，2026-12-01/02）

- docs/experiments/E11_TASK2_R60_AB_SPLIT.md
- docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md
- configs/e11/task2_r60_ab.yaml
- src/e11/task2_r60_ab/
- reports/e11_task2_r60_ab_20261201/

终止原因：旧实验的共同起点 G 已包含 U 训练影响，未通过干净基线门。r60 检查点本身仍保留为历史 U 行为参照，不作为新 U1/U2 训练起点。

## 已停止的设计与配置（P1/V2/V3）

- docs/experiments/E11_TASK2_DESIGN.md
- docs/experiments/E11_TASK2_AGENT_EXECUTION.md
- docs/experiments/E11_TASK2_CORE_EXPERIMENT_PLAN.md
- docs/experiments/E11_TASK2_V3_MATH_AND_COMPARABILITY_SPEC.md
- docs/experiments/E11_TASK2_V3_EXECUTION_PLAN.md
- docs/experiments/prompts/E11_TASK2_V3_LOCAL_AGENT_PROMPTS.md
- configs/e11/task2.yaml、task2_run.yaml、task2_core.yaml、task2_core_v3.yaml
- src/e11/task2_protocol/ 与 src/e11/task2_core*.py

以上文件仅供历史追溯。其中历史训练身份配置必须保持不变。

## 仍然有效的历史报告（只读证据）

- reports/e11_task2_protocol/task2_protocol_20261127/
- reports/e11_task2_mechanism/p1_20261128/
- reports/e11_task2_dose/dose_20261129/
- reports/e11_task2_dose/ed3b_run_20261201/
- reports/e11_task2_dose/ed3b_lockedset_delta_20261201/
- reports/e11_task2_dose/ed3b_feature_analysis_20261201/
- reports/e11_task2_recovery_20261202/

## 保留规则

1. P1、E-D2、E-D3、E-D3b 的历史报告、冻结配对与可复算数据继续保留，不修改。
2. 不修改历史训练身份涉及的配置、代码、上传、检查点和哈希链。
3. r60 代码与报告作为历史证据保留，不再维护。
4. 新方案使用独立配置、独立代码目录、独立运行目录和独立报告。
5. 正式 GPU 训练必须等待用户单独批准。
