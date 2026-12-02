# E11 Task2 历史文件归档索引

本目录记录已停止的 Task2 设计与实验。历史文件和 Git 提交保留用于追溯，不得将其中旧 U 定义、旧逆 FedAvg、旧轨迹、单轮 r60 方案或旧执行 Prompt 用于当前实验。

## 当前唯一有效设计（2026-12-02 起）

- 研究设计：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
- Agent Prompt：docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md
- 恢复核验报告：reports/e11_task2_recovery_20261202/
- 活跃分支：experiment/e11-task2-roundwise-ab-20261202

当前冻结规则：每轮从本分支当前全局模型训练完整 U_for_D，构造 A/B，定义为有效矩阵更新 ΔW_A+ΔW_B=ΔW_U；10 上传 A，01 上传 B，11 上传 A+B，N1…N9 正常客户端每轮从本分支当前全局模型独立训练。下一轮从聚合后的本分支全局模型继续。11 分支共 11 个上传客户端，使用真实等权 FedAvg。00_11 正常对照延后至核心效果验证后。

## 已终止：r60 单轮 A/B 拆分（NO-GO，2026-12-01/02）

- docs/experiments/E11_TASK2_R60_AB_SPLIT.md（顶部已加失效说明）
- docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md（顶部已加失效说明）
- configs/e11/task2_r60_ab.yaml
- src/e11/task2_r60_ab/（历史单轮代码；仅 evaluation/detection/哈希核验函数可只读复用）
- scripts/run_e11_task2_r60_ab.sh、scripts/e11_task2_r60_ab_tensorboard.sh、requirements/e11_task2_r60_ab.txt
- reports/e11_task2_r60_ab_20261201/（G 门失败证据、r31–58 U 轨迹筛选）

终止原因：共同起点 G = traj_U_ed3/global_059 已含 59 轮 U 训练影响（dev 华宇放行 0.539 / margin +0.105；test 0.719 / +0.204 / 正常品 0.766），干净基线门失败。设计错误根源：以 U 轨迹检查点作"干净起点"，且把单轮影子对照误当多轮研究。

## 已停止的设计与配置（P1/V2/V3）

- docs/experiments/E11_TASK2_DESIGN.md（§3.1 两层结构与 §3–§5 公式仍有效，已提取到当前设计）
- docs/experiments/E11_TASK2_AGENT_EXECUTION.md
- docs/experiments/E11_TASK2_CORE_EXPERIMENT_PLAN.md（§8 S-A/S-B 持续轨迹规则仍有效）
- docs/experiments/E11_TASK2_V3_MATH_AND_COMPARABILITY_SPEC.md（§4 拆分公式、§6 交互项、§8 持续轨迹规则仍有效）
- docs/experiments/E11_TASK2_V3_EXECUTION_PLAN.md
- docs/experiments/E11_TASK2_FORMULA_CODE_MAP.md（公式→代码映射仍有效）
- docs/experiments/E11_TASK2_REUSE_AUDIT_20261126.md（"直接复用 T_r 作 U"已废止）
- docs/experiments/prompts/E11_TASK2_V3_LOCAL_AGENT_PROMPTS.md
- configs/e11/task2.yaml、task2_run.yaml、task2_core.yaml、task2_core_v3.yaml

以上内容与当前实验条件存在差异，不能作为当前实验的执行入口。其中 configs/e11/task2.yaml 与 task2_run.yaml 同时是 P1/E-D3/E-D3b 的训练身份文件，必须保持不变。

## 仍然有效的历史报告（只读证据）

- reports/e11_task2_protocol/task2_protocol_20261127/（P0 审计、P1 验收、U 影响分析）
- reports/e11_task2_mechanism/p1_20261128/（P1 机制分析、剂量设计）
- reports/e11_task2_dose/dose_20261129/（E-D2/E-D3 结果、冻结配对数据）
- reports/e11_task2_dose/ed3b_run_20261201/（E-D3b 结果、gate 稳定性）
- reports/e11_task2_dose/ed3b_lockedset_delta_20261201/、ed3b_feature_analysis_20261201/

## 保留规则

1. P1、E-D2、E-D3、E-D3b 的历史报告、冻结配对与可复算数据继续保留，不修改。
2. 不修改 P1/E-D3/E-D3b 训练身份涉及的配置、代码、上传、检查点和哈希链。
3. r60 实验代码与报告作为 NO-GO 历史证据保留，不再维护。
4. 当前实验使用独立新包（src/e11/task2_continuous_ab/，待实现）、独立配置、独立运行目录。
