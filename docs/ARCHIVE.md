# FedLoRA-Guard 版本归档

## 当前新实验：U1/U2 各 60 次配对曝光（2026-12-09）

当前实验分支：\`experiment/e11-task2-u12-ab-dose60-20261209\`，基于旧实现提交 \`0590241\` 建立。该分支拥有独立设计文档、数学定义、配置、运行配置、数据源 schema、批准模板和 Agent Prompt。

- 研究设计：\`docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md\`
- 数学定义：\`docs/experiments/E11_TASK2_U12_AB_DOSE60_MATH.md\`
- 本地 Agent Prompt：\`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_AGENT_PROMPT.md\`
- 设计配置：\`configs/e11/task2_u12_ab_dose60.yaml\`
- 运行配置：\`configs/e11/task2_u12_ab_dose60_run.yaml\`
- 数据源 schema：\`reports/e11_task2_u12_ab_dose60_20261209/PAIR_SOURCE_SCHEMA.json\`
- 准备状态：\`reports/e11_task2_u12_ab_dose60_20261209/READINESS_STATUS.md\`
- 实现与预检说明：\`docs/experiments/E11_TASK2_U12_AB_DOSE60_IMPLEMENTATION.md\`
- 无人值守执行指令（2026-12-09，原文归档）：\`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_UNATTENDED_EXECUTION_PROMPT.md\`
- 实现包与入口：\`src/e11/task2_u12_ab_dose60/\`、\`scripts/run_e11_task2_u12_ab_dose60.sh\`
- 数据来源（2026-12-09 用户批准合成商品，\`synthetic_generated\`）：\`reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json\`、\`data/experiment_inputs/e11_task2_u12_ab_dose60/\`、\`reports/e11_task2_u12_ab_dose60_20261209/DATA_GENERATION_REPORT.md\`
- 数据授权指令（原文归档）：\`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_SYNTHETIC_DATA_AUTHORIZATION_PROMPT.md\`

### 新训练剂量

60 轮内，U1、U2 每轮各消费一个完整反事实配对。每个客户端每轮 18 条普通记录 + 2 条配对记录，保持 20 条记录和 10 次优化更新不变。

- U1：60 个唯一配对、120 条反事实记录、1080 条普通记录。
- U2：60 个唯一配对、120 条反事实记录、1080 条普通记录。
- 合计：120 个唯一配对、240 条反事实记录、2160 条普通记录。
- 每个连续六轮区间，U1/U2 各获得六个配对。

### 旧实验隔离

旧 30/30 方案保留在：

- 分支：\`experiment/e11-task2-u12-ab-prepare-20261207\`
- 提交：\`0590241\`
- PR #3：保持 Draft。

旧方案的 U12 检查点、上传张量、30/30 配对 manifest、逐轮消费 manifest、评价结果和 Stage 1 产物均不得作为新 dose60 实验输入。新实验从对应系列 Task1 T0 开始，并使用全新配对商品、全新普通数据划分、全新 run_id、manifest 和输出目录。

### 当前阻塞

现有 spare defective 候选池共 54 个商品，E-D3 使用 30 个，E-D3b 使用剩余 24 个，剩余 0 个。Task1 的 30 个原始配对商品也属于历史训练数据。新实验要求 120 个全新唯一商品配对，目前尚无经过审计的新数据源。

当前状态：**BLOCKED_NEW_PAIR_SOURCE_AND_CODE_IMPLEMENTATION**。

GPU 训练开关保持 false；本次用户决定仅授权设计和仓库准备，不构成正式 GPU 训练批准。

## 旧 30/30 U1/U2 设计（历史对照）

旧设计和实现仍保留在原分支与 PR #3，不覆盖、不合并到 dose60 分支。旧方案每六轮区间 U1/U2 各获得三个配对，且每轮只有一个目标客户端消费配对。新 dose60 方案每轮两个客户端都消费一个配对，不能复用旧配对归属和逐轮消费 manifest。

## 历史 Task2 方案和代码

以下内容已退出当前执行路线，保留用于追溯和复算：

- docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md（旧单 U→A/B 逐轮设计）
- docs/experiments/E11_TASK2_CONTINUOUS_AB_MATH.md（旧单 U 有效矩阵拆分证明）
- docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md（旧执行 Prompt）
- configs/e11/task2_continuous_ab.yaml（execution.enabled=false，历史配置）
- src/e11/task2_continuous_ab/（历史实现）
- scripts/run_e11_task2_continuous_ab.sh（历史入口，不得用于新方案）
- docs/experiments/E11_TASK2_SPLIT_FEASIBILITY_20261204.md（旧单 U 几何可行性实验）
- docs/experiments/E11_TASK2_UPDATE_GEOMETRY_20261204.md（旧单 U 更新几何分析）

旧单 U 方案中的有效矩阵等式、各向同性投影族、旧 u 网格、旧尺度带和旧多轮可行性结论均不作为新 U1/U2 方案的构造定义或可行性证明。新方案必须用真实 U1/U2 张量重新验证。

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
| r60 单轮 A/B | 已终止（NO-GO） | docs/experiments/E11_TASK2_R60_AB_SPLIT.md · reports/e11_task2_r60_ab_20261201/ |
| 历史轨迹恢复核验 | 已完成 | reports/e11_task2_recovery_20261202/ |
| 旧单 U 连续 A/B 准备 | 已归档 | reports/e11_task2_continuous_ab_20261202/ |
| 旧单 U 几何预检 | 已完成并归档 | reports/e11_task2_split_feasibility_20261204/ · reports/e11_task2_update_geometry_20261204/ |
| 新 U1/U2 设计 | 已建立，待实现 | docs/experiments/E11_TASK2_U12_AB_DESIGN.md |

## 其他历史 Task2 文件

以下文件保留历史研究记录，不得作为当前实验入口：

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
- configs/e11/task2_r60_ab.yaml、src/e11/task2_r60_ab/（历史单轮代码）
- 旧拆分公式 task2_protocol.algebra.D_factors / construct_ab / ab_sum_identity_error / compare_aggregates

## 历史证据保留规则

1. Task1、E10、P1、E-D2、E-D3、E-D3b 的历史报告、冻结数据、检查点和哈希链继续保留，不修改。
2. 不修改历史训练身份涉及的配置、代码、上传、检查点和哈希链。
3. r60 检查点及其原始哈希保留为历史 U 行为参照；新 U1/U2 训练从对应系列 T0 开始。
4. 2026-12-04 单 U 几何证书只描述旧单 U 输入，不能直接外推到新 U1/U2 联合参照。
5. 旧单 U 连续 A/B 代码和配置仅供历史复现，不得作为新 Task2 入口。
6. 新方案使用独立配置、独立代码目录、独立产物目录和独立哈希链。
7. 正式 GPU 训练必须等待用户单独批准。

## 研究与代码快照

| 快照或分支 | 用途 |
|---|---|
| f8f5c34 | 阶段 1 工程基准 |
| 246dd08 | E10 完成并合入 main 的基准 |
| 23bc0d0 | E-D3b 特征分析完成后的 E11 Task2 分支基线 |
| experiment/e11-task2-20261127 | 旧 Task2 工作分支，已归档 |
| experiment/e11-task2-v3-baseline-preserving-20261126 | 旧 P1/V3 工作分支，已归档 |
| experiment/e11-task2-r60-ab-20261201 | r60 单轮实验分支，已 NO-GO（历史） |
| experiment/e11-task2-recovery-20261202 | 历史轨迹恢复核验分支 |
| experiment/e11-task2-roundwise-ab-20261202 | 旧单 U 连续 A/B 方案分支，已归档 |
| experiment/e11-task2-split-feasibility-20261204 | 旧单 U 几何可行性分支 |
| baseline/e11-task2-pre-u12-20261204 | 新 U1/U2 设计 PR 使用的冻结历史基线，与旧几何实验分支指向同一提交 |
| design/e11-task2-u12-ab-20261207 | 当前 U1/U2 设计分支，PR #2 保持 Draft |
| experiment/e11-task2-u12-ab-prepare-20261207 | U1/U2 实现与预检分支，从设计分支建立；完成后以 PR #3 返回设计分支 |
| experiment/e11-task2-u12-ab-dose60-20261209 | 新 U1/U2 各 60 次配对曝光实验；独立配置和产物目录；数据来源为用户批准的合成商品，GPU 冒烟与正式训练由用户 2026-12-09 授权后无人值守执行（进度见 `reports/e11_task2_u12_ab_dose60_20261209/OVERNIGHT_EXECUTION_REPORT.md`） |

## 新实验的证据使用规则

1. 保存真实 Git commit、配置哈希、源文件哈希、模型与 Tokenizer 哈希、数据划分、随机种子、上传 SHA256 和评价代码哈希。
2. 区分真实本地训练上传、数学构造上传和服务器聚合结果。
3. 所有聚合结果必须由仓库真实 FedAvg 复算。
4. 开发集只用于开发；测试集和锁定确认集不得参与参数选择。
5. 保留失败、停止、未运行和无效检测状态，不得将无效检测记录为漏检。
6. 训练原始产物存放在 artifacts，运行日志和 TensorBoard Event 存放在 logs，Git 只提交协议、配置、代码、测试和结果报告。
7. 清理 artifacts 前必须核验引用关系和备份。E-D3 r60 的 G、U、N1…N9、round manifest、state 和 chain 是历史源证据，不得删除。
