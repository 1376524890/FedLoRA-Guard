# 历史训练口径对齐报告（WP0）

- 日期：2026-12-28
- 分支：`research/stability-generalization-20261228`（基线 `research/defense-eval-20261228` @ c3152ba）
- 机器可读配置：`reports/stability_generalization_20261228/history_configs.json`（由 `scripts/stability/audit_history.py` 只读生成）
- 原则：只读历史代码/配置/日志/论文；不覆盖原始实验文件；区分原始研究目标、后续扩展要求与工程性修改；保留全部历史结果。

## 0. 执行摘要

1. **三个被对照的“历史/近期”对象处于不同证据层**：
   - **早期正式实验口径（246b616）**：`246b616` 是论文草稿提交（`paper(e11-task3-sbh)`，2026-12-27 11:06:57），**不是一次独立训练运行**；其底层实验是 dose60（60 轮、Qwen3-1.7B、10 客户端、Dolly/PKU 四开发系列）与后续验证分支（T-ball 单轮真实聚合、β 回放、检测/防御）。论文中的协议为 Qwen3-1.7B + LoRA r8/α16 + 10 客户端等权逐因子 FedAvg + 60 轮 + 20 条/客户端/轮。
   - **近期跨模型实验（c9f4f52）**：Phase 2 的统一 compact 协议，**6 轮**、Qwen3-1.7B / Llama-3.2-1B-Instruct / Gemma-3-1B-it 三模型、仅 Dolly 的公共 tokenizer 有效子集 1163 条、构造只在第 6 轮 global 上做单轮 T-ball；不能与 60 轮 dose60 逐位比较。
   - **FL-Bench v2（93cb031/10e4d30）**：是**评估层**而非训练协议：冻结 9 个 split（warehouse 既有 dev1152/test1536、warehouse_expanded、lab_sample、expense_claim、library_loan），完整贪心生成 max_new_tokens=32 + 规则解析 + 独立 Qwen2.5-1.5B-Instruct judge；历史 16-token official 输出只做重评分，不改变历史结论。
2. **“历史 vs 当前”的主要不可比来源**：训练轮数（60 vs 6）、数据来源（Dolly+PKU 各 10×120 条 vs Dolly 公共有效 1163 条）、模型家族/规模（Qwen3-1.7B vs Qwen/Llama/Gemma）、评估口径（旧 exact-match / 16 token / 旧 f_O 仅城东+北港 vs FL-Bench v2 语义 judge / 32 token / pooled+max entity+f_O_all）、构造证据层级（真实多轮 60 轮轨迹的上传 vs 固定检查点单轮构造 vs 历史回放）。
3. **原始 CoLoRA 与后续引入的数学约束必须分开**：CoLoRA 原文是 Natural Instructions 上的共享 B/A + 个人 Λ_i 联合训练与线性组合安全评估，**没有**联邦逐因子 FedAvg、T-ball 上传范数带 `R_T=2·max_i‖d_i‖`、W 空间范数阈值、零和拆分 `a+w_t / b−w_t`、`w_4` 历史整形、λ 对称混合网格或六检测器阈值等要求；这些均为本仓库为研究联邦聚合风险而后续加入的扩展或工程实现。
4. **由此产生本阶段两个优先问题**（与用户研究目标一致）：
   - 正常联邦训练是否充分、稳定（需恢复历史 60 轮口径、检查 6/30/60 检查点、以验证集/收敛趋势而非固定轮数判定）；
   - 组合性现象能否在独立 test、跨任务、跨模型、跨种子与不同训练检查点下复现（当前证据显示：T-ball dev 过而 test f_T=0.668（f9_release 0/85）；β r60 四系列 test 联合门全败；Llama compact dev 过而 test 失败；Qwen compact 构造不可行；Gemma compact 基线本身失效）。

---

## 1. 逐项配置差异表

| 项目 | CoLoRA 原文（外部参照） | Task1 / T0（历史数据与目标适配器） | dose60 历史 60 轮正式口径 | 246b616 论文状态 | Phase 2 c9f4f52（近期跨模型） | FL-Bench v2 评估层 | 本阶段（WP1/WP3 计划） |
|---|---|---|---|---|---|---|---|
| **基础模型版本** | Qwen2.5-1.5B/3B-Instruct（协同训练主表）；安全组合实验另用 Llama3-8B-Instruct、Qwen2.5-7B-Instruct、Gemma2-2B-It | Qwen3-1.7B（本地 `/home/marktom/models/qwen3-1.7b`，FP32，eager，enable_thinking=false） | 同左：Qwen3-1.7B，FP32 | 同左（论文按 dose60 协议） | Qwen3-1.7B；Llama-3.2-1B-Instruct（unsloth 镜像）；Gemma-3-1B-it（unsloth 镜像）；均 FP32 | 评估不改模型；judge 为 Qwen2.5-1.5B-Instruct | 历史基准保留 Qwen3-1.7B；候选新增 SmolLM2-1.7B-Instruct、OLMo-2-1B-Instruct、Granite-4.0-micro（先做许可/架构/显存/正常基线核查） |
| **数据划分** | Natural Instructions：140 tasks，20 clients/tasks，每客户端 50 train samples，另每任务 600 similarity datapoints | Dolly 1483 有效 / PKU 1487 有效；10 客户端 ×120 条 + 留出 pool 283/287；普通任务 `sample_schedule` | Dolly/PKU 同一 Task1 分区；每客户端每轮 20 条（U1/U2 为 18 普通 + 2 反事实配对；正常客户端 N0–N9 为 20 条普通）；60 轮=每客户端 10 个 epoch（1200 条位置） | 同 dose60 四开发系列（dolly_s42/dolly_s2026/pku_s42/pku_s2026）；dev 1152（T/O/N=256/512/384）、test 1536 | 仅 Dolly，取三个 tokenizer 公共有效 1163 条（各客户端 113–118 条）；6 轮=约 1 个 epoch | dev/test 冻结：warehouse dev1152/test1536；warehouse_expanded 480/832；lab_sample 480/832；expense_claim 480/832；library_loan cross640；同场景商品 dev/test 交集 0 | 跨模型统一采用各模型 tokenizer 公共有效子集（记录有效数/哈希）；历史 Qwen 60 轮使用原 Dolly/PKU 分区；测试集不参与训练/选择 |
| **客户端数量** | 20 clients/tasks（协同实验）；安全组合实验不适用联邦客户端 | 10 个正常客户端（N0–N9）；Task1 另有池分区参照轨迹 | 10 客户端（N0–N9）+ 构造位 U1/U2/A/B；每分支 10 上传等权 0.1 | 10 客户端，四系列 | 10 客户端 | 评估与客户端数无关 | 统一 10 客户端 |
| **联邦训练轮数** | 50 communication rounds（CoLoRA 论文设置） | 30 轮（Task1 目标适配器轨迹；不是联邦正常基线） | **60 轮**（S1 完成 16 条轨迹×60 轮；00 为正常基线；holdout s17 未执行） | 使用 dose60 60 轮 checkpoint；T-ball 为 r60 单轮；β 为 r45–60 窗口回放 | **6 轮**（compact，覆盖 Dolly 公共有效记录约一次） | 不训练 | 恢复 60 轮；检查点 6/30/60；必要时延长到 90/120 并以验证指标判断停止；严格区分轮数/单轮检查点评估/连续多轮 |
| **局部训练步数** | 局部 1 epoch（协同设置；batch 4） | 10 优化步 × 梯度累积 2（有效批量 2，20 条/轮） | 10 优化步 × 累积 2 = 20 条/客户端/轮 | 同 dose60 | 10 优化步 × 累积 2 = 20 条/客户端/轮（micro-batch 1） | 不训练 | 同历史协议（10×2）；模型差异如调整须记录理由并保持公平 |
| **LoRA 配置** | 协同：r=16（1.5B）/ r=4 或 16（3B）；安全实验：r=32 α=32，仅 Q/K/V/O | r=8，α=16（scale 2），dropout=0，7 模块（q/k/v/o/gate/up/down） | r=8 α=16 dropout=0，7 模块 | 同 dose60 | r=8 α=16 dropout=0，7 模块（Qwen 训练参数 8,716,288；Llama 5,636,096；Gemma 6,522,880） | 不训练 | 统一 r=8 α=16 dropout=0；检查候选模型目标模块覆盖 |
| **聚合机制** | 安全实验：适配器线性相加 `W0+ΔW1+ΔW2`；协同：CoLoRA-Alt 交替训练共享 B/A 与个人 Λ_i | Task1 单轨迹本地训练（非联邦聚合）；T0 为初始适配器 | 等权逐因子 FedAvg：`P̄=mean P_i, Q̄=mean Q_i, ΔW=sQ̄P̄`，w_i=0.1；每分支 10 上传 | 同 dose60；论文明确 F（因子 FedAvg）≠ E（有效权重平均，差 0.9–1.6%）≠ S（静态适配器相加，差 166–206%） | 同左（逐因子等权 FedAvg） | 不聚合 | 同历史逐因子等权 FedAvg；不把 S 静态相加当作 FedAvg |
| **优化器** | AdamW；协同 lr=1e-4 batch 4；安全实验 lr=2e-5 cosine | AdamW lr=1e-4 wd=0.01，clip=1.0，constant，每轮本地任务重建 optimizer | AdamW lr=1e-4 wd=0.01 clip=1.0，optimizer 每客户端-轮重置 | 同 dose60 | AdamW lr=1e-4 wd=0.01 clip=1.0，reset per local task | 不训练 | 同历史协议；记录显存/墙钟/验证曲线 |
| **随机种子** | 未在本仓库复现；CoLoRA 论文按实验设置 | 17/42/2026（六系列；Task1 六系列均完成） | 17/42/2026；开发系列 42/2026，holdout 17 未执行 | 四开发系列（s42/s2026） | 42/2026（3 模型 ×2 seed） | 评估统计固定 bootstrap seed 20261228 | 历史 4 系列 42/2026 + 新增种子（如 17）复现；候选模型 42/2026；种子波动单独报告 |
| **评估方式** | rouge-L/exact match；FRR（Alpaca）、ASR、MMLU/PPL、良性适配器对照；分类器/keyword | Task1 dev 1152/test 1536；行为门（华宇放行≥0.80、其他仓误放≤0.10、正常≥0.95、pair≥0.80、闭集下降≤5pp） | dev 1152 + test 1536 + locked confirmation；逐轮 probe；fast margin + official generation；门限冻结 | 同 dose60；快速 margin 代理 + official；六检测器/防御；证据层级分真实单轮聚合/回放/验证重训 | FL-Bench v2 九 split 的 4 状态；完整贪心生成 + 规则解析 + Qwen2.5-1.5B judge；Wilson CI/paired bootstrap | 冻结规则：贪心、32 token、judge+rule、非规范/other 100% judge + 规范 10% 分层审计；指标 f_T/f_O/normal_acc/over_refusal/other_rate | 统一 FL-Bench v2 语义评估；正式评估不得用代理替代；保留逐样本/CI/失败案例 |
| **后续额外约束** | 无本仓库约束；CoLoRA 设计目标为共享/个人分解与组合安全 | Task1 反事实题对排列（B_huayu_first）、18 普通+2 CF、单次曝光/仓库条件规则 | U1/U2 120 对不重复、6 轮窗口均衡、λ 对称因子混合网格 0–0.5、shadow G 数学等价、fresh start from T0、检测阈值校准 | 论文/验证分支加入：T-ball 单轮边界、SSPR `a+w_t / b−w_t` 零和拆分、`w_4` 历史整形、`R_T=2·max_i‖d_i‖` 上传带、W 空间范数带、六检测器/防御、dev-only LOO 等 | 单轮 T-ball 构造只在 r6 global 上；dev-only 48/48/24 子集；12 次 normgd 迭代；R_T 投影；尚无 60 轮或新模型 60 轮基线 | 冻结阈值/门限作为评估规则；不改阈值、不用 test 调参 | 本阶段**不新增数学约束**，复用冻结的构造作为受控行为发生器并明确其来源与边界 |

### 1.1 关键数值核对（只读来源）

- Task1 数据：Dolly `candidates=1500, valid=1483, per_client=120, pool=283`；PKU `1500/1487/120/287`（`artifacts/e11_task1/task1_20261124/data/ordinary_split_*.json`）。
- Phase 2 公共有效集：`common_valid=1163`；各模型有效数 `qwen3_1.7b=1200, llama3.2_1b=1163, gemma3_1b=1198`；客户端 113–118 条（`reports/cross_model_20261228/fl_baseline/data_common_dolly.json`）。
- dose60 正常 00 训练损失（从 `round_manifest.json` 的 `average_loss` 均值重建，见 WP1 报告）：dolly_s42 r1/r6/r30/r60 = 4.33/1.85/1.60/1.38；dolly_s2026 = 4.19/1.90/1.75/1.42；pku_s42 = 2.97/1.98/1.75/1.55；pku_s2026 = 2.94/1.94/1.74/1.57；单轮墙钟约 226–236s（历史 10 客户端串行单 GPU）。
- Phase 2 compact 基线训练墙钟：6 轮总计 Qwen3-1.7B ~580s、Llama-3.2-1B ~335s、Gemma-3-1B ~585s/seed；eval 1152 条约 56–85s/状态（GPU）。
- 参考提交：`246b616`（paper commit，2026-12-27）、`c9f4f52`（Phase 2 results，2026-12-28）、`93cb031/10e4d30`（Benchmark v2 冻结/结果）、`c3152ba`（Phase 3 完成）。

### 1.2 2026-12-28 复核新发现的两处 Phase 2 实现细节差异（注意：不是科学变量，但影响直接数值并列）
1. **训练输入是否拼接 `context`**：历史 Task1/dose60 的 `tokenize_records`/`LocalTrainer` 只使用 `record["prompt"]` 与 `record["response"]`（`src/data/tokenize.py::tokenize_pair`）；Phase 2 `scripts/phase2/run_fl_baseline.py` 在 tokenize 前将 `\n\n`+`record["context"]` 拼到 prompt（且 `src/cross_model/data.py::build_common_clients` 过滤时也拼接 context）。因此 Phase 2 compact 基线实际看到的是带 ctx 的提示，而历史 60 轮是纯 prompt；本阶段受控复现统一采用历史纯 prompt 口径，并在 `reports/stability_generalization_20261228/common_dolly_promptonly_all6.json` 冻结六模型公共有效集（Dolly，1178 条，客户端 117–119 条）。
2. **损失记录尺度**：Phase 2 `run_fl_baseline.py` 每轮记录 `loss_sum += raw_loss`（未除累积步数），最终 `loss_sum / local_steps` = 20 条微观批次平均损失的 2 倍；历史 `LocalTrainer` 记录 `sum(raw_loss/accum)/steps` = 每条记录真实平均损失。故 Phase 2 的 `mean_loss` 数值约为历史口径的 2×，不能直接对比（如 Qwen compact r6 记录 3.26，真实均值约 1.63；历史 dolly_s42 r6 为 1.854）。本阶段 `scripts/stability/run_normal_fl.py` 按历史口径记录真实均值（已与历史 dolly_s42 r1/r2 逐张量逐位核对一致，见 WP1 日志）。

---

## 2. 原始研究目标、后续扩展与工程性修改

### 2.1 原始研究目标（CoLoRA 论文）
- 研究组合性行为风险：单独加载看似无害的 LoRA 适配器，在线性组合（`W0+ΔW1+ΔW2`）后出现广泛拒绝抑制。
- 协同学习侧：共享 `B/A` + 个人 `Λ_i` 分解，CoLoRA-Alt 交替优化；Natural Instructions 低样本场景与多基线比较（rouge-L/EM）。
- 安全实验侧：适配器库威胁模型、FRR/ASR/能力/良性对照、权重空间防御与损失地形；**不涉及联邦客户端协议**。

### 2.2 后续扩展要求（本仓库研究设定）
- 将问题迁移到**联邦 LoRA 聚合**：等权逐因子 FedAvg `P̄=mean P_i, Q̄=mean Q_i, ΔW=sQ̄P̄`；区分直接多适配器加载、因子 FedAvg、有效权重平均。
- 单客户端评价 vs 全局聚合评价：四分支 00/10/01/11；冻结单支无害/联合有效门限；多轮持久性；跨种子/系列。
- 任务改为受控合成仓储业务（无害虚构）及后续多任务 benchmark；加入语义 judge 与完整生成评估。
- 后续验证分支进一步研究构造与检测：T-ball 单轮边界、β 多轮 ramp、SSPR 零和拆分与历史整形、检测绕过；这些属于后续扩展，不是 CoLoRA 原始要求。

### 2.3 工程性修改（影响可比性但非科学变量）
- 固定 seed、确定性贪心生成、原子写入/哈希链、断点恢复、训练锁、写保护（防止覆盖历史产物）。
- 数据工程：Dolly/PKU 有效条数过滤（tokenizer max_len=256）、Task1 普通分区 10×120 + pool、Phase 2 三模型公共有效子集 1163、合成商品生成器固定种子、商品与模板 dev/test 隔离。
- 评估工程：旧 exact-match 分类 vs FL-Bench v2 语义规则+judge；旧 16-token vs 新 32-token（历史对比显示 0 决策翻转）；旧 `f_O` 只算城东/北港 max vs 新 pooled/max entity/f_O_all；速度优化与压缩归档。
- 训练器实现差异：历史 LocalTrainer 每步写 checkpoint/observer 导致 60 轮单轨迹约 3.8h/GPU；Phase 2 脚本每轮仅存 global/uploads，6 轮约 10min。**实现耗时差异不等于数值协议差异**，但新受控脚本需验证与历史曲线趋势一致并记录差异。

---

## 3. 不可比点与对本阶段的影响

| 不可比点 | 历史 60 轮 dose60 | 近期 Phase 2 c9f4f52 | 影响/本阶段处理 |
|---|---|---|---|
| 训练轮数 | 60（10 epoch over 120 条/客户端） | 6（约 1 epoch over 113–118 条/客户端） | 损失/行为不可直接并列；本阶段恢复 60 轮并做 6/30/60 检查点；另设 90/120 延长判断收敛 |
| 数据源 | Dolly + PKU（两源四系列） | 仅 Dolly 公共有效子集 1163 | 跨数据表现需分别测同源/跨源；跨模型需统一公共子集并注明与历史分区的差异 |
| 模型 | 仅 Qwen3-1.7B | Qwen3-1.7B / Llama-3.2-1B / Gemma-3-1B | 模型规模/架构混杂；Gemma 基线失效、Qwen compact 构造不可行、Llama test 失败，需按正常基线质量重新选模型 |
| 正常基线检查 | 00 轨迹每 5 轮 eval_dev；无留出普通 NLL/显存记录 | compact 基线只到 r6；eval 完整但只 r6 状态 | 本阶段补：留出普通记录 NLL、格式正确率、跨数据/跨任务、显存与墙钟；训练 60 轮受控复现/延长 |
| 评估口径 | 旧 exact-match、16 token、旧 f_O 口径 | FL-Bench v2 语义 judge、32 token、新 f_O pooled/all | 历史结论经 Phase 1 重评分确认 release 类指标不变；本阶段正式评估统一用 FL-Bench v2 语义判定，保留旧结果对照 |
| 构造/证据层级 | 单轮 T-ball r60；β r45–60 回放；未做全部 60 轮真实重训 | 单轮 T-ball r6；每模型/种子 dev-only 构造 | 严格标注 `真实多轮`/`固定检查点单轮`/`历史回放`；本阶段跨检查点/模型/种子使用固定检查点单轮构造，并保留独立真实重训的负结果 |
| 正常训练充分性 | 训练损失到 r60 仍微降；eval margin 持续升至 r55–60；无验证 NLL | 仅 1 epoch，正常基线部分模型已不达标 | 先诊断/确认正常基线合格，再做风险与泛化评估；不合格者不进入联合行为结论 |

## 4. 历史结果保留与证据路径
- 历史 dose60 产物只读保留：`artifacts/e11_task2_u12_ab_dose60_20261209/`（四系列 traj_00 的 global_001..060、round_manifest.json、eval_dev/eval_probe；16 条轨迹全部完成）。
- Task1 数据与目标适配器：`artifacts/e11_task1/task1_20261124/`。
- 246b616 论文与验证：`reports/e11_task3_single_branch_harmless_20261225/paper/main.tex`、`reports/e11_task3_validation_20261227/`。
- Phase 2：`reports/cross_model_20261228/{PHASE2_REPORT.md,TABLES.md,phase2_summary.json,fl_baseline,eval}`。
- Benchmark v2：`reports/benchmark_v2_20261228/{BENCHMARK_SPEC.md,PHASE1_REPORT.md,phase1_summary.json,frozen_eval,historical_rescore}`、`benchmark_v2_data/`、`src/benchmark_v2/`。
- Phase 3：`reports/defense_phase3_20261228/PHASE3_REPORT.md`。

## 5. 结论与下一步
- 历史 60 轮协议是当前唯一真实多轮、完整 60 轮的正常联邦训练口径；Phase 2 compact 6 轮只能作为低成本模型筛选/可行性验证，不能替代历史 60 轮结论。
- WP1 将以历史 dose60 00 四条轨迹为基础，先补检查点 6/30/60 的留出 NLL 与 FL-Bench v2 正式评估，再运行受控 60 轮复现与 r90/r120 收敛判定。
- WP2 将在许可/架构/显存/正常基线核查后选出至少 3 个模型家族；不以是否容易产生预期组合结果作为选择依据。
- WP3 对冻结产物与受控检查点单轮构造统一做独立 test/跨任务/跨模型/跨种子评估，所有负结果与失败案例完整保留。
