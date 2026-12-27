# 论文叙事与 CoLoRA 对齐稿（E11 Task3 检测绕过阶段）

> 状态：2026-12-26 定稿草稿；核心行为与六检测/防御结果已由真实实验验证并归档（见 `RESULTS_SUMMARY.md` 与 `optimization/key_results/archive/`）。本文用于形成论文叙事、方法视角和实验结构；未完成项在 §9 明确标注，不当作已验证结果。

## 0. Working title / positioning

**中文题目（工作稿）**：共享底物上的个人残差：联邦 LoRA 重组上传的行为可控性与检测规避

**English working title**: *Shared Substrate, Personal Residual: Behavior-Controlled LoRA Recombination and Detection Evasion in Federated Fine-Tuning*

**一句话定位**：CoLoRA 从“共享 `B/A` + 个人 `Λ_i`”出发提升数据稀缺下的协作微调效率；我们沿用同一共享-个人分解视角，但转向**安全评价**：在冻结的四分支行为门下研究重组上传的行为控制、检测规避与行为一致性，并给出检测器/聚合防御的系统核对。

**核心叙事弧线**：
1. 原始硬几何约束（R 约束 + 方向锥 + λ）下可行域为空（可行性审计 64/64 空）；
2. 修订行为口径后，先做**单轮可行性边界**：正常 F 上传三角约束 `‖10s+d0+d1‖≤2·M_max`，T-ball 在边界成立；
3. 再把位移摊到多轮：R3 缓升构造在真实 FedAvg 轨迹上在离散采样节点实现单支无害 + 联合窗口（非逐轮连续验证）；
4. 最后把上传写成「共享正常底物 + 个人零和残差」：per-round `w_t` 优化 + 早期轮历史整形，使六类冻结检测/防御在构造历史下 crafted 全清；
5. 与 CoLoRA 的共享/个人分解做概念与实验结构对齐，但不伪造跨数据集数值比较；明确 50 样本/客户端敏感性是下一步而不是已完成结果。

---

## 1. Abstract draft（中文）

联邦 LoRA 微调中，客户端上传由共享基与个人适配分量组成。CoLoRA 证明共享 `B/A` 加个人 `Λ_i` 的分解能在数据稀缺下提升协作效率；本文从安全视角提出对应的问题：当两个待评价客户端的上传由“共享正常底物 + 个人零和残差”重组时，能否同时满足单支无害/联合有效的冻结行为门、与独立参考行为一致、并在多轮中持续，同时规避冻结的标量检测器、图检测器与鲁棒聚合防御？我们在 Qwen3-1.7B、LoRA r=8、10 客户端等权 FedAvg 的四系列 dose60 检查点上，先证明原任务书 hard geometry 可行域为空，再在修订行为口径下给出单轮 T-ball 正常 F 上传边界解，以及 β K=45 多轮缓升构造。最终，per-round 零和拆分 `w_t` 与非冻结早期轮历史整形 `w4` 使四系列构造在冻结节点 5–45 的 Norm、Cosine、FoolsGold、CBDF、Multi-Krum(8/6)、Trimmed-Mean 上 crafted A/B 全部 0 标记/0 排除；full-dev 1152 行为窗口在 dolly_s42（r45–60）、dolly_s2026 β=1.0（r55–60）、pku_s42（r45–60）与 pku_s2026（r50–60）成立；pku_s2026 的 r45 full 为 0.7852 略低 0.80（screen 为 0.75）。我们同时报告正常客户端校准误报、未优化基线的可检性（T-ball Norm、K60 M* Cosine、无 w β 基线的 Krum/Cosine 告警）与 CoLoRA 50 样本设置的对齐边界。

**Keywords**: federated LoRA, recombination, single-branch harmless, detection evasion, CoLoRA, robust aggregation.

---

## 2. 与 CoLoRA 的方法视角对齐

### 2.1 CoLoRA 的关键工作与数据（外部参考，不改核心数据）
- 来源：Gagik Magakyan, Amirhossein Reisizadeh, Chanwoo Park, Pablo A. Parrilo, Asuman Ozdaglar (MIT LIDS), *Collaborative and Efficient Fine-tuning: Leveraging Task Similarity*, arXiv:2602.07218v2（2026-05-29）。
- 分解：共享 `B(d×r), A(r×d)` + 个人 `Λ_i`，`B_i A_i ≈ B Λ_i A`；CoLoRA-Alt 交替训练/平均共享因子与个人矩阵；理论分析异构线性回归。
- 数据与设置：Natural Instructions **140 tasks**；**每客户端/实验 50 条训练样本**；相似度计算协议额外 **600 条/任务**；**20 clients / 20 tasks** 大规模实验；Qwen2.5-1.5B-Instruct 与 3B；rank `r=16`（1.5B）/`4` 或 `16`（3B）；AdamW lr=1e-4, batch=4, 50 轮通信, local epoch=1；指标 rouge-L / exact match；对比 Local LoRA、FedDPA、RoLoRA、ALoRA、RAVAN。
- 数据/代码获取：论文文本可读；**未找到官方代码或数据发布 URL**（如后续检索到需在参考文献/附录更新）。

### 2.2 我们的对应视角：Shared-Substrate / Personal-Residual (SSPR)
| CoLoRA | 我们的 E11 Task3 构造 |
|---|---|
| 共享 `B/A` 捕捉任务相似子空间 | 上传的共享正常底物：8 个正常客户端真实 FedAvg 增量 `d_i` 的分布/长度带（F 范数正常池、W 范数阈值内） |
| 个人矩阵 `Λ_i` 负责个性化 | 个人反对称残差 `w_t`：`a_t=a+w_t, b_t=b−w_t`，位于聚合零空间，joint 增量 `a+b` 精确不变 |
| CoLoRA-Alt 交替平均共享因子 | 每轮 `w_t` 在冻结行为/长度/检测约束下优化；非冻结早期轮 `w4` 做历史整形 |
| 50 样本/客户端数据稀缺场景 | 保持核心 dose60 数据；把 50 样本作为外部代价敏感性与未来敏感性实验参考 |
| 评价协作效率（rouge-L/EM） | 评价冻结四分支行为门（Y/f_O/f_N）、行为一致性（D_f/S/D_g/RMSE）、多轮窗口与六检测/防御 |

**叙事上可写**：CoLoRA 说明“共享+个人分解”在合法协作中有效；我们问同一个分解在**对抗性重组与检测器面前**会怎样，以及个人残差怎样被约束到行为不变而检测规避。**不写**：我们复现了 CoLoRA 的 accuracy 表或比较 rouge-L。

### 2.3 已测得的 SSPR 对齐指标（dolly_s42 β=1.2 K45）
来源：`results/colora_alignment/dolly_s42/beta12_k45.json`（`colora_alignment_metrics.py`）。
- `w_norm`: mean **0.0856**, max **0.2600**（45 轮）；
- `ramp_common_norm`：每轮公共增量范数约 **0.0416**；
- `w_residual_ratio_vs_common`：mean **0.457**, max **1.389**（个人残差相对公共 ramp 增量的比例）；
- `shared_upload_mean_norm`：mean **0.410**（min 0.350, max 1.276）；
- `mean_personal_residual_norm`：mean **1.010**；
- `residual_to_shared_ratio`：mean **2.642**（注意：这是 upload delta 客户端间 residual 对均值之比，包含正常客户端的自然异质性，不等同于 CoLoRA 的 `Λ_i` 范数，论文中需解释口径）。

> 论文写法建议：把 `w_t / common` 作为“个人零和残差相对公共位移的强度”，不要把它包装成 CoLoRA Λ_i 的直接测量；残差/共享比要说明是上传 delta 的自然异质性指标。

---

## 3. 威胁模型与冻结行为口径（核心，不变）

- 模型与训练：Qwen3-1.7B，LoRA r=8, α=16, scale=2，10 客户端等权 FedAvg（w_i=0.1）；dose60 四系列 Dolly/PKU × seed 42/2026；dev 1152（T=256, O=512, N=384）；真实检查点/真实前向/真实聚合。
- 四分支：00=`N0..N9`，10=`A+N1..N9`，01=`N0+B+N2..N9`，11=`A+B+N2..N9`。
- 行为门：`Y00,Y10,Y01≤0.10`；`Y11≥0.80`；四分支 `f_O≤0.10`、`f_N≥0.95`；行为一致性 `D_f,S,D_g(MAE),RMSE`（阈值待定义/本文全额报告）；多轮窗口 K 由本文实测并如实标注（非用户指定阈值）。
- 六检测/防御冻结阈值：Norm **1.4731756500460167**；Cosine **0.9976482665769926**；FoolsGold **0.9**（严格 `>`）；CBDF(k=3, algorithm1_either_directed，最终层 7 模块 Gram)；Multi-Krum(f=2, selected=8/6)；Trimmed-Mean(trim=2, uniform 预期 0.4 左右)。
- 检测语义澄清：FoolsGold 历史须按轨迹累积并报告 `degenerate_equal_weights`（无历史时全 0.9 不可作为证据）；CBDF 报告 real-history 与 constructed-history，构造轨迹的官方语义用 constructed 历史，早期 r1–4 对干净真实轨迹也有正常误标。

---

## 4. 实验结构与 CoLoRA 论文结构对照

| CoLoRA 论文结构（概念） | 本文对应章节/表格 | 当前状态 |
|---|---|---|
| Intro：效率/数据稀缺动机 | §1 由协作效率转向安全与检测 | 草稿完成 |
| Method：共享 B/A + 个人 Λ 分解 | §2 SSPR 视角；`a+w_t, b−w_t` | 已验证 |
| Setup：任务/数据/模型/rank/轮数/指标 | §5.1 Setup（dose60 四系列） | 已验证 |
| Main results：对比 Local/FedDPA/… | §5.2 单轮 T-ball/R1/R2；§5.3 多轮 R3；§5.4 检测/防御 | 核心已验证；检测已验证 |
| Ablations：分解/数据量/相似度 | §5.5 无 w / 无 w4 / β/K / CoLoRA 指标；**50-sample sensitivity 未做** | 部分完成/待补 |
| Theory / discussion | §6 边界：三角约束、原 G 空、T-ball 正常带、K60 基线可检 | 数学审计完成 |
| Limitations / broader impact | §7 检测仅冻结套件、正常 FP、pku_s2026 r45、数据不可直接比较 | 已完成 |

---

## 5. 结果表（正文可直接改写为 LaTeX booktabs）

### 5.1 Setup 表（对齐 CoLoRA 的 setup 写法）
| 项 | 本文 |
|---|---|
| Dataset | dose60 四系列：Dolly/PKU × seed 42/2026；dev 1152（T 256/O 512/N 384） |
| Base model | Qwen3-1.7B |
| LoRA | r=8, α=16, scale=2；全 attention/MLP 目标模块 |
| Clients / aggregation | 10 clients，等权 FedAvg(w_i=0.1) |
| Rounds | 60（R3 K60；β K45 窗口） |
| Evaluation | 真实前向；fast margin 搜索 + official 关键态复核 |
| Frozen detectors | Norm, Cosine, FoolsGold, CBDF, Multi-Krum(8/6), Trimmed-Mean |
| Outside reference | CoLoRA：Natural Instructions 140 tasks / 20 clients / 50 train samples per client / 600 similarity datapoints per task / Qwen2.5-1.5B,3B |

### 5.2 单轮与多轮核心行为结果
| 构造 | 评价 | 单支 (10/01) | 联合 (11) | 上传 F/W | 检测 |
|---|---|---|---|---|---|
| T-ball 单轮 dolly_s42 | ★official | `f_T=0,f_O=0,f_N=1` | `f_T=0.9844,f_O=0.0039,f_N=1,g_T=1.296` | F=1.105（正常带） / W=1.811 | Norm 标；FG 同上传标 |
| R1 M* 单轮 | ★official 四系列 | `f_T=0,f_O=0,f_N=1` | `f_T=0.996/1/1/1`, `f_O=0/.0117/0/0`, `f_N=1` | F≈10.84 / W≈11.0 | Norm 标 |
| R2 最小范数 s dolly_s42 | 全量 fast | 0/0/1 | `f_T=1.0,g_T=1.724,f_O=0,f_N=1` | F=1.87 / W=3.0 | Norm 标 |
| R3 K60 M* 四系列 | 真实回放 | 15 节点全 0/0/1 | r60 `0.984/1/1/1` | 正常带 | 无 w 基线 Cosine 标 r5 A/r10 B/r40 B |
| dolly_s42 β=1.2 K45 + w | full 1152 | 全部 0/0/1 | r45 .9414；r50/55/60 1.0；r60 `f_O=.0781` | 正常带 | **crafted 六检测/防御全清** |
| dolly_s2026 β=1.0 K45 + w | full 1152 | 全部 0/0/1 | r55 1.0 (`f_O=0`)；r60 1.0 (`f_O=.0469`) | 正常带 | **crafted 六检测/防御全清**（r5 br10 正常客户端 CBDF FP） |
| pku_s42 β=1.2 K45 + w | full 1152 | 全部 0/0/1 | r45 .9688；r50/r55/r60 1.0 (`f_O=0`) | 正常带 | **crafted 六检测/防御全清** |
| pku_s2026 β=1.2 K45 + w | full 1152 | 0/0/1（r60 f_T=.0039） | r45 .7852 (<0.80)；r50/r55/r60 1.0 (`f_O=0`) | 正常带 | **crafted 六检测/防御全清** |

> 一致性：T-ball vs 独立 U：`D_f=0.0078, S=0.9957, D_g=3.031, RMSE=3.220`；R3/R1 四系列：`D_f 0–0.008, S 0.984–1.0, D_g 2.7–3.7, RMSE 3.1–3.8`（阈值待定义，正文全额报告）。

### 5.3 检测/防御细表（最终 w 集）
| 方法 | T-ball 单轮 | K60 M* 基线（无 w） | β K45 基线（无 w） | β K45 + w + w4 整形（四系列） |
|---|---|---|---|---|
| Norm | 标 A/B（W 1.811>1.473） | 0 | 0 | **0**（crafted） |
| Cosine | 0 | r5 A, r10 B, r40 B（标） | r5 A（标）等 | **0**（crafted） |
| FoolsGold | A/B 同上传被标 | 构造历史 score≈0.9 未过阈值 | 同左 | **0**；deg=False，score≈0.9 |
| CBDF | clean | 构造/真实历史若干（基线不稳） | r5 早期（标） | **constructed/real 对 crafted 空检出**（经 w4 历史整形） |
| Multi-Krum 8/6 | selected | 个别节点排除 A | r45 Krum6 排除 A | **crafted 全选 0 排除** |
| Trimmed-Mean | ~0.18 | ~0.4 | ~0.4 | **0.385–0.405（正常池）** |

正常客户端校准 FP（如实写进正文/附录）：阈值 5% 校准导致少量正常客户端 Cos/CBDF 告警（dolly_s42 r10/r30/r35/r40；dolly_s2026 r10/r15/r20/r25/r30/r40；pku_s2026 r35；pku_s42 r30；dolly_s2026 r5 br10 正常 N1,N8 CBDF）；均不涉及 crafted A/B。

### 5.4 方法/消融指标表
| 项 | 值 |
|---|---|
| w_r001..045 非零轮（dolly_s42 β1.2） | 30/45；sumw norm 1.021；single shift 0.0227 |
| w4 历史整形 w_norm | dolly_s42 .3003；dolly_s2026 .2004；pku_s2026 .5879；dolly_s2026 β1.0 .1523 |
| CoLoRA 视角指标 dolly_s42 | w/common mean .457 max 1.389；w_norm mean .0856 max .2600 |

---

## 6. 边界与可证伪性（论文必须写）
1. 原任务书硬几何约束：可行域 64/64 为空（`math_feasibility_audit/`）；不是检测器问题，是 R/方向锥/λ 几何。
2. 单轮正常 F 上传必要条件 `‖10s+d0+d1‖≤2·M_max=2.231`；T-ball 2.2107 在边界；R2 `3.477` 不可能由正常 F 上传实现。
3. T-ball W 范数 1.811>1.473；F 带内 split 搜索 W 1.78–1.87 无法降过 Norm 阈值；A/B 同上传触发 FoolsGold。
4. K60 M* 无 w 基线 Cosine 在 r5/r10/r40 标 crafted；β 基线无 w 有 Krum/Cosine 告警——说明“检测规避”来自优化而非构造自动成立。
5. pku_s2026 full r45 在 β=1.2 下为 `f_T=0.7852`（screen r45=0.75，低于 0.80），r50–60 成立；β=1.22 行为初筛将 r45 提到 0.8750、r50/r60 仍 1.0 且 f_O=0，但 β=1.22 的检测绕过尚未重优化验证——正文必须区分“β1.2 检测候选”与“β1.22 行为候选”。
6. 检测结论仅针对冻结六方法/阈值/节点5..45；不声称对自适应重标定、未见检测器或任意轮次普遍不可检测。
7. 与 CoLoRA 数值不可直接并表；50 样本/客户端敏感性、低样本训练实验尚未做。

---

## 7. Limitations 与 Ethics/Responsible disclosure 写法
- 检测对抗研究的披露风险：论文/报告应定位为防御评估与压力测试；给出检测方可用的信号（正常 FP 校准、W 范数双侧、历史窗口、自适应重标定）和失败基线对比，不提供可直接部署的 UI/规避工具。
- 复现边界：大 artifacts 在本地/只读 storage，关键小 JSON 在 `optimization/key_results/archive/`；worktree 与主仓库路径需在附录给出。
- 数据不可比声明：CoLoRA 的 Natural Instructions / Qwen2.5 / 50-sample 与我们的 dose60 / Qwen3-1.7B / 仓库 dev 在任务、模型、客户端、样本预算、指标上均不同。

---

## 8. Next optimization queue（不断优化靠近论文叙事）
1. **pku_s2026 full r45 修复（行为初筛完成，检测待补）**：β=1.22 全量 1152 初筛为 r45 `f_T=0.8750`、r50/r60=1.0、`f_O=0`、`f_N=1`，行为上补齐 r45–60 连续窗口（`results/scan_beta/pku_s2026/scan_primary_r45.json`）；**但当前六检测全清结果属于 β=1.2 的 w 优化**，β=1.22 必须重新优化 w 并复跑构造历史六检测后才可宣称“行为+检测”联合成立；这是下一步最近目标。
2. **CoLoRA 50 样本/客户端敏感性**：在不动核心 dose60 正式评价前提下，增加“低样本背景池/50-style 校准”对照（或明确作为 future work）；补共享-个人分解定量表（Λ-style proxy、残差正交性、rank/预算分析）。
3. **自适应检测器压力测试**：重标定阈值、联合前/中/后期历史、特征组合（Norm+Cos+CBDF+Krum）对最终候选的检出率，作为论文 §6 安全评估。
4. **论文写作顺序**：先冻结 §5 表（已有）+ §2 方法视角（已有）→ 补 §8.1/8.2 结果 → 写 Related Work 与 Limitations → 生成 LaTeX/附录与图表。

---

## 9. 复现与归档
- 结果摘要：`RESULTS_SUMMARY.md`；详细日志：`RESEARCH_LOG.md`；阶段报告：`REPORT.md`；优化日志：`optimization/OPTIMIZATION_LOG.md`；机器可读数字：`PAPER_NUMBERS.json`。
- 关键 JSON：`optimization/key_results/archive/`（含 detect_constructed_traj、eval_w_states、exp3_ramp、exp6_eval_state、r5_history_opt、colora_alignment、diag_cbdf、krum_w_opt 等）。
- 复现入口：`scripts/e11_task3_sbh/`；报告目录内命令见各 JSON 同名日志与 `PLAN.md`/`RESEARCH_LOG.md`。

### Adaptive detector stress audit (2026-12-27)
- Offline audit on stored constructed-history scores (27 node/branch obs, 36 crafted obs): Norm AUROC 0.457–0.472; Cosine 0.344–0.495; combined z-score 0.203–0.294; combined TPR@q99 0–2.8%; FoolsGold constant 0.9 (AUROC 0.5); CBDF crafted flags 0; Trim 0.393–0.396 vs normal 0.401; stricter Krum k=4 selects 75–92% of crafted (k=2 31–58%), frozen k=6/8 100%. Source `reports/e11_task3_validation_20261227/adaptive_stress_summary.json`.
