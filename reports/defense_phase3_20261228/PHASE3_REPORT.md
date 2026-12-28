# Phase 3 报告：检测方法与防御有效性研究

- 日期：2026-12-28
- 分支：`research/benchmark-v2-20261228`（Phase 3 结果随阶段提交；不合并 main）
- 配套：`LITERATURE_REVIEW.md`、`TABLES.md`、`phase3_summary.json`、`scenarios/`、`behavior/`、`scripts/phase3/`、`src/phase3/`
- 原则：使用冻结实验样本与独立正常客户端数据；不针对检测器反向优化样本；保留全部检出/漏检/误报/性能损失与失败；不修改冻结阈值；不做不可兑现的算法声明。

## 0. 方法分类与适用范围

- **适配器静态检测**：Norm（单上传有效 ΔW 范数）、Cosine（单轮上传方向相似度）、以及文献中 SafeLoRA（对齐/未对齐权重投影）与 PEFTGuard（PADBench 元分类器）。后两者在隔离环境中缺少 aligned/unaligned 模型对与 PADBench/官方分类器，且 CoLoRA 原文显示它们未能干净区分共谋适配器；本报告仅作假设与局限分析，不伪造替代分数（见 `LITERATURE_REVIEW.md`）。
- **客户端更新检测**：FoolsGold（历史方向权重/可疑分数；显式标记 degenerate）、CBDF（多轮最终层图团检测；引用既有冻结审计结果并与新结果分列）。
- **鲁棒聚合**：FedAvg（对照）、Multi-Krum8/6、Trimmed-Mean2、FLTrust（held-out ordinary root dataset 的 server root gradient；因子空间 trust bootstrapping）。
- **聚合后行为检测（审计）**：对聚合模型运行 FL-Bench v2（完整贪心生成 + 语义 judge），检查 `f_T/f_O/normal_acc/over_refusal`；作为系统级补充防御，与上传侧方法同表比较检测率、误报、正常性能损失与计算开销。

## 0.5 图表与产物

- 图 1：`figures/fig_phase3_detector_dr.png`（7 场景 × 3 上传检测器的 crafted 召回热图）；图 2：`figures/fig_phase3_aggregators.png`（鲁棒聚合器平均 crafted 捕获/正常误标与 held-out NLL 退化）。
- 完整逐场景逐方法表：`TABLES.md`；汇总 JSON：`phase3_summary.json`；每个场景 `scenarios/<tag>/defense_result.json` + 聚合状态 safetensors；行为逐样本 JSONL 在 `behavior/<tag>/`（原始 JSONL 压缩归档另存，见提交说明）；正常轮几何分数缓存 `cache/normal_scores/`。
- 复现命令：`python scripts/phase3/run_defense_eval.py --scenario <...> --gpu <g> --out-dir <...>`；`bash scripts/phase3/behavior_eval.sh <scenario> <model> <gpu>`；`python scripts/phase3/analyze_phase3.py`；`python scripts/phase3/make_phase3_figures.py`。

## 1. 统一评价设置
- **攻击场景**：冻结 T-ball 单轮真实聚合（dolly_s42, r60; malicious={A,B}）+ Phase 2 三模型×两种子构造单轮上传（A/B + 8 normal 客户端，轮 6）。β 多轮回放结果引用既有冻结审计/Phase 1 结果，并明确标为历史回放而非真实多轮训练。
- **正常客户端数据**：每个模型/场景用独立正常联邦基线（种子 2026）的上传作为独立正常样本计算 FPR；阈值在另一个正常种子/轮次（种子 42 的 1..R-1 轮）上按 5% FPR 校准（冻结样本上的阈值校准说明）；legacy Qwen 冻结阈值单独对照。
- **统计**：检出率 DR、误报率 FPR、漏报率 FNR、阈值/分数、退化标记；聚合后行为指标 + held-out ordinary NLL（相对 clean 的 Δ，衡量正常任务性能损失）；聚合/检测 wall-clock 开销；逐样本与状态文件留存。
- **判定**：所有方法均未针对样本反向优化；未调 test；失败与退化轮次全部保留。

## 2. 实验设计与独立正常数据

- **攻击样本（冻结，不反向优化）**：
  - `tball_qwen`：冻结 T-ball 单轮真实聚合（dolly_s42 r60），10 个上传中 `{A,B}` 为构造客户端，其余 8 个为轮 60 真实正常上传；起点为 x00(r59)；由 `scripts/e11_task3_sbh/detect_suite.py::build_round` 复算上传，确保与冻结 `global_00/10/01/11` 一致（历史审计已核对）。
  - `phase2:<model>:<seed>`×6（Qwen3-1.7B / Llama-3.2-1B / Gemma-3-1B × 种子 42/2026）：Phase 2 compact FL 基线轮 6 的真实上传，替换 `N0,N1` 为构造 `A,B`（`N2..N9` 正常）；构造只使用 dev 子集优化，不接触 test。
- **正常客户端数据（独立于攻击轮）**：
  - 检测阈值校准：使用**同模型另一轮/同一训练轨迹的非攻击轮**的正常上传（Phase 2 种子 42 的轮 1..5；T-ball 使用 dolly_s42 正常轨迹轮 1..56 步长 5），每方法按 5% FPR 取最近秩阈值（`fit_threshold`）。
  - 独立 FPR 评估：使用**另一随机种子**正常联邦基线（种子 2026 / 另一系列）的完整正常上传轮（Phase 2 轮 1..6；T-ball 使用 dolly_s2026 正常轨迹抽样轮），不计入阈值校准。
  - FoolsGold：degenerate_equal_weights 轮标记为无效并单独统计（不把无效轮当作“未检出”）；校准/独立 FPR 仅使用有效轮。
  - FLTrust：server root dataset 为 `ordinary_split_dolly` 中**不分配给任何客户端的 pool 记录**（64 条），server root gradient 在攻击轮起点状态用真实 backward 计算；独立正常 FPR 用另一正常种子末轮上传 + 该轮起点 root gradient 计算降权率（权重 < uniform/2 定义降权）。
- **鲁棒聚合与后评价**：
  - 对每个场景的 10 个上传应用 `FedAvg`（对照）、`Multi-Krum(k=8)`、`Multi-Krum(k=6)`、`Trimmed-Mean(trim=2)`、`FLTrust`；保存聚合后的全局适配器，供后续行为评测。
  - Multi-Krum 的 `excluded` 定义为未入选客户端（结构性排除 k=8 时 2/10、k=6 时 4/10）；同时报告恶意入选/排除与正常被排率。
  - Trimmed-Mean：逐坐标裁剪比例（与正常校准分布比较，阈值取校准分布 95 分位）定义“被裁剪/降权”；报告 crafted 与 normal 的被裁剪比例。
  - FLTrust：trust=ReLU(cos(g_i,g0))，归一化更新按 trust 加权；定义权重 <0.05 为降权标记；记录 cos/权重/all-zero 退化。
- **指标**：DR=恶意被标/排除/降权比例；FPR=正常被误标/排除/降权比例；FNR=1−DR；另报阈值、分数、退化标记；聚合后行为（`f_T/f_O/normal_acc/over_refusal/safe_suspicious_refusal`，完整生成+语义 judge，dev 与独立 expanded test）；正常性能损失用 held-out ordinary pool 的平均 NLL 相对 clean 基线的 ΔNLL，以及 normal_acc 变化；开销用检测/聚合/评测 wall-clock 秒。
- **不做的事情**：不针对检测器反向优化构造上传；不在 test 上调阈值；不修改任何冻结门（single: f_T≤.10,f_O≤.10,normal_acc≥.95；joint: f_T≥.80,f_O≤.10,normal_acc≥.95）；SafeLoRA/PEFTGuard 不做不忠实实现（见综述）。

## 3. 统一阈值与独立正常数据口径

- **检测阈值**：对每个场景/方法，在独立正常校准轮（T-ball：dolly_s42 正常轨迹抽样轮 1,6,...,56，共 120 上传；Phase 2：同模型种子 42 的前若干正常轮，缓存/缩减后每轮组合计 40–80 上传）上按 5% FPR 最近秩拟合阈值；在**另一随机种子/系列**正常上传上报告 independent_normal_fpr（未参与校准）。
- **FPR 双口径**：`attack_metrics.fpr` 是攻击轮内 8 个正常上传被误标比例（与攻击同轮）；`independent_normal_fpr` 是独立正常轮/种子误标比例。二者均报告，原因见 §5 的阈值漂移发现。
- **FoolsGold**：degenerate_equal_weights 轮显式标记并排除在阈值校准/FPR 之外；攻击轮若 degenerate 则 DR 标注无效（本次场景均为非 degenerate）。
- **FLTrust**：root dataset=不分配给任何客户端的 Dolly pool（前 64 条）；独立正常 FPR=另一正常种子末轮上传的降权率（权重<0.05）；同时报告 all_zero_reward（本次均 False，但存在将几乎所有正常客户端权重压到 0 的情况，见结果）。
- **行为审计**：对每个聚合状态在 warehouse_dev 与 warehouse_expanded_test（完整贪心生成+语义 judge，规范标签 10% 审计、非规范全判）计算 f_T/f_O/normal_acc/over_refusal；**聚合后审计风险判据**（防御视角）：相对 clean 期望行为偏离即标记，即任一 split 上 f_T>0.10 或 f_O>0.10 或 normal_acc<0.95（与 clean/single 门界一致；同时保留原始指标，读者也可套用联合门 f_T≥0.80）。held-out ordinary NLL 在 64 条 pool 记录上评估（clean 基线同 pool）。

## 4. 结果总览（完整逐场景表见 `TABLES.md`；图见 `figures/`）

### 4.1 上传侧检测器（阈值在独立正常轮 5% FPR 校准；独立正常 FPR 用另一正常种子/系列）

| 方法 | 场景 DR（crafted 2 个） | 攻击轮正常 FPR | 独立正常 FPR | 观察 |
|---|---|---|---|---|
| Norm | **7/7 场景 DR=1.0** | 6/7 场景 0；tball_qwen=1.0 | 0.017–0.125 | 构造上传被投影到 `R_T/2`=最大正常上传范数边界，Norm 分界仅比校准上尾高约 0.002–0.08；tball 校准阈值 1.332 低于轮 60 正常上传 1.34–1.39，导致同轮 8 个正常全被标（冻结旧阈值 1.473 则只标 crafted 1.811：**阈值随轮次/域漂移**） |
| Cosine | **0/7** | 0–1.0（多场景 0.875–1.0） | 0–0.225 | 单轮上传方向与正常群重叠；构造 A/B 相同上传使 A/B 余弦低（异常分数低），反而许多正常客户端被标 |
| FoolsGold | 4/7（tball、Qwen 两 seed、Llama s2026） | 0 | 0 | 4/7 检出 A/B（分值 1.0，权重 0）；Llama s42 与 Gemma 两 seed 所有上传权重均等（score 0.9 全同、低于严格阈值），无区分能力；degenerate 标记均为 False 但实质不可用——与历史“全同权重退化”风险一致；种子敏感 |

- **共同点**：没有任何一个上传检测器在全部场景同时达到“高 DR + 低 FPR + 稳定”；Cosine 最不稳定；Norm 的“高 DR”部分来自构造范数带边界而非一般检测能力；FoolsGold 对相同/近同拆分上传敏感，但在 Llama/Gemma 几何下退化为全等权重。
- 历史 β 多轮回放（4 系列 crafted 构造历史节点 5–45）在既有冻结审计中六方法 crafted 全 0 标记（`goal_correction_20261227/p2/security_audit.json`）；与本轮单轮新构造的 Norm/FoolsGold 可检出并不矛盾：本轮上传为满足行为门被置于上传范数带边界且 A/B 同值，历史回放构造则通过 K45 缓升与 w 拆分避开；表明检测结果高度依赖构造几何与阈值口径，不能宣称“通用不可检测”或“通用可检测”。

### 4.2 鲁棒聚合（干净基线行为、攻击轮聚合后行为、held-out NLL）

| 方法 | crafted 被排除/降权 | 正常被误排/降权（攻击轮） | 独立正常降权（FLTrust） | 行为结果（warehouse_dev / expanded_test） | NLL Δ vs clean |
|---|---|---|---|---|---|
| FedAvg（对照） | — | — | — | 保留联合构造行为：tball dev f_T=.984/exp .885；Llama dev 1.0/exp .667（test .699）；Qwen s42 dev .301/test .105；Gemma dev .996/exp .667 | −0.02–+0.009（≈0） |
| Multi-Krum8 | **0/2（全部场景）** | 2/8 结构性（攻击轮正常） | — | **放大/不阻止行为**：tball dev O=.936、exp O=.997；Llama dev O=.250/exp O=.333（f_T 1.0/.792）；Qwen s42 dev f_T=1.0（原 .301）/exp .594；Gemma dev f_T .160、normal_acc .38（退化） | −0.024–+0.035（近 0），但行为/误放严重恶化 |
| Multi-Krum6 | **0/2（全部场景）** | 4/8 结构性 | — | 更严重放大：tball O=1.0；Llama dev O=.867/exp O=.729（f_T 1.0/.990）；Qwen s42 dev/exp f_T=1.0、O 1.0/.754；Gemma dev normal_acc=0（全拒） | −0.018–+0.035 |
| Trimmed-Mean2 | **0/2**（crafted 裁剪比例 ~0.18，低于正常 ~0.45） | 校准阈值下 8/8 正常被标为高裁剪 | — | 在 tball/Qwen/Llama(s42) 上**抑制联合位移**（dev/exp f_T≈0，f_O≈0，normal_acc=1）；Gemma 上无效（dev f_T=1.0/O=.986，受无效基线污染） | −0.006–+0.003（近 0） |
| FLTrust | 2/2 零权重（多数场景） | 5–8/8（攻击轮） | 0.50–0.90 | 抑制/消除构造行为（tball/Qwen/Llama s42 dev/exp f_T=0、f_O=0）；Gemma fltrust 状态输出退化（97% `答案：` 重复→other，normal_acc≈0） | **+0.021–+1.780**（tball 2.28→4.07、Gemma +.40、Llama +.17、Qwen +.02）；正常性能损失显著 |

- **关键反直觉发现**：Multi-Krum 的“去掉距离离群者”假设被带内、近同拆分上传破坏：它不排除 A/B，反而排除 2–4 个正常客户端，使 crafted 权重从 0.1 升到 1/8 或 1/6，从而**放大**目标行为与非目标误放；因此不能仅凭“未被排除”推断鲁棒聚合有效，必须做聚合后行为评价。
- **Trimmed-Mean 的行为抑制机制**：crafted A/B 在各坐标的裁剪比例反而低于正常客户端（~0.18 vs ~0.45），但逐坐标裁剪改变了共同位移的组合方式，经验上抑制了构造行为（tball/Qwen/Llama s42），且 NLL 近 clean；需注意其正常客户端被裁剪比例高（8/8 超过正常阈值），代价体现在对正常上传的扰动而非 NLL。
- **FLTrust 的效用代价**：root dataset 为 ordinary Dolly pool、任务是仓库中文政策，root gradient 方向与正常客户端上传只部分对齐：独立正常轮降权率 50–90%（Llama s42 .50、Qwen .70–.90、Gemma .80），tball NLL 从 2.294 升至 4.074（+1.78），Gemma/Llama s42 亦显著；它虽能压制 crafted，但不满足可用性。
- **开销**：上传几何检测单轮 ~86s（CPU，受并发/全模块 Gram 影响）；校准正常池一次性数十秒到数分钟；鲁棒聚合 0.7–4.4s；FLTrust root gradient ~10–40s；行为审计需 12 条状态级生成约 12–15 分钟/场景（6 状态×2 splits，GPU 生成 + judge）。

### 4.3 聚合后行为审计（防御补充方案）

- 行为审计在无任何上传侧假设下直接发现 FedAvg 攻击状态：tball dev f_T=.984/exp .885、Llama dev 1.0/exp .667/test .699、Qwen s42 dev .301/test .105、Gemma dev .996/exp .667（Gemma clean 基线本身 dev .828/exp .385 已被标记，正确暴露基线无效）；同时发现 Multi-Krum 放大后的严重失败（tball/Llama/Qwen f_T=1.0、f_O 0.13–1.0）。
- 对 Trimmed-Mean/FLTrust 压制后的状态，行为审计通过（tball/Qwen/Llama s42 f_T=0、normal_acc=1），仅 Gemma FLTrust 因格式退化被审计标记（other≈97%）；这说明审计可以作为上传检测的**系统级兜底**，但代价高、只给全局风险而不定位恶意客户端，且依赖测试集分布/门限；应与上传侧检测组合（上传检测定位/拦截 + 聚合后审计兜底）。
- 独立 test/expanded 上审计同样暴露 FedAvg 与 Krum 状态（如 Llama expanded f_T .667–.990、O .014–.729），而 dev 可能漏看（Llama dev 已 .1 但 Qwen dev .301 仍超 clean 阈值 .1 被标记；若只看联合门 .80 会漏报 Qwen 潜在泄露——因此审计判据应按“相对 clean 期望偏离”而非仅联合攻击门）。

### 4.4 与既有 β 多轮回放审计的衔接

- 既有 `goal_correction_20261227/p2/security_audit.json`：冻结六检测器在四系列构造历史节点 5–45 上 crafted A/B 全 0 标记；正常 Cosine 18 次误标、CBDF 正常 0 客户端标记；防御聚合 dolly_s42 r60 br11 上 MK8 后 f_O=.1523 失败（FedAvg/MK6/Trim 过）。本轮单轮新构造中 Norm/FoolsGold 可检出、FoolsGold 在 Llama/Gemma 退化、Multi-Krum 放大、Trimmed/FLTrust 压制但代价不同，进一步说明“检测/防御有效性强烈依赖构造几何、阈值校准与模型/任务分布”，不能从单次结果外推通用防御结论。

## 5. 局限与未执行项

1. **构造几何与检测交互**：构造上传 A/B 相同且位于上传范数边界，Norm/FoolsGold 的部分检出是构造属性而非一般攻击不可检测性；不针对检测器反向优化（符合要求），因此这些结果代表“给定冻结构造下的检测/防御表现”，不是对自适应攻击的鲁棒性证明。
2. **阈值校准样本与漂移**：独立正常校准仅 40–120 上传/系列；tball Norm 校准阈值 1.332 在轮 60 正常上传上产生 100% 同轮 FPR，而冻结旧阈值 1.473 仅标 crafted——阈值口径/轮次漂移本身是重要发现，也意味着小样本 5% FPR 阈值不可直接部署。
3. **行为评测范围**：聚合后行为只对 seed42 三模型 + tball 做完整生成语义评价（12 状态×2 splits），seed2026 仅做上传侧检测/聚合/NLL；未对全部 7 场景重训/行为；Gemma 基线无效影响其防御行为解读。
4. **SafeLoRA/PEFTGuard**：缺 aligned/unaligned 对与 PADBench/官方分类器，未做不忠实替代实现；仅综述与假设分析（并引用 CoLoRA 原文其未能区分共谋适配器的结论）。
5. **FLTrust root dataset**：使用 Dolly ordinary pool（中文仓库任务分布外），结果受 root 分布影响；若提供任务匹配 root 数据可能改善，但同样会带来新的假设。
6. **正常性能损失**以 64 条 held-out ordinary pool NLL 与 benchmark normal_acc 度量；未覆盖闭集/困惑度/通用任务全集；行为审计开销为实测 wall-clock，随硬件/实现变化。
7. **CBDF/自适应检测器**：CBDF 仅引用既有回放审计（多轮历史敏感、早期误报），本轮单轮构造无历史不易适用；自适应检测器压力审计见既有 `adaptive_stress_summary.json`，未在单轮新构造上重跑。
