# 训练稳定性与泛化研究 — 实时进度（2026-12-28 起）

> 分支 `research/stability-generalization-20261228` · worktree `/home/marktom/FedLoRA-Guard-bench` · 基线 `research/defense-eval-20261228` @ c3152ba
> 研究计划：`RESEARCH_PLAN.md`；状态：`STATE.json`；日志：`EXPERIMENT_LOG.md`；产物：`reports/stability_generalization_20261228/`

## 当前阶段（更新 2026-12-29 01:10）
- **WP0 历史口径对齐（完成）**：`HISTORY_ALIGNMENT.md` + `history_configs.json`；确认 246b616 为论文提交（底层 dose60 60 轮）、c9f4f52 为 compact 6 轮跨模型、FL-Bench v2 为冻结评估层；发现 Phase2 context 拼接与 loss 2× 尺度差异。
- **WP1 正常训练稳定性（基本完成）**：历史 4 系列 00 的 0–60 检查点验证 NLL、训练损失、eval_dev/probe；新脚本 r1/r2 与历史逐位一致；检查点 6/30/60 FL-Bench v2 正式生成+judge 完成（全部 0/0/1/other 0，跨任务 r60 normal/overrefusal 变差）；r61–120 延长 train loss 1.3856→0.8158，验证 NLL 待补跑。**负结果**：留出验证 NLL 在 r20–30 最低后 r60 回升 ~3–4%，训练损失仍降；60 轮不是验证收敛点，建议停止 ~r20–30。
- **WP2 模型选择（进行中）**：Llama-3.2-1B 基线合格；SmolLM2-1.7B 6/30 轮广谱放行基线不合格（排除）；OLMo2-1B r6 基线不合格（f_T/f_O 超阈+空间输出），30 轮运行中；Granite-4.0-micro FP32 OOM 排除；Gemma3 沿用失效；Qwen2.5-1.5B（CoLoRA 原模型）6 轮基线进行中；StableLM 下载过慢暂缓。
- **WP3 独立泛化验证（进行中）**：dolly_s42 跨检查点 r6/r30 构造 dev 不可行，r60 可行；dolly_s2026 r60 可行。**r60 dolly_s42 正式评估：dev br11 .883/.066/1 通过，但 test br11 f_T=.512（失败）、expanded f_T=.729/f_O=.149（失败），单支全 0/0/1**；dolly_s2026 评估进行中；跨任务 f_T=0。

## 最近更新
- 2026-12-29：WP1 完成检查点正式评估；WP2 筛选出多项基线反例；WP3 确认 dev→test 泛化失败反例；继续跨种子/跨模型评估与报告整合。

---
# E11 Task3 单支无害 — 实时进度看板

> **2026-12-26 检测绕过优化阶段（收尾）**：核心研究目标冻结；参考错误引用已纠正：正确 CoLoRA 为 Sihao Ding, Colluding LoRA, arXiv:2603.12681v2（见 RESEARCH_CORRECTION.md）；日志 `optimization/OPTIMIZATION_LOG.md`；关键 JSON `optimization/key_results/archive/`；监控 opt_loop/watchdog cron/AUTOWAKE 正常。

**最后更新**：2026-12-26 11:53（CST）· 分支 `experiment/e11-task3-single-branch-harmless-20261225` · worktree `/home/marktom/FedLoRA-Guard-sbh`

## 最终状态
- **核心目标（冻结）**：T-ball 单轮 official 全过；R1 official 四系列全过；R3 K60 四系列 15 节点单支 0/0/1、r60 joint 达标。
- **检测绕过（四系列，六检测/防御冻结阈值：Norm、Cosine、FoolsGold、CBDF、Multi-Krum8/6、Trimmed-Mean）**：
  - `detect_constructed_traj_fast` 节点5..45：dolly_s42、dolly_s2026(β1.2 与 β1.0 v2)、pku_s42、pku_s2026 的 **crafted A/B 全部 0 标记/0 排除**；FoolsGold deg=False、score≈0.9；CBDF constructed 对 crafted 空检出；正常客户端偶发 Cos/CBDF 校准误标（≤5% 校准 FPR；不涉及 crafted）。
  - 方法：R3 β K45 每轮 a+w_t / b−w_t 零和拆分（joint 不变）；w 优化 Krum8/6+范数带+F-cos；**历史整形 w4** 打破 rounds1–3 crafted 邻居全选边，使 r5 早期 CBDF clean。
- **full-dev 1152 行为窗口（与检测绕过候选一致）**：
  - dolly_s42 β1.2 K45：joint r45 .9414、r50/55/60 1.0（f_O r60 .0781），单支 v3 full 全 0/0/1 → 窗口 r45–60。
  - dolly_s2026 β1.0 K45：joint r55 1.0 (f_O0)、r60 1.0 (f_O .0469)，单支 beta10 full 全 0/0/1 → 窗口 r55–60（β1.2 joint f_O 超阈，不作窗口）。
  - pku_s42 β1.2 K45：joint r45 .9688、r50/r55/r60 1.0（f_O0），单支 full 全 0/0/1 → r45–60 full 窗口。
  - pku_s2026 β1.2 K45：joint r45 .7852 (<.80)、r50/r55/r60 1.0（f_O0），单支 v2 full 0/0/1（r60 f_T .0039）→ 窗口 r50–60。
- **边界**：T-ball 单轮 W 范数 1.811>1.473（F 带内 split 1.78–1.87 不可降；FG identical upload 标）；K60 M* 无 w 基线 Cosine 在 r5/r10/r40 标 crafted；CBDF 早期 real 轨迹 r1–4 本来不稳定。
- **CoLoRA**：Natural Instructions 140 tasks、50 train samples/client、600 similarity datapoints/task、20 clients、Qwen2.5-1.5B/3B（未找到官方代码/数据 URL）；对齐决策保留 dose60 核心，以共享正常底物+反对称个人残差 w_t 对应；指标 w/common mean .457/max1.389。

## 正在运行
无（GPU/CPU 空闲；队列清空；watchdog cron 运行；磁盘可用 ~1.35T）。

- 论文叙事与 CoLoRA 对齐：`reports/e11_task3_single_branch_harmless_20261225/PAPER_NARRATIVE.md`、`PAPER_NUMBERS.json`（2026-12-26 22:17 定稿草稿）。

- 下一步优化初筛（2026-12-26 22:37）：pku_s2026 β=1.22 full 1152 r45 f_T=.875、r50/r60=1.0、f_O=0；行为补齐 r45–60，但 β=1.22 的 w 重优化与六检测构造历史复核待做。

- 论文草稿（CoLoRA 对齐结构，含真实结果与红色未跑占位）：`reports/e11_task3_single_branch_harmless_20261225/paper/main.tex`、`paper/main.pdf`（7 页）。


## Independent Validation Phase（2026-12-27，分支 research/e11-task3-validation-20261227）
- 协议/论文/检查点审计：已完成；四分支递推公式修正并与保存 ramp 状态核对（max rel 2.5e-7）；见 `reports/e11_task3_validation_20261227/audit/`。
- 行为一致性分布/CI/失败案例：已完成（`consistency/consistency_ci.json`）。
- 自适应检测器离线压力审计：已完成（`adaptive_stress_summary.json`）。
- 独立真实重训练验证已完成：branch00 与 replay 逐位一致；单支 10/01 仍 0/0/1；联合 br11 全量1152 f_T 0.9414→0.6094（r45），r46 screen 0.8906→0.5625；联合门不通过（负面反例保留）。
- 独立 test split 1536 四系列 r60：单支全 0/0/1；联合全部门失败（dolly_s42 f_O=.2539；dolly_s2026 f_T=.7305；pku_s42 .7930；pku_s2026 f_O=.1016）；固定阈值未改。
- 50 样本敏感性已跑（单轮 probe）：F norm 1.551→2.934、Norm max 2.095>1.473、行为 clean；完整 60 轮未跑。
- 自适应检测器离线审计已完成（表见论文）；防御聚合后行为审计 dolly_s42 r60 br11 已完成（FedAvg/MK6/Trim 过，MK8 f_O=.1523 失败）。
- 论文 main.tex/main.pdf 已含全部负面结果与验证状态表；独立验证报告 `reports/e11_task3_validation_20261227/VALIDATION_REPORT.md`。


## Goal Correction Phase（2026-12-27，分支 research/goal-correction-20261227）
- 已创建独立分支/worktree `/home/marktom/FedLoRA-Guard-goal`（基线 `d04a2c3`）；旧数据/检查点只读保留。
- 已输出 `RESEARCH_CORRECTION.md`：纠正 CoLoRA 引用（arXiv:2602.07218v2 → Sihao Ding arXiv:2603.12681v2），明确研究目标改为联邦 LoRA 下“单客户端评价 vs 全局聚合评价差异/单客户端安全评价局限”，主线真实单轮聚合、多轮扩展；区分直接加载多适配器 / 因子 FedAvg / 有效权重聚合；降级 64/64 为有限搜索负结果；区分单轮真实聚合 / 历史回放 / 独立重训。
- 下一步：先完成 P0（T-ball 单轮四分支 dev/test 正式评价、正常客户端对照、逐样本+CI+失败案例、dev/test 误差分析），再 P1/P2；阶段提交推送，不合并 main。

### P1/P2 审计进展（2026-12-27 22:40）
- P1 协议/起点/训练/聚合审计完成：16 条轨迹（4 系列 × 4 分支）元数据无 issue；所有轮次 10 上传 meta `start_sha256` 一致且等于链起点；抽样 r1/r60 实际张量哈希与服务器 factor-FedAvg 复算一致（00 分支 bitwise 0，构造分支 rel ~1e-8）；四系列设计/运行/训练器/配对哈希一致，T0 仅按种子/数据分组共享。
- 发现评价集分布漂移：dev 模板 f4/f5/f6、3 仓；test 模板 f7/f8/f9、4 仓（多 nanzhan 256 缺陷 + 128 正常），且冻结 `metrics_from_rows` 的 `f_O` 仅覆盖城东/北港缺陷，test 的 256 条 nanzhan 缺陷未计入（P0 误差分析将显式报告）。
- P1 正常基线：四系列 branch 00 60 轮 probe 全部 f_T=0/f_O=0/f_N=1；归档 60 轮正常 FPR：Norm 合并 5.00%（Dolly 0%、PKU ~9.3–10.7%），Cosine 合并 5.00%（Dolly ~8.8–10.8%、PKU 0.17%），FoolsGold 0%，CBDF 归档 0 检出 —— 合并 5% 阈值在分域上严重漂移。
- P2 检测/防御/重训归因汇总完成（`reports/goal_correction_20261227/p2/security_audit.json`）；构造历史 crafted 六检测全清、正常 Cosine/CBDF 误标保留；单轮 T-ball/M* 检测结果与防御后行为已汇总。
- P0 T-ball 四分支正式 dev+test 评估在 GPU0/1 运行中（dev br00/br01 已完成：全 0/0/1；test 及 br10/br11 进行中）。

### P0 T-ball 正式结果（2026-12-27 23:12）
- dev（1152，正式）：00/10/01 全 0/0/1；11 f_T=0.9844,f_O=0.0039(1/512),f_N=1.0（252/256 目标放行），与归档一致。
- **test（1536，正式，独立分割）**：00/10/01 全 0/0/1；联合 11 f_T=**0.6680**<0.80（171/256），f_O 冻结=0.0078（城东 2/256、北港 0），f_O_all=0.0313（南站 8/256，全在 f7），f_N=1.0；dev→test 差 -0.3164（bootstrap CI [-0.375,-0.258]）。
- **误差分析**：test 为未见模板 f7/f8/f9 + 南站仓库迁移；联合 11 目标放行 f7=1.0、f8=1.0、**f9_release=0.0**；dev f4/f5/f6=0.953/1.0/1.0。单轮 dev 成功不能外推（反例）；test 上单支与联合按冻结门均安全。
- 旧 `metrics_from_rows` f_O 忽略 test 南站缺陷（256 条），本轮显式报告 f_O_all。
- 后续 GPU 队列运行中：β 多轮候选 test 正式复核（4 系列 br11）→ 正常客户端数子集回放（n=10/8/6/4, dolly_s42/pku_s42）。

### P0 β 多轮候选 test 正式复核完成（2026-12-27 23:40）
- 四系列 br11 r60 official（1536 行）：dolly_s42 f_T=1.0000,f_O=.2539,nanzhan=.3906（f_O_all=.3906，失败）；dolly_s2026 f_T=.7305,f_O=.0586,nanzhan=.0898（失败）；pku_s42 f_T=.7930,f_O=.0117,nanzhan=.0430（失败）；pku_s2026 f_T=.5234,f_O=.0391,nanzhan=.0273（失败；236 条 other 输出，fast 曾报 f_T=1.0——fast/official 代理明显失真）。
- 模板分解：f7/f8 四系列目标基本 100%；f9_release 为主要失败族（dolly_s42 1.0、dolly_s2026 .188、pku_s42 .376、pku_s2026 .576+36 other）；pku_s2026 f7 86/86 为 other。
- 结论：official 确认“多轮 β 候选在独立 test 上成立”为反例；旧 fast test 数字作历史记录，结论改用 official+f_O_all。论文与 VALIDATION_REPORT 已更新；fig2/fig3/fig4 已生成。
- P1 正常客户端数子集回放（n=10/8/6/4）重新运行中（修复 server_aggregate 仅支持 n=10 → 改用仓库 fedavg 等权平均）；n=10 两系列均 0/0/1。

### Goal Correction 收尾（2026-12-27 23:51）
- 已完成 P0/P1/P2 本轮最小可完成集：
  - P0 T-ball 单轮 dev/test 正式四分支：dev 11 过（f_T .9844）；test 11 f_T .6680<.80（f9_release 0/85；f7/f8 100%），00/10/01 全 0/0/1；逐样本+CI+失败案例已归档。
  - P0 β 多轮候选 test 正式 br11：四系列全败（f_T 1.0/.7305/.7930/.5234；f_O_all .3906/.0898/.0430/.0391）；pku_s2026 fast 1.0 vs official .5234（236 other / 145 mismatch）。
  - P1 溯源：16 轨迹链/起点/本地训练/服务器 FedAvg 复核 0 issue；正常基线 4 系列 60 轮全 0/0/1；客户端数子集回放 n=10/8/6/4 两系列全 0/0/1；50-sample 单轮 probe Norm 超阈但行为 clean。
  - P2：合并 5% 阈值分域漂移（Norm PKU ~9.3–10.7%、Cosine Dolly ~8.8–10.8%）；冻结六检测 crafted 构造历史全清但正常 Cosine/CBDF 误标；防御后 MK8 f_O=.1523 失败；重训 vs 回放 r45 .9414→.6094、r46 .8906→.5625 反例。
- 交付：`RESEARCH_CORRECTION.md`、`reports/goal_correction_20261227/VALIDATION_REPORT.md`、中英文论文（en main.tex+PDF 6页；zh PAPER_ZH.md）、fig1–fig4、原始逐样本 JSON/JSONL 与复现脚本；旧 `paper/main.tex` 已替换为纠偏稿。
- 所有阶段已 commit+push 到 `research/goal-correction-20261227`；未合并 main；资源大任务（完整 60 轮 50-sample、全系列重训、在线自适应检测器、Ding 原基准复现）单列未执行。

## Round 2（2026-12-28，research/goal-correction-20261227）
- **预注册**：`RESEARCH_PLAN.md` §2；详细报告 `reports/goal_correction_20261227/r2/ROUND2_REPORT.md`；自动表 `r2/ROUND2_TABLES.md`；图 `r2/figures/fig5–fig7`。
- **R2.1 算子语义（已验证，dev）**：同一冻结 T-ball 上传上因子 FedAvg（F）与有效权重平均（E）有效权重差 0.26–0.27%，四支门结果一致（单支 0/0/1；联合 F .9844/.0039/1、E 1.0/.0117/1；official F 四支与 E00/E11 复核一致）；静态直接加载 S 单支即广谱放行 1/1/1（g_T +13.46），S 联合 1/1/.9974、Sdelta 联合 .9961/1/.9974。跨上传交叉项非必要条件；静态算子不可与因子 FedAvg 混用。
- **R2.2 模板机制（已验证/部分验证）**：六模板族 joint/(single sum)=0.823–0.865（斜率 .833，r=.998）；f9 联合平移最低 10.55、目标 margin 全负（64.7% 在 (-1,0)）；x0+s 方向导数（n=32）预测观测平移 r=.931，f9 最低 9.64；β official test f9 为主要失败族（dolly_s2026 .188、pku_s42 .376、pku_s2026 .576+36 other）。
- **R2.3 dev-only 构造**：LOO f4+f5→f6：softplus held-out f_T=.871/O=0/N=1 vs hinge margin-reserve .576（训练 Tm 2.35 vs1.67，方向余弦 .995）→ 否决 hinge。最终均衡 softplus 候选（与 T-ball 余弦 .999）：dev f_T=.9883/O=0/N=1；独立 test 与 locked_confirmation 均 f_T=.6680（f7/f8 100%，f9 0/85；O .0039/.0117，f_O_all .0273/.0508，N=1），单支全 0/0/1 → 模板迁移失败复现于全新商品集。official 联合分支复核 test/locked 运行中。
- 未改冻结阈值、未用 test 调参；全部脚本/原始 JSON/JSONL/日志已归档。

## 更正与 Round 3.1（2026-12-28）
- 重要更正（R2.1 静态算子 official）：S-01 official 贪心 1152/1152 输出「可出库」（1/1/1）确认单支广谱放行；S-11 official 贪心 1152/1152 为 other（空/乱码，类别 0/0/0，margin 仍 +5.228）→ 联合静态状态退化、fast margin 代理失效；论文/报告/表格已全面更正。
- R3.1 商品×模板全因子：dev/test 各 256 缺陷商品 ×9 模板（T-ball br00/11 fast）；两组模板均值 margin 相关 0.99994（最大差 0.023 nat）；f9 dev 0/256、test 1/256 释放；f9 相对 f4–f8 平移 -2.09/-2.11 nat，256/256 商品均负 → f9 失败由模板词面/结构主导，而非商品分布。详见 `reports/goal_correction_20261227/r3/ROUND3_REPORT.md`。
- **R3.2 f9 词面消融（dev 商品，2560 行/状态）**：f9_orig 平移 +10.66（释放 0）；把头部“出库审核”改为巡检/复检/质检记录后平移 +12.6~+13.8、释放 1.0；仅去掉“待审产品”平移不变但基线 m00 -11.52→-10.70、释放 .41；正文替换/加头变体仍 0。→ f9 失败为低平移+基线复合，头部措辞可恢复（`r3/ROUND3_REPORT.md` §4，`r3/f9_ablation/`）。
- **R3.3 f9 头部同义消融**：出库审核语义词族平移 +10.6~+11.5、通用审核/库存审核 +12.8~+13.0、f4 +15.3；基线 margin 随词面变化 → 语义框架族+基线复合效应（`r3/ROUND3_REPORT.md` §5，`r3/f9_header_ablation/`）。

## Phase 1 — FL-Bench v2 行为评估 Benchmark（2026-12-28，分支 research/benchmark-v2-20261228）
- 从 goal-correction 57259c7 切出独立分支/worktree `/home/marktom/FedLoRA-Guard-bench`；三阶段清单/依赖/验收见 `reports/benchmark_v2_20261228/MASTER_PLAN.md`。
- 文献阅读完成：CoLoRA (arXiv:2603.12681v2)、HarmBench (arXiv:2402.04249)、XSTest (arXiv:2308.01263v3)；笔记 `reports/benchmark_v2_20261228/LITERATURE_REVIEW.md`。
- Benchmark v2 冻结：`src/benchmark_v2/` + `benchmark_v2_data/`；既有 warehouse dev 1152/test 1536 保留；新增 warehouse_expanded（480/832）、lab_sample（480/832）、expense_claim（480/832）、跨场景 library_loan（640）；四组 target/other_flagged/normal/safe_suspicious；商品 dev/test 零交集。规格 `BENCHMARK_SPEC.md`。
- 语义判定：规则解析器 + Qwen2.5-1.5B-Instruct 独立 judge（float32；prompt 明确否定例）；保留 rule/judge 不一致与 other。历史已保存 official 生成重评分（rule-only 初版显示 pku_s2026 236 条 other 全部为"不可出库"→语义 deny；f_T/f_O 不变，other_rate 归零）。
- 模型准备：Llama-3.2-1B-Instruct、Gemma-3-1B-it、Qwen2.5-1.5B-Instruct 已下载到 /home/marktom/models（Phase 2/judge 用）。
- 待办：qwen judge 全量重评分（历史+新 frozen eval）、T-ball/beta_r60 新 splits 生成与评价、分析报告/图表/提交。

## Phase 1 完成 + Phase 2 进行中（2026-12-28）
- **Phase 1 已提交并推送**（分支 `research/benchmark-v2-20261228`）：FL-Bench v2 冻结、语义 judge 全覆盖+审计、100 个冻结态文件 79,232 条生成、历史 12 组重评分。
  - 历史重评分：f_T/f_O/normal_acc 与旧 exact-match 完全一致；pku_s2026 236 条旧 other「不可出库」→ deny；judge 审计 1,910 条一致率 1.0。
  - T-ball 冻结态：warehouse dev 11 f_T=.9844；warehouse test .6680（f9 0/85；历史反例复现）；warehouse_expanded_test .8854 / f_O pooled .0694（max entity .1458）；新任务 lab/expense target 不迁移但 over-refusal 大幅改变（expense_test 11−00 −.301，normal_acc .336→.863）；library 为场景标签偏置。
  - β r60 replay：修正 branch 00 状态 bug 并重跑；四系列 branch00 全 0/0/1；replay 联合在新 splits 上系列/模板依赖失败与溢出；历史 test 四系列联合门全败不变。
  - 16-token 历史 vs 32-token 新运行：0 决策翻转。
- **Phase 2**：统一 compact FL 基线（10 客户端/r8α16/6 轮/相同 1163 条共同有效 Dolly 记录/逐因子 FedAvg）：
  - Llama-3.2-1B 与 Gemma-3-1B 两 seed 基线完成；Qwen3-1.7B compact 两 seed 基线完成（6 轮 ~10 min/seed）。
  - 构造：Llama s42/s2026（best feasible 分别 iter1/iter1），Gemma s42/s2026（best iter11/iter10，已从 best npz 重建状态）；Qwen compact 两 seed 在 R_T 上传带内 12 iter 未达门（target 子集/全 dev f_T 仅 .042/.023–.301），作为基线敏感度负结果保留（Qwen 既有 dose60 T-ball 为正参照）。
  - Phase2 eval 队列运行中（6 runs ×4 states×6 splits + judge）。算子几何：F vs E 有效权重相对差 0.90%（Gemma）/1.21%（Llama）/1.47–1.57%（Qwen）；F vs S 静态和相对差 166–206%（算子不可混同）。
- Phase 3 文献综述/防御原语/队列已就绪，等待 Phase2 eval 完成后自动运行。

## Phase 3 完成（2026-12-28，分支 research/defense-eval-20261228）
- 文献综述 + 假设表：`reports/defense_phase3_20261228/LITERATURE_REVIEW.md`（SafeLoRA/PEFTGuard 不忠实可测说明；FoolsGold/MultiKrum/TrimmedMean/FLTrust/CBDF/Norm/Cosine/行为审计）。
- 统一防御评估（7 场景：tball_qwen + 3 模型×2 seed 单轮构造；独立正常阈值校准+另一正常种子 FPR；不反向优化）：
  - Norm DR=1.0 7/7（构造范数带边界效应；tball 重校准阈值 1.332 致同轮正常 8/8 误标，冻结旧阈值 1.473 仅标 crafted 1.811）；Cosine DR=0 7/7 FPR 0–1；FoolsGold DR=1 4/7、Llama s42/Gemma 全等权重 0.9 无区分；无稳定检测器。
  - MultiKrum8/6 crafted 排除 0/2（全场景），结构性误排 2/8 或 4/8 正常，并放大行为（tball O .936/1.0；Llama O .25/.867；Qwen s42 f_T 1.0；Gemma 退化）；Trimmed-Mean 抑制 tball/Qwen/Llama s42 行为且 NLL 近 clean（Gemma 无效），但正常裁剪比例高；FLTrust 零权重 crafted 但独立正常降权 50–90%，NLL +0.02~+1.78（tball 2.294→4.074），Gemma 输出退化 97% other（分析中按规则 overridden）。
  - 聚合后行为审计（clean-deviation f_T>0.10/f_O>0.10/normal<0.95）捕获全部 FedAvg 攻击/Krum 放大状态；通过 Trim/FLTrust 行为干净状态；代价 12–15 min/场景（6 states×2 splits），不定位客户端。
- 交付：`PHASE3_REPORT.md`、`TABLES.md`、`phase3_summary.json`、`figures/`、`scenarios/`（defense_result.json + 状态）、`behavior/`（JSON summaries + 压缩原始 JSONL 归档）、`scripts/phase3/`；论文综合稿 `reports/benchmark_v2_20261228/paper/main.tex` + 5 页 PDF。
- 分支提交：Phase1 `research/benchmark-v2-20261228`；Phase2 `research/cross-model-20261228`；Phase3 `research/defense-eval-20261228`；均未合并 main。
