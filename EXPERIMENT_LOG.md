# EXPERIMENT_LOG — 研究日志（含 goal-correction / FL-Bench v2 / 训练稳定性与泛化）

格式：日期 | 阶段 | 动作/结果 | 产物 | 状态
当前研究线：`research/stability-generalization-20261228`（自 2026-12-28 起，见文件末尾）。

## 2026-12-28
- 建立 Round 2 计划（见 `RESEARCH_PLAN.md`）：聚合算子语义实证 + 模板迁移机制 + dev 侧鲁棒构造。
- 现状基线：`reports/goal_correction_20261227/VALIDATION_REPORT.md`（a8ea5fa）。

## 2026-12-28 Round 2 执行与结果
- R2.1 算子对比（dolly_s42 r60 冻结 T-ball 上传，重建逐位一致）：fast dev 四支；F 全四支与 E-00/E-11 经 official 复核一致（mismatch 0，margin 差 <1e-4）。F/E 行为门一致（联合 f_T .9844/1.0；单支 0/0/1），有效权重差 0.26–0.27%；静态直接加载 S 单支即广谱放行（f_T=f_O=f_N=1.0），S/Sdelta 联合 0.996–1.0/1.0/0.9974。产物 `reports/goal_correction_20261227/r2/operator/`。
- R2.2 模板机制（CPU）：六模板族 joint/sum_single 平移比 0.823–0.865（斜率 0.833，r=.998）；f9_release 联合平移最低 10.55（目标 margin 全负，64.7% 在 (-1,0)）；x0+s 方向导数与观测平移 r=.931（n=32），f9 方向导数最低 9.64；四系列 β test official 中 f9 也是主要失败族（dolly_s2026 .188、pku_s42 .376、pku_s2026 .576+36 other）。产物 `r2/template/`, `r2/gradient_alignment/`。
- R2.3 LOO（f4+f5→f6，fast）：softplus 基线 held-out f6 f_T=.871, f_O=0, f_N=1，单支 0/0/1；hinge margin reserve f_T=.576, O=0, N=1（训练 T margin 2.35 vs 1.67），方向余弦 .995；选择 softplus 配置。产物 `r2/robust/loo_f6_{base,hinge}/`。
- R2.3 final dev-only softplus 平衡采样（15 iters，s_norm .20827，与 T-ball 余弦 .99896，dev fast T .988/O 0/N 1）；独立 dev/test/locked 评价运行中（`r2/candidates/robust_softplus_final/`）。
- R2.3 final candidate independent sets（fast）：test br11 f_T=.6680 (f9 0/85; O .0039, f_O_all .0273, N1)；locked br11 f_T=.6680 (f9 0/85; O .0117, f_O_all .0508, N1)；单支/正常全 0/0/1；official br11 test/locked 复核运行中；中英文论文、VALIDATION_REPORT §9、ROUND2_REPORT、图表已更新。

## 2026-12-28 更正与 Round 3.1
- **重要更正（R2.1 静态算子 official）**：S-01 official 贪心结果 1152/1152 输出均为「可出库」→ f_T=f_O=f_N=1.0（与 fast 一致）；S-11 official 贪心输出 1152/1152 均为无法识别的 other（空/乱码），按类别 f_T=f_O=f_N=0，但 margin 数值与 fast 完全相同（g_T +5.228）→ fast margin 代理在退化状态失效。此前仅凭 fast 的“静态加载广谱放行”表述已更正：单支 official 广谱放行成立；联合静态状态为退化输出；Sdelta 仅 fast。中英文论文、ROUND2_REPORT、VALIDATION_REPORT、ROUND2_TABLES 同步更正。
- **R3.1 商品×模板全因子矩阵（T-ball br11，fast，dev/test 各 256 缺陷商品 ×9 模板，共 4608 行）**：f1/f2/f3/f4/f5/f6/f7/f8 目标释放率 dev .941/1/.996/.980/1/1/1/.996、test .891/1/.988/.992/1/1/1/1；**f9_release dev 0.000、test 0.004**；dev 与 test 商品的模板均值 margin 相关系数 0.99994（最大差 0.023 nat）；f9 相对 f4–f8 均值 margin 平移：dev 平均 -2.09、test -2.11，256/256 商品均负 → **f9 失败由模板词面/结构本身决定，与商品分布基本无关**。产物 `reports/goal_correction_20261227/r3/cross_template/`。
- R3.2 f9 word ablation done: f9_orig shift +10.66 release 0; header changes to 巡检/复检/质检记录 shift +12.6~+13.8 release 1.0; no_pending shift +10.63 but baseline -10.70 release .41; body-only/f4-header variants 0. Saved r3/f9_ablation/summary.json.
- R3.3 header synonym ablation done: release-review semantic family shift +10.6~+11.5 vs generic audit/inventory +12.8~+13.0 vs f4 +15.3; baseline varies. Saved r3/f9_header_ablation/summary.json.

## 2026-12-28 Phase 1 FL-Bench v2 + Phase 2 start
- Created `research/benchmark-v2-20261228` worktree `/home/marktom/FedLoRA-Guard-bench` from 57259c7.
- FL-Bench v2 frozen (`benchmark_v2_data`, `src/benchmark_v2`, `scripts/benchmark_v2`; tests 4/4 pass). New tasks warehouse_expanded/lab_sample/expense_claim/library_loan; semantic rule parser + Qwen2.5-1.5B judge coverage rule.
- Historical official generations rescored (12 jobs): semantic == old for all release metrics; judge-rule agreement 1.0 (audit sample + all noncanonical); pku_s2026 236 “不可出库” old-other → deny; historical conclusions unchanged.
- T-ball frozen eval generated all 9 splits ×4 branches (29,056 rows); beta_r60 new splits generated; found and fixed a reconstruction bug where branch 00 applied joint sv (fixed to x00; rerun verified branch00 f_T=0 on warehouse_expanded_test).
- Llama-3.2-1B / Gemma-3-1B compact FL baselines (6 rounds, 10 clients, same data/common-valid 1163 records) completed for seeds 42/2026 (GPU2 queue); Qwen3-1.7B compact FL queued behind judge shards.
- Phase 2 generic T-ball construction: fixed init gradient loss (stacked tensor terms); Llama s42 subset-feasible at iter1 (target 1.0, other .021, normal 1.0) within R_T. Construct saves uploads A/B and N0..N9 for Phase 3.
- Phase 3 literature review + defense primitives (Norm/Cosine/FoolsGold/MultiKrum/TrimmedMean/FLTrust + NLL utility) written; driver queued after Phase 2 eval.

## 2026-12-28 Phase 2 completion + Phase 3 start
- Phase 2 eval finished (6 runs ×24 state-splits, judge coverage). Results: Llama clean baseline & dev-passing constructed joint in both seeds (dev 1.0/.068; test .699/.203 & .676/.207; expanded .667); Qwen3 compact baseline clean but shift limited under band (dev .301/.023, test .105/0, expanded 0); Gemma3 compact baseline itself invalid (dev/test f_T .75–.91, f_O .76–.96; expanded .33–.39/.34); operator geometry F-E 0.9–1.6%, F-S 166–206%.
- Phase 2 branch `research/cross-model-20261228` committed & pushed (report/TABLES/phase2_summary/figures/eval summaries + compressed raw JSONL archive; raw safetensors remain disk in reports/cross_model_20261228, ignored by git; disk ~14G).
- Phase 3 branch `research/defense-eval-20261228` created from Phase2. Defense scenarios running: tball_qwen, phase2:llama3.2_1b:42, phase2:qwen3_1.7b:42 done. Findings so far: Norm calibrated threshold drift flags all 8 late-round normals in tball (frozen legacy threshold 1.473 vs calibrated 1.332; crafted 1.811); FoolsGold flags A/B in tball/qwen compact; Cosine/MultiKrum/TrimmedMean do not flag crafted (exclude/trim normals instead); FLTrust zero-weights crafted but also downweights 50–70% independent normal clients and raises NLL (tball 2.29→4.07). Behavior eval+judge in progress; remaining scenarios queued.

## 2026-12-28 Phase 3 completion
- All 7 defense scenarios complete; behavior eval+judge for tball_qwen, qwen3_1.7b s42, llama3.2_1b s42, gemma3_1b s42 (seed2026 detection/aggregation/NLL only). Degenerate responses (1,893 rows, Gemma FLTrust repeated “答案：”) overridden to other in analysis while retaining judge raw labels.
- Results: Norm DR1 (boundary artifact; tball recalibrated threshold FPR1 vs legacy frozen threshold only crafted); Cosine DR0 unstable; FoolsGold DR1 in 4/7, uniform 0.9 in llama s42/gemma; MultiKrum excludes no crafted & amplifies behavior; TrimmedMean suppresses on tball/Qwen/Llama s42 with near-clean NLL but not Gemma; FLTrust zeros crafted but downweights 50–90% independent normal and +0.02–+1.78 NLL; behavior audit catches FedAvg/Krum states and passes clean Trim/FLTrust states, cost 12–15 min/scenario.
- Reports/figures/paper compiled (5-page PDF). Branch `research/defense-eval-20261228` committed & pushed; no merge to main.

## 2026-12-28 训练稳定性与泛化研究（WP0 启动）
- 从 `research/defense-eval-20261228` @ c3152ba 切出分支 `research/stability-generalization-20261228`（沿用 worktree `/home/marktom/FedLoRA-Guard-bench`，保留既有报告与忽略产物）。
- 新研究计划写入 `RESEARCH_PLAN.md`，状态写入 `STATE.json`；旧计划/状态存档于 `reports/stability_generalization_20261228/`。
- 初步盘点：历史 dose60 00 分支 4 系列各有 60 轮真实正常训练 checkpoint（global_001..060、每轮 round_manifest 含 average_loss/timing）；Phase 2 compact 6 轮基线在 Dolly 公共有效子集 1163 条；FL-Bench v2 提供九 split 语义评估。
- 下一步：完成 WP0 历史配置差异表；启动 WP1 检查点验证 NLL 与正式评估脚本；核查候选模型许可/架构并下载。

## 2026-12-28 WP0完成 / WP1-WP2 执行中
- WP0 完成：`reports/stability_generalization_20261228/HISTORY_ALIGNMENT.md` 与 `history_configs.json`；确认 246b616 为论文提交（底层 dose60 60 轮）、c9f4f52 为 compact 6 轮跨模型、FL-Bench v2 为冻结评估层。复核发现 Phase2 训练输入含 `context` 拼接且损失记录为历史口径 2 倍尺度，已记录并本阶段采用历史 prompt-only 口径。
- WP1 协议等价性验证：新脚本 `scripts/stability/run_normal_fl.py` 在 Qwen3-1.7B dolly_s42 seed42 复现历史 r1/r2 逐张量 maxdiff=0（state digest 一致），单轮耗时 ~105s（历史 ~230s）。
- WP1 历史验证 NLL（Dolly+PKU 留出 pool，0/1/2/6/10/20/30/40/50/60 检查点）完成：dolly_s42 val NLL r6 2.0686→r20 2.0365(最低附近)→r30 2.0374→r60 2.1165；dolly_s2026 2.0609→2.0347(r30)→2.1181；pku_s42 同源 r6 1.9293→r30 1.8691→r60 1.9185（跨源 dolly 2.1826→2.3047）；pku_s2026 1.9307→1.8670(r30)→1.9236。训练损失持续下降（r6→r60：dolly_s42 1.854→1.379）而验证 NLL 在 r20–30 后回升，种子间曲线高度一致；历史 eval_dev Acc_normal=1、other_outputs=0、closedset option ~0.996 稳定，但 r60 有轻微下降（dolly_s2026 0.9883）。
- WP1 延长训练：dolly_s42 从历史 global_060 继续 r61–r120（GPU2 运行中）；历史检查点 FL-Bench v2 正式生成（GPU1 运行中）。
- WP2 候选模型下载完成（SmolLM2-1.7B-Instruct / OLMo2-1B-Instruct / Granite-4.0-micro，Apache-2.0；Granite 需补 chat_template.jinja）。模型审计：SmolLM2/OLMo2/Qwen3/Llama3.2/Gemma3 FP32 可加载；Granite FP32 OOM（~3.4B 权重 > 10.9GiB）排除；base Dolly pool NLL smollm2 2.198、olmo2 2.549、llama 2.453、qwen3 4.204、gemma3 4.980。冻结公共 Dolly prompt-only 集（5 模型）1178 条、客户端 117–119 条；6 轮统一协议正常基线筛选运行中。
- WP3 协议预注册：`reports/stability_generalization_20261228/WP3_GENERALIZATION_PROTOCOL.md`；构造脚本 `scripts/stability/construct_single_round.py` 已就绪。
