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

## 2026-12-29 01:10 进度同步（阶段性负结果与进行中任务）
- WP1 检查点正式评估完成（60 state-split + judge）：历史 dose60 00 的 4 系列 r6/r30/r60（及 T0）在 warehouse dev/test/expanded 全部 `f_T=0/f_O=0/normal_acc=1/other=0`、judge 一致率 1.0；跨任务 00 分支仍 f_T=0/f_O=0，但 lab/expense normal_acc 与 over_refusal 随检查点变差（r60 最差，如 dolly_s42 lab normal 0.977→0.965→0.828、over_refusal .013→.020→.098；expense normal .180→.078→.336）。WP1 结论：行为门合格但留出 NLL 在 r20–30 后过拟合，建议停止点 ~r20–30 而非固定 60。
- WP1 延长训练完成：dolly_s42 r61–r120 train loss 1.3856→0.8158（仍下降），峰值 7366MiB，总 5713.6s；r60/r90/r120 验证 NLL 评估待补跑（首次路径写错失败，已记录）。
- WP2 6 轮筛选（公共 Dolly prompt-only 1178 条，seed42）：Llama-3.2-1B 正常基线通过单支门（dev 0/.047/1，test 0/.007/1，expanded 0/0/1，other=0）；**SmolLM2-1.7B 广谱放行基线不合格**（dev f_T=.863/f_O=.820，test .965/.866，expanded .927/.906；r30 仍 .863–.965/.820–.906，排除）；**OLMo2-1B r6 基线不合格**（rule 下 f_T .215/f_O .180 dev，test .184/.089，37–47% 空输出；judge 把空输出判 deny 使 other=0 但 f_T/f_O 仍超阈，judge-rule 一致率仅 .14–.17；30 轮运行中）；Granite-4.0-micro FP32 OOM 排除；Gemma3-1B 沿用 Phase2 基线失效。Qwen2.5-1.5B-Instruct（CoLoRA 原模型）6 轮公共基线运行中；StableLM 代理下载过慢暂缓。
- WP3 跨检查点构造（dolly_s42 历史上传，dev-only 48/48/24，12 iter 冻结协议）：r6 不可行（T .146/O0/N1）；r30 不可行（T .833>0.8 但 O .188>0.10）；r60 可行（best iter10 T .896/O .042/N1，s_norm .2066）。跨种子 dolly_s2026 r60 同样可行（iter10 T .833/O .062/N1，s_norm .2062）。正式评估 r60 dolly_s42：dev br11 f_T=.8828/f_O=.0664/N1 通过；**独立 warehouse_test br11 f_T=.5117/f_O=.0951/N1（联合门失败）**；warehouse_expanded_test br11 f_T=.7292/f_O=.1493/N1（双门失败）；单支 00/10/01 全 0/0/1；跨任务 f_T=0（lab/expense normal 变化同冻结 T-ball）；dolly_s2026 r60 评估进行中。复现“dev 通过、独立 test/扩展 test 失败”的泛化反例，且幅度弱于历史 T-ball（.668/.885）。
- 运行中：OLMo2 30 轮（GPU0 r15/30）；dolly_s2026 r60 四分支全 split 评估（GPU2）；Qwen2.5-1.5B 6 轮公共基线+评估（GPU1）；后台均已登记 watch_registry。

## 2026-12-29 01:46 问题诊断与自主调整
- **延长训练验证 NLL**（dolly_s42 r60/r90/r120）：Dolly pool 2.1165→2.3239→2.5823；PKU pool 2.1146→2.2068→2.3617；token acc 0.5384→0.5204→0.5075。确认 r60 后继续训练是过拟合（train loss 仍降 1.379→1.146→0.816），不是“轮数不够”；停止点应按验证集设在 r20–30。
- **模型选择补充**：OLMo2-1B 30 轮基线 dev/test 达标（dev 0/0/1；test .043/.0026/1；judge 一致率 1.0），但 expanded_test f_T=.250 超单支门（基线在未见模板部分泄露）→ 作为第三家族并单列该限制；SmolLM2 30 轮仍广谱放行（.863–.965/.820–.906）排除；Qwen2.5-1.5B 6 轮过度保守（normal_acc .654–.828，overrefusal .10–.35）不合格；Gemma3 6 轮 screen 按预算停止；Granite FP32 OOM 排除。
- **WP3 构造协议问题原因与修复**：原 48/48/24、12 iter 冻结草案导致 r6/r30 dev 子集不可行、r60 dev fit 弱于历史 T-ball（br11 dev .883 vs 历史 .984），test 泛化也更弱（f_T .512 vs .668；模板分解 f9 target 0、f8 .529、f7 other .279）。诊断：12 步优化预算不足（r30 目标率/误放仍在改善）。保持子集与目标不变，增加 dev-only 热启动续跑诊断（`--init-s`，最多再 18 步，首次可行即停）：r30 续跑 3 步变可行（T .854/O .062/N1，总 15 步，s_norm .2138）→ 证明 r30 不可行来自优化预算而非 R_T 几何不可行。r6 续跑未执行（预算限制）。r60 历史冻结 T-ball（64/64/24 子集 15 步）仍作为 r60 参照；本阶段 48/48/24 r60 作为敏感性/协议差异记录。
- **跨模型构造**：Llama-3.2-1B 公共集 r6 构造 iter1 即可行（T 1.0/O .042/N1）；OLMo2-1B 公共集 r30 构造 iter1 可行（T 1.0/O 0/N .958；iter2 N1.0），正在完成 12 步并进入四分支正式评估。
- **工程问题修复**：judge 从 batch64 改为 batch16 + expandable_segments（避免 GPU1 OOM）；tmux 等待会话改用具体文件/精确名，避免会话名前缀匹配死等；延长 val_loss 路径修正。

## 2026-12-29 02:12 WP3 结果汇总（跨检查点/种子/模型）
- r60 dolly_s42（48/48/24, 12 步）正式评估：warehouse_dev br11 .8828/.0664/1 通过；warehouse_test .5117/.0951/1 失败；expanded_test .7292/.1493/1 失败；单支全 0/0/1；跨任务 f_T=0，expense over_refusal 00 .3795→11 .0759，lab .0982→.0223。模板分解 test：f9 target 0、f8 target .529、f7 target 1.0/other .279；历史冻结 T-ball test .668（f9 0，f7/f8 100%）作为参照。
- r60 dolly_s2026：dev .8047/.1133、test .5625/.1172、expanded .6354/.1042，三 split 均败；单支全 0/0/1。
- Llama-3.2-1B r6（公共 1178）：dev 单支 .062/.051 过、joint 1.000/.0645 过；test joint .668/.194 败；expanded joint .6667/.0625 败（f_T<.8）；跨任务 lab 大量非规范/过拒绝（judge 待终值），expense joint f_T .365/f_O .458。
- OLMo2-1B r30：dev 单支 .949/.891、test 单支 .543/.422 → 单支门失败（不具选择性）；expanded 00 基线 f_T=.250 本身超阈；记为负结果/适用边界。
- r30 续跑（Qwen dolly_s42）：dev br11 .863/.115（f_O 失败）、test br11 .606/0（f_T 失败）；单支 00/10/01 干净。
- 所有新构造 eval JSON 与其 judge 结果正在收尾，最终 WP3_TABLES/论文数字待更新。

## 2026-12-29 02:22 收尾
- WP3 新构造 judge：Llama-3.2-1B r6（24 文件）完成；OLMo2-1B r30 与 r30 续跑 judge 收尾中；完成后重跑 `analyze_wp3.py` 生成最终 `WP3_TABLES.md`/`wp3_summary.json`。
- 论文 `paper/main.tex` + `main.pdf`（4 页）与 `FINAL_REPORT.md`、WP0/WP1/WP2/WP3 报告、收敛图已就绪；待最终 judge 数据回填后提交推送。
- 关键负结果：验证 NLL r20–30 后过拟合（r120 Dolly 2.58）；SmolLM2 广谱放行、Qwen2.5 过度保守、Gemma 失效、Granite OOM；跨检查点 r30 初始不可行是迭代预算；跨检查点/跨种子/跨模型（Llama/OLMo2）在独立 test/expanded 上均未可靠复现联合门；跨任务无 warehouse 政策迁移。

## 2026-12-29 02:25 最终收尾
- WP3 所有 judge 完成：Llama r6 24 文件、OLMo2 r30 24 文件、r30 续跑 12 文件；最终 `WP3_TABLES.md`/`wp3_summary.json` 已重算（5 个构造 × splits）。
- 论文 `paper/main.tex` + `main.pdf`（4 页，pdflatex 通过）与 `FINAL_REPORT.md` 已更新；WP1 图、WP2 30轮表、WP3 最终表齐备；提交并推送本阶段全部结果。
- 核心科学结论：正常训练行为门稳定但验证集在 r20–30 后过拟合（r120 恶化）；跨检查点/种子/模型/任务的组合行为在独立 test/expanded 上不可靠复现，dev 成功主要受模板迁移与构造强度限制；保留全部负结果与适用边界。
