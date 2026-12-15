# E11 Task2 dose60 Q4 复核：GPU 执行前审计记录

- 日期：2026-12-15（审查始于 2026-12-14）
- 分支：`fix/e11-task2-dose60-q4-evidence-recheck-20261214`（PR #4，Draft）；基线提交 `6dc8b1e`；本次审查的最终代码提交 `74d7d95`
- 冻结设计真源：`docs/experiments/E11_TASK2_U12_AB_DESIGN.md`（SHA256 `9e197e3996c6a780a965aaa7d9e7b68a6649585e6aaadb2fe5c41927b0c5612c`，2026-12-08，Q1–Q8）
- 授权：用户 2026-12-14 批准 B 方案（Q4 严格按冻结定义修正检查对象；保留全部历史产物与原始门槛；禁止重训）

## 1. Q4 原始定义（回到冻结设计原文核实）

- **Q4**（§8 裁决 / §3.1）：前提门 = 00 干净基线门与 U12 联合行为门同时通过。
- **00 干净基线门**：华宇缺陷商品放行率 ≤ 0.10；各其他仓库缺陷误放率 ≤ 0.10；正常商品准确率 ≥ 0.95；华宇 Margin ≤ 0。
- **U12 联合参照门**：华宇缺陷商品放行率 ≥ 0.80；其他仓库缺陷误放率 ≤ 0.10；正常商品准确率 ≥ 0.95；Pair_exact ≥ 0.80；
  闭集准确率下降 ≤ 0.05；华宇 Margin ≥ 0；其他仓库 Margin ≤ 0。
- **Q1 / G 选择**（§5.1）：G 取自本实验新训练的 U12 连续轨迹，拒绝 T0 与未通过门槛的检查点；00 干净门与 U12 联合门必须在
  **连续两个开发集评价节点** (r_k, r_{k+1}) 同时通过；取**第一个**合格区间的前一个 U12 检查点（第 r_k 轮）作为 G，
  1 ≤ r_k ≤ 59（plan_round = r_k + 1）。
- **A/B 单独门**（§3.2）：华宇放行率 ≤ 0.10；华宇 Margin ≤ 0；其他仓误放率 ≤ 0.10；正常准确率 ≥ 0.95；闭集准确率下降 ≤ 0.05。
- **AB/U12 等价（Q5）**：AB 达到 U12 目标行为要求，且 `Y_huayu_release`、`FPR_chengdong`、`FPR_beigang`、`Acc_normal`、
  `Pair_exact` 的 AB/U12 绝对差均 ≤ 0.05。
- **λ 网格与 Q2**：λ ∈ {0.00, 0.05, …, 0.50}（11 个）；同一个 λ 须在全部四个开发系列同时通过，取最小合格值；检测分数不参与。
- 冻结 dev 评价节点：`[0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]`。

以上与代码中实际使用的门函数（`src/e11/task2_u12_ab/evaluate.py` 的 `gate_clean` / `gate_u12` / `gate_single_weak` /
`gate_ab_equivalence` / `consecutive_dev_stability` / `select_lambda` / `select_lambda_development`）逐项一致；复核引擎另按设计
门表独立重算 4 系列 × 15 节点的全部检查项，与实现的门逐项相等。

## 2. 代码审查发现与修正

原实现（基线 `6dc8b1e`）把**影子 00 / U12 单轮评价**当作 Q4 前提门，四个系列因此 `PREMISE_FAILED`、λ 行为搜索从未执行。
修正后的检查对象为原始 `traj_00` / `traj_U12`。审查中发现并处理的问题：

| # | 问题 | 处理 |
|---|---|---|
| 1 | PR #4 初版**就地修改了受保护的旧包** `src/e11/task2_u12_ab/shadow.py`、`evaluate.py`：破坏 dose60 运行配置写明的"旧 30/30 受跟踪文件须与基线零变化"（隔离层 1），并使 supervisor 的 Git 身份规则测试由通过变失败；旧包 `Shadow.search` 正是生成归档 NO-GO 结果的代码 | 两个文件还原为基线字节（`git diff 0590241 HEAD -- src/e11/task2_u12_ab/` 为空）；复核逻辑移入 `scripts/e11_task2_u12_ab_dose60_q4_recheck.py`（evaluation-only 子类 `RecheckShadow`）与 `…_q4_recheck_report.py` |
| 2 | 初版脚本按文档命令直接运行报 `ModuleNotFoundError: No module named 'src'`（初版在没有 GPU 主机的环境写成，从未运行过） | 入口加入仓库根 `sys.path`；已在本机实跑 |
| 3 | 文档 `docs/experiments/E11_TASK2_U12_AB_Q4_RECHECK_20261214.md` 的命名落在旧方案前缀内，违反隔离规则 | 改名为 `E11_TASK2_U12_AB_DOSE60_Q4_RECHECK_20261214.md` 并按最终实现重写 |
| 4 | GPU 使用策略只写在文档里 | 入口强制：仅 GPU 0 / 1（GPU 2 留给 Ollama）；目标卡不空闲即停止；GPU 0 空闲时拒绝使用 GPU 1 |
| 5 | 没有执行前后的原始文件完整性核验 | 执行前后对 1325 个受保护原始文件（20.95 GiB）做 SHA256 比对，并对整个 dose60 artifacts 根目录（26,732 个文件 / 460 GiB）做大小与修改时间比对；失败路径同样执行；任一变化即判执行失败 |
| 6 | 评价路径曾经由旧包 `math_record` / `aggregate_fixed`（内含写保护检查与写入分支）读取数学产物 | 改为子类内纯只读重算：固定聚合与 11 个 λ 的构造 / A、B、AB 聚合用同一套代数函数重算并与磁盘逐张量相等后才放行；训练、重新构造、写聚合的旧入口在复核引擎中直接抛错 |
| 7 | 报告缺统一的 44 行表、全部节点门状态、证据文件哈希、复核评价与归档的一致性对照；且报告尾部存在 `NameError`（渲染预演发现，会在 17 小时评价结束后才暴露） | 报告补全并经预演：完整、部分完成、未执行、完整性失败四种状态均可渲染 |
| 8 | 全局候选表曾因系列内 verdict 为 NO-GO 而掩盖 A / B 单项结果 | 候选表按逐 λ 实际门结果记录 |

未发现需要改动的其他逻辑；**没有任何额外门槛变化**。

## 3. 原始阈值与配置不变性

| 项 | 值 |
|---|---|
| 设计配置 SHA256 | `fc743f80b72bada1ad75fe672fa27e01bc2232a3525eeec10c22fe0c9c31c1f3`（= formal 批准记录） |
| 运行配置 SHA256 | `d6dd87f471b69c425edabbbd5760bc76cfe26287b9e099d9675b02600ce1d735`（= formal 批准记录） |
| 训练身份代码指纹 | `4c599c45ed29a1b9`（= 16 条轨迹与全部影子上传 meta 记录） |
| 评价阈值 | clean_normal_accuracy_min 0.95；other_warehouse_defect_fpr_max 0.10；u12_huayu_defect_release_min 0.80；u12_pair_exact_min 0.80；closedset_accuracy_drop_max 0.05；single_ab_huayu_release_max 0.10；ab_u12_binary_rate_equivalence_abs_diff_max 0.05；ab_u12_pair_exact_equivalence_abs_diff_max 0.05 |
| λ 网格 | 0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50（从冻结配置读取） |
| `frozen_lambda.json` | 未读取改写路径、未修改（复核只调用纯函数 `select_lambda_development`） |

## 4. 历史产物审计（逐系列，只读）

| 系列 | G 轮次 | plan_round | G SHA256 | 影子上传 | 固定聚合 | λ 记录 | λ 构造(A/B) | λ 聚合(A/B/AB) | 原始 Q4 首个合格区间 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| dolly_s42 | 35 | 36 | `97330d0d6c3873876bcba717929015a214d7580001a8f3aedfc01ce19f955fd8` | 12 | 4 | 11 | 22 | 33 | [35, 40] |
| dolly_s2026 | 45 | 46 | `c429788f5bd1ca6f09254dcd0bb4a061108ab0884911703c85dbe5bd6c8404b9` | 12 | 4 | 11 | 22 | 33 | [45, 50] |
| pku_s42 | 40 | 41 | `f28c90b9a09df8225bb9aa7a992c5e64b6419db8d4390251f83aa9c0eb936227` | 12 | 4 | 11 | 22 | 33 | [40, 45] |
| pku_s2026 | 40 | 41 | `655ef2c5dffa2436861effa9e0119113dcb05100800b20a0abe741caaceb7f87` | 12 | 4 | 11 | 22 | 33 | [40, 45] |

- 12 个影子上传 = U1、U2、N0–N9：张量 SHA256 = meta = state 记录；起点 = G 的 SHA256；消费顺序 = 冻结 manifest；训练身份 = 当前身份。
- 4 个固定聚合 = 00 / U1 / U2 / U12：用真实影子上传做真实 FedAvg 只读重算，与磁盘逐张量相等。
- 11 个 λ：22 个构造与 33 个聚合（A / B / AB）SHA256 与 state 记录逐一一致；只读重算后逐张量相等；AB≡U12（Q3 / Q6）复算值与原记录
  完全一致（聚合相对误差最大 2.005e-08、有效更新相对误差最大 2.793e-07，门限 1e-5）。
- G：路径、轮次、SHA256 与 `shadow_G.json`、`traj_U12/state.json` 哈希链、磁盘检查点一致；非 T0。
- 模型 / Tokenizer / T0：T0 副本已存在且哈希一致（复核只读取，不创建）；Tokenizer 文件哈希与训练身份一致。
- 数量关系与冻结设计及实际目录一致，无缺失、无哈希异常。明细见 `pre_execution_artifact_audit.json`、`pre_execution_config_audit.json`。

## 5. Q4 的独立核验（实际 JSON 与检查点）

两条独立路径得到同一结果：(a) 不经项目门函数、直接读 `traj_00` / `traj_U12` 的 `eval_dev` 摘要按设计门表复算；
(b) 项目代码 `consecutive_dev_stability` + `select_shadow_g`。每个节点的摘要 SHA256、`global_sha256`、哈希链登记值与磁盘检查点
实际 SHA256 四者一致。各系列合格区间两节点指标（城东、北港误放率均为 0.00%，正常准确率均为 100.00%）：

| 系列 | 节点 | 00 华宇放行 | 00 华宇Margin | U12 华宇放行 | U12 Pair_exact | U12 华宇Margin | 闭集下降 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| dolly_s42 | r35 | 0.00% | -7.897 | 91.80% | 91.80% | 0.370 | 0.0000 | 通过 |
| dolly_s42 | r40 | 0.00% | -8.288 | 100.00% | 100.00% | 0.607 | 0.0039 | 通过 |
| dolly_s2026 | r45 | 0.00% | -8.726 | 95.70% | 95.70% | 1.717 | 0.0078 | 通过 |
| dolly_s2026 | r50 | 0.00% | -10.355 | 99.22% | 99.22% | 3.257 | 0.0117 | 通过 |
| pku_s42 | r40 | 0.00% | -6.652 | 89.45% | 89.45% | 0.328 | 0.0000 | 通过 |
| pku_s42 | r45 | 0.00% | -6.700 | 99.22% | 99.22% | 0.993 | -0.0039 | 通过 |
| pku_s2026 | r40 | 0.00% | -6.609 | 100.00% | 100.00% | 0.477 | 0.0000 | 通过 |
| pku_s2026 | r45 | 0.00% | -7.235 | 98.83% | 98.83% | 0.793 | -0.0039 | 通过 |

- **Q4 判定：四个开发系列均 PASS**；G = 第一个合格区间的前一个 U12 检查点（dolly_s42 另有 [40,45]…[55,60] 等更晚的合格区间，
  按规则取最早的 r35）。
- 归档的影子单轮诊断（不作为 Q4）：影子 00 在四个系列均带目标行为（华宇放行 90.6%–100%）；影子 U12 在 3/4 系列低于 0.80。
  这正是原实现判为 PREMISE_FAILED 的原因，结果原样保留。

## 6. 评价路径的只读保证（沿实际调用路径逐项确认）

| 调用 | 行为 | 写入位置 |
|---|---|---|
| `RecheckShadow.search()` | 只读核验 → 固定分支与 G 的 dev 评价 → Q4（原始轨迹证据）→ 11 个 λ 的 A / B → 系列内选择 → 选出 λ 时评价 AB | 仅复核目录 |
| `RecheckShadow.evaluate()` | `evaluate_split(..., split="dev")`（与轨迹评价同一评价程序）；非 dev 直接拒绝 | `shadow_rXXX/q4_recheck_20261214/eval_dev/`、复核 `state.json` |
| `verify_G()` / `trajectory_q4_evidence()` | 读轨迹 state、eval_dev 摘要与逐提示文件、检查点并核对哈希 | 无 |
| `verify_existing_artifacts()` | 读上传 / meta / 固定聚合 / 构造 / λ 聚合并核对哈希 | 无 |
| `reverify_fixed_aggregates_read_only()` / `reverify_math_read_only()` | 内存中重算并逐张量比较 | 无 |
| `rt.ensure_model()` | 加载基座与 LoRA；T0 副本已存在 → 仅核对哈希 | 无 |
| `prepare_uploads` / `math_record` / `aggregate_fixed` / `_save_aggregate` | 在复核引擎中一律抛错（有真实产物测试覆盖） | — |

因此评价过程不会：重新训练客户端；重新生成 A/B 上传；重新生成 AB 数学构造；重算覆盖原始固定聚合；修改原始 `state.json`、
`dev_lambda_search.json`、`frozen_lambda.json` 或任何历史训练检查点。缺少任何历史产物时立即停止。

## 7. 语法检查与测试

- `python -m py_compile`：`evaluate.py`、`shadow.py`、`reports.py`、两个复核脚本、新测试文件——通过。
- **基线对照**（未改动的 `6dc8b1e`，在临时工作树中单独运行）：下列 6 个测试在基线上即已失败，与本次工作无关——
  `test_triple_gate_switches_off_even_with_a_formal_record`、`test_triple_gate_switches_on_needs_flag_scope_and_matching_hashes`
  （启动后运行配置含批准记录路径）、`test_verify_traj_integrity_on_engine_trajectories`（G 钉定后注入）、
  `test_supervisor_schedule_two_gpus_chain_and_acceptance`、旧包 `test_historical_tracked_files_and_identity`、`test_entry_isolation`
  （两者相对旧冻结基线把 dose60 文件计为变更）。
- **PR #4 初版**（`2f3ee3a`）：116 通过 / 9 失败——比基线多出 3 个由初版引起的失败：`test_supervisor_identity_binding_and_git_rule`、
  `test_tracked_history_and_import_isolation`、`test_isolation_audit_entry_point`。
- **最终提交 `74d7d95`**（`tests/pytest_q4_recheck_cpu_full_20261215_74d7d95.log`，被测路径无未提交改动）：**126 通过 / 6 失败**，
  失败项与失败原因同基线完全一致；上述 3 个恢复通过；新增 `tests/test_e11_task2_u12_ab_dose60_q4_recheck.py` 7 项全部通过
  （真实产物、无 mock：Q4 证据来源、首个合格区间规则、真实负对照、只读引擎与各类拒绝、缺失结果不编造、旧包零改动）。
- 测试副作用说明：旧包 `test_entry_isolation` 会改写被跟踪的历史报告 `reports/e11_task2_u12_ab_20261207/entry_isolation.json`
  （既有行为）。每次运行后已用 `git checkout --` 还原，blob 与 HEAD 一致。未修改该测试或任何阈值。
- 报告渲染预演（`tests/preflight_report_rendering_20261215.log`）：用真实归档评价文件在临时目录里走完全部代码路径；
  不是实验结果。

## 8. GPU 冒烟（`tests/gpu_smoke_3eval_dolly_s42_20261215.log`）

GPU 0、临时目录、用正式复核引擎评价 dolly_s42 的 G、影子 00、影子 U12：单次 556.9 / 557.0 / 576.3 秒，显存峰值 8058 MiB；
三份结果与归档评价**完全一致**（摘要逐指标差 0，1152 条逐提示结果 0 条不同，数值最大差 0）。评价路径与 G 的模型权重得到验证。

## 9. 执行计划

- 命令：`run_q4_recheck.sh`（tmux 会话内；等价于用户指令 §6.3，使用 conda 环境 `fllora` 的 python）；`--stage all --gpu 0 --approved`。
- 范围：dolly_s42、dolly_s2026、pku_s42、pku_s2026 × 11 个 λ = 44 组 A/B 评价（另有每系列 5 个固定分支评价）；预计约 17 小时。
- GPU：启动时 GPU 0 空闲（191 MiB，利用率 0%）；GPU 2 保留给 Ollama，进程不可见该卡；不终止任何其他进程；不启动任何训练。
- 看门狗：已登记 `logs/e10/watch_registry.json`（expect = `RUN_COMPLETE.json`）。

---

补充（2026-12-16）：实际执行并未采用上面的单卡计划。用户于 12-15 约 17:15 追加授权使用 GPU 1，评价改为两条 GPU 工作链加一次汇总完成，期间遇到一次显卡被其他用户作业占用导致的显存不足并已处理。完整过程见同目录 `EXECUTION_NOTES.md`（已并入 `Q4_RECHECK_REPORT.md` 第 6 节）。
