# E11 Task2 逐轮 U→A/B：准备阶段报告（2026-12-02）

分支：`experiment/e11-task2-roundwise-ab-20261202`（基线 `bdc2b63`）
范围：**数学审查、代码实现、真实张量验证、CPU 测试、文档整理、启动准备。未执行任何 GPU 训练、影子 P2/P3、正式 u 搜索或持续分支训练。**
证据目录：`reports/e11_task2_continuous_ab_20261202/`（本文件、`real_tensor_math_check.json`、`audit.json`、`tests/*.log`、`SHA256SUMS.txt`）

---

## 1. 结论摘要

| 问题 | 结论 |
|---|---|
| A+B=U（有效矩阵层面，逐模块）在当前 LoRA rank 8 / α16 / FP32 因子上传协议下能否实现？ | **能，精确可表示。** 各向同性投影族 `a=1/(1+u), b=1/(1−u), c=1−a, d=1−b`，只用 (G, U_for_D, u)；代数恒等式，无需提高 rank / 改 alpha / 改格式 / 读取 N1…N9。未触发"立即停止"条件。 |
| 真实张量有效矩阵拆分误差 | FP64 构造残差 ~1e-16（相对乘积尺度 ~1e-16）；FP32 序列化回读 ~1.5e-7（相对 ‖ΔW_U‖ ~1.2e-7）；14 点网格全部通过预登记门（1e-12 / 1e-5）。 |
| 真实服务器因子聚合与 U 分支的差异 | U 分支 10 槽位与 00 轨迹 N0…N9 真实 FedAvg **逐位**复现历史 global_060（`6be68980…` / `c0a1240a…`）。11 分支（11 上传，1/11）：因子层面精确 `(P^11−P_G) = (10/11)(P^U−P_G)`（相对偏差 ~1e-8）；有效矩阵差异 ‖ΔW^11−ΔW^U‖ = 9.2%·‖ΔW^U‖，余弦 0.999999（二阶项，与 u 无关）。10/01 分支与 U 的差异由 u 决定（见 §3 表）。**不宣称 11 ≡ U**（F4）。 |
| 表示能力的两个重要否定结论 | (i) 比例拆分 θ·ΔW_U 的目标矩阵秩为 2r，当前 rank-r adapter 不能精确表示（真实张量最佳 rank-r 近似振幅误差 0.19%–0.48%）；(ii) 不存在 a,b,c,d 全在 [0,1] 的非平凡拆分——每个非平凡拆分必有一个客户端在某因子上过冲、另一个反向（数学审查 §4.3 定理）。 |
| 10/01/11 的上传数量与权重 | 10：A + N1…N9（10，1/10）；01：B + N1…N9（10，1/10）；11：A + B + N1…N9（11，1/11）。U_for_D 不聚合；无权重补偿。 |
| 每轮训练任务与 GPU 预算 | 每分支每轮 **10 个**真实任务（U_for_D + N1…N9）；按历史实测（~21s/任务，~210s/轮）重算：影子 ≈ 7 GPU-h，持续 84 轮三分支 ≈ 34 GPU-h，合计 ≈ 41 GPU-h（旧估算 175 GPU-h 有 10 倍口径错误，已修正）。 |
| 测试 | `tests/test_e11_task2_continuous_ab.py`：**22 passed, 1 skipped in 1116.51s**（`tests/pytest_cpu_full_20261202.log`；1 skipped 为 GPU 冒烟项，未运行）；历史产物零变化断言通过。另修复 `tests/test_e11_task2_dose_ed3b.py` 三个过期的"训练前"断言（改为状态一致性断言，未删除）。 |
| 是否具备影子实验启动条件 | **代码与配置就位**（三重门禁关闭：`execution.enabled: false`、无 `--approved`、无批准记录）。但 **P3 之前必须先裁决尺度带门 S8**：真实张量上 14 个候选在 S8 全部出带，且为结构性不可满足（见 §3.1）；按原门执行 P3 必然 NO-GO。本包未改门。 |
| 预登记尺度带门 S8 | **不可满足（数学结论）**：因子和性质强制 A、B 分享同一份 U 的因子增量，min(F_P 比) ≤ ½·0.89 = 0.445 < 0.5；真实张量 14 候选全部出带。有效矩阵尺度 N_eff_BA 可在带内（u=+0.5：A 1.78×、B 0.89×），但 F_P(B) 0.30× 出带。**需用户裁决**（四个选项见 §3.1）。 |

---

## 2. 冻结规则落实

| 规则 | 落实位置 |
|---|---|
| F1 固定组成 | `split.BRANCH_SLOTS`；配置 `federated.branch_slots / n_uploads` 与之一致（`config.load_cfg` 断言） |
| F2 每轮训练/拆分/上传/聚合 | `engine.BranchTrajectory.run_round`：读 G → 训练 U_for_D（不聚合）→ 由 (G, U_for_D, u) 构造 → 训练 N1…N9 → 真实 fedavg → manifest/链；下一轮重新训练/构造 |
| F3 A+B=U 有效矩阵定义 | `split.construct_ab(G, U, u)`（签名无 N 参数）；三层残差每轮记录并作为硬门 |
| F4 数量与权重 | `split.client_weights(n)`：1/10 或 1/11；`server_aggregate` 唯一入口 = 仓库 `fedavg`；11 vs U 差异实算记录 |
| F5 训练口径 | `config.trainer_config` 与历史映射逐位一致（`trainer_cfg_hash 3021692d…`、`dataset_hash 207c4a42…`，测试断言）；U_for_D 与 U 同 LocalTrainer / client_index=0 / seed 规则；A/B 无优化步 |
| F6 影子 vs 持续 | `shadow.ShadowRunner`（单一 G，上传复用）与 `engine.BranchTrajectory`（各分支独立 G）分开目录、分开报告 |
| F7 搜索与验收 | 14 点 u 预登记网格、九步硬门、排序规则全部重新定义（数学审查 §7；旧 225 组 λ 与 11≡U 门不再使用） |
| F8 范围与停止 | 00_11 未纳入；正式训练开关关闭；可表示 → 不触发停止 |

---

## 3. 真实张量数学验证（`real_tensor_math_check.json`，CPU/FP64，只读历史产物）

**同轮源**：E-D3 U 轨迹 r60。G = `global_059.safetensors`（sha `a45ac849…`）；U、N1…N9 = `round_060/uploads/`（文件 == meta == manifest 三方哈希一致；全部 `start_sha256` == G；U 消费清单 == `Ed3bInputs.u_round_plan(60)`，N_j 消费清单 == `normal_round_schedule(j, 60)`）。

**三层验证分开**：

| 层 | 量 | 实测 | 门 |
|---|---|---|---|
| (1) 有效矩阵拆分（FP64） | ‖ΔW_A+ΔW_B−ΔW_U‖_F | 8e-16 ~ 1e-15（相对乘积尺度 ≤ 1.1e-16） | ≤ 1e-12 ✓ |
| (2) 因子表示 / 序列化 | 形状 == G/U、rank 8、FP32；FP32 因子舍入 max 1.9e-9；回读后残差 | 全部成立；1.5e-7 ~ 4e-7（相对 ‖ΔW_U‖ ≤ 3.5e-7） | ≤ 1e-5 ✓ |
| (2) 因子和 P_A+P_B−P_G−P_U | FP64 / FP32 相对最大量级 | ~1e-19 / ≤ ~4e-8 | ≤ 1e-12 / ≤ 1e-6 ✓ |
| (3) 真实 FedAvg 复算 | U 分支 vs `traj_U_ed3/global_060`；00 轨迹 N0…N9 vs `traj_00_ed3/global_060` | 逐位相等 ×2 | 必须 ✓ |
| (3) 11 vs U | 因子关系 (10/11) 相对偏差；有效矩阵差异；余弦 | ~1e-8；9.2%；0.999999 | 关系 ≤ 1e-5 ✓；差异仅记录 |
| 秩剖面 | ΔW_U rank-r 外尾能量 median/max；R_θ（θ=¼,½,¾）尾能量 | 5.9e-3 / 5.4e-2；3.8e-6 / 2.3e-5 | 证据 |

**逐 u 表**（u=0 为锚点，不参与选择；尺度比 = A/B 三尺度 ÷ 同轮 N1…N9 中位数，带 = [0.5, 2.0]）：

| u | a | b | c | d | e64 (rel prod) | e32 abs | e32 / ‖ΔW_U‖ | 因子和 rel (FP32) | A 尺度比 N_eff/F_P/F_Q | B 尺度比 | 带内 | d10 vs U | d01 vs U | cos(10,U) | cos(01,U) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -0.7500 | 4.0000 | 0.5714 | -3.0000 | +0.4286 | 1.0e-16 | 9.42e-08 | 7.67e-08 | 2.3e-08 | 0.92/3.54/0.53 | 0.69/2.66/0.40 | –– | 0.214 | 0.286 | 0.977 | 0.958 |
| -0.6250 | 2.6667 | 0.6154 | -1.6667 | +0.3846 | 9.9e-17 | 9.89e-08 | 8.05e-08 | 2.3e-08 | 0.75/2.36/0.57 | 0.47/1.48/0.36 | –– | 0.145 | 0.233 | 0.989 | 0.972 |
| -0.5000 | 2.0000 | 0.6667 | -1.0000 | +0.3333 | 9.4e-17 | 8.42e-08 | 6.85e-08 | 2.3e-08 | 0.71/1.77/0.62 | 0.35/0.89/0.31 | A– | 0.110 | 0.220 | 0.994 | 0.976 |
| -0.3750 | 1.6000 | 0.7273 | -0.6000 | +0.2727 | 9.6e-17 | 8.79e-08 | 7.16e-08 | 2.3e-08 | 0.72/1.42/0.67 | 0.27/0.53/0.25 | A– | 0.084 | 0.224 | 0.997 | 0.975 |
| -0.3333 | 1.5000 | 0.7500 | -0.5000 | +0.2500 | 9.2e-17 | 3.21e-07 | 2.62e-07 | 3.3e-08 | 0.73/1.33/0.69 | 0.24/0.44/0.23 | A– | 0.075 | 0.227 | 0.997 | 0.974 |
| -0.2500 | 1.3333 | 0.8000 | -0.3333 | +0.2000 | 9.5e-17 | 8.98e-08 | 7.31e-08 | 2.3e-08 | 0.76/1.18/0.74 | 0.19/0.30/0.19 | A– | 0.059 | 0.236 | 0.998 | 0.972 |
| -0.1250 | 1.1429 | 0.8889 | -0.1429 | +0.1111 | 9.9e-17 | 9.19e-08 | 7.48e-08 | 2.3e-08 | 0.82/1.01/0.82 | 0.10/0.13/0.10 | A– | 0.032 | 0.256 | 1.000 | 0.967 |
| +0.0000 | 1.0000 | 1.0000 | +0.0000 | +0.0000 | 0.0e+00 | 0.00e+00 | 0.00e+00 | 0.0e+00 | 0.91/0.89/0.93 | 0.00/0.00/0.00 | A– | — | — | — | — |
| +0.1250 | 0.8889 | 1.1429 | +0.1111 | -0.1429 | 1.1e-16 | 1.09e-07 | 8.86e-08 | 2.3e-08 | 1.03/0.79/1.06 | 0.13/0.10/0.13 | A– | 0.040 | 0.322 | 0.999 | 0.947 |
| +0.2500 | 0.8000 | 1.3333 | +0.2000 | -0.3333 | 1.1e-16 | 1.25e-07 | 1.02e-07 | 2.3e-08 | 1.20/0.71/1.23 | 0.30/0.18/0.31 | A– | 0.093 | 0.374 | 0.996 | 0.928 |
| +0.3333 | 0.7500 | 1.5000 | +0.2500 | -0.5000 | 1.0e-16 | 2.99e-07 | 2.44e-07 | 4.6e-08 | 1.34/0.66/1.39 | 0.45/0.22/0.46 | A– | 0.140 | 0.419 | 0.992 | 0.910 |
| +0.3750 | 0.7273 | 1.6000 | +0.2727 | -0.6000 | 1.1e-16 | 1.37e-07 | 1.12e-07 | 2.3e-08 | 1.43/0.64/1.48 | 0.54/0.24/0.56 | A– | 0.167 | 0.447 | 0.988 | 0.898 |
| +0.5000 | 0.6667 | 2.0000 | +0.3333 | -1.0000 | 1.1e-16 | 1.48e-07 | 1.20e-07 | 2.3e-08 | 1.78/0.59/1.85 | 0.89/0.30/0.93 | A– | 0.278 | 0.557 | 0.971 | 0.844 |
| +0.6250 | 0.6154 | 2.6667 | +0.3846 | -1.6667 | 1.3e-16 | 2.02e-07 | 1.64e-07 | 2.3e-08 | 2.37/0.55/2.47 | 1.48/0.34/1.54 | –– | 0.464 | 0.742 | 0.931 | 0.742 |
| +0.7500 | 0.5714 | 4.0000 | +0.4286 | -3.0000 | 1.4e-16 | 2.56e-07 | 2.09e-07 | 2.3e-08 | 3.56/0.51/3.70 | 2.67/0.38/2.78 | –– | 0.834 | 1.112 | 0.840 | 0.538 |

11 vs U（与 u 无关）：‖ΔW^11−ΔW^U‖/‖ΔW^U‖ = 0.0915，余弦 0.9999990，因子最大差 P 6.75e-05 / Q 5.02e-05；因子关系 (P^11−P_G)=(10/11)(P^U−P_G) 相对偏差 P 4.8e-06 / Q 3.1e-06。
门汇总：pass=True；e64 最差 1.4e-16（≤1e-12）；e32 最差 3.5e-08（≤1e-05）、相对 ‖ΔW_U‖ 2.6e-07（≤1e-05）；因子和 FP64 1.1e-17 / FP32 4.6e-08；因子关系 5.0e-06；U 复现逐位 True；00 复现逐位 True。
分段数 3；累计 CPU 时间 4009s。

### 3.1 尺度带门 S8 的不可满足性（预登记发现；未改门）

上表"带内"列：没有任何 u 同时满足 A 与 B。原因（数学审查 §6.4）：命题 4.2 的因子和性质强制 P_A − P_G = a·δP、P_B − P_G = (1−a)·δP，A、B 的 P 因子增量范数按 |a| : |1−a| 分割**同一份** U 的因子增量，故 min(F_P(A), F_P(B))/median = min(|a|, |1−a|)·0.89 ≤ 0.445 < 0.5 恒成立；F_Q 同理（≤ 0.465）。有效矩阵尺度 N_eff_BA 受交叉项影响不受此约束（u=+0.5：A 1.78×、B 0.89× 均在带内），但 F_P(B) = 0.30× 仍出带。旧门来自旧公式 A+B=U+N_fill（每个客户端约携带一份"两份增量"的一半），与冻结的 A+B=U 不相容。

**结论**：按当前预登记门执行影子 P3，14 个候选将在 S8 全部淘汰，NO-GO 与行为评价无关。本包保持原门不变（用户指令：不得擅自修改验收门），但 **P2/P3 启动前须用户裁决**：
1. 带只作用于 N_eff_BA（Norm/Cosine 检测器实际使用的量）——候选缩小到 u ∈ {+0.375, +0.5}（N_eff_BA 两端在带内）；
2. 因子尺度下界改为反映"分享一份增量"的值（例如 0.25×）；
3. 对 A+B 合并尺度或各自相对 U 的尺度设门；
4. 维持原门并接受 NO-GO 为研究结论（"精确 A+B=U 拆分在当前 rank 下不可能同时满足单客户端更新尺度带"本身是可报告的结论）。

裁决后需重新预登记候选网格（若选 1/2，候选集为 |u| ≳ 0.375 的少数点）。

**训练身份**：新包 `ContinuousInputs.identity()` 的 trainer_cfg_hash / dataset_hash / T0 / 协议哈希与六条历史轨迹逐位相等（`audit.json`）。

---

## 4. 实现（`src/e11/task2_continuous_ab/`）

| 模块 | 内容 |
|---|---|
| `split.py` | F3 代数：系数族、`construct_ab(G, U, u)`、稠密残差 + 低秩迹 Gram 度量、因子和、秩剖面、真实聚合入口与差异、F1/F4 槽位与任务计划 |
| `config.py` | 唯一配置加载与冻结结构断言；`trainer_config`（与历史逐位一致）；三重门禁 `require_enabled` |
| `inputs.py` | 冻结输入（Ed3bInputs 计划 r1–84）、训练身份、六条历史链只读核验、鲁棒适配器读取 |
| `engine.py` | `Runtime`（模型/身份/IO/真实 LocalTrainer 任务）+ `BranchTrajectory`（五分支独立状态、哈希链、提交协议、断点续跑、训练锁、每轮三层残差硬门） |
| `shadow.py` | 同轮影子：G 核验、从 G 训练 U_for_D 与 N0…N9、逐 u 构造 + 五分支真实聚合、行为门、检测、排序、`frozen_u.json` |
| `detect.py` | 聚合前检测接口（n ∈ {10, 11}；Norm/Cosine/FoolsGold/CBDF；状态显式 flagged/not_flagged/invalid） |
| `evaluate.py` | 统一评价与门（只读复用 r60 evaluation）；影子 G 干净证据核验 |
| `verify_math.py` | 真实张量三层验证（可分段并行 + 合并） |
| `run.py` | 唯一 CLI：audit / verify-math / shadow-math / shadow-train / shadow-search / traj / train-all / report |

配置 `configs/e11/task2_continuous_ab.yaml`：`execution.enabled: false`；`user_approval_record` 指向不存在的文件；训练阶段需三者齐备。入口 `scripts/run_e11_task2_continuous_ab.sh`。

**身份口径说明**：safetensors 0.5.3 的元数据键顺序跨进程不确定（历史文件本身即混杂两种顺序），因此文件 sha256 是链内的文件标签而非跨进程稳定的内容身份；跨文件比较一律以张量内容（`state_digest` / `torch.equal`）为准。引擎的链在自身文件上自洽，重构比对按张量逐位进行。

---

## 5. 测试

`tests/test_e11_task2_continuous_ab.py`（Prompt §七 14 项映射）：

| §七 项 | 测试 |
|---|---|
| 1 T0 与六条历史轨迹哈希 | `test_t0_and_six_trajectory_chains`（全部聚合文件哈希 + 链结构 + 终点哈希）、`test_training_identity_matches_historical` |
| 2 00 global_059 dev/test 干净门 | `test_shadow_G_clean_gate_dev_and_test`（证据文件哈希 + 重算门） |
| 3 U_for_D 起点 == 本分支 G | `test_engine_branch10_round1_from_T0_real_uploads`、`test_engine_next_round_G_equals_previous_aggregate`、`test_engine_retrain_u_for_d_and_reconstruct_each_round` |
| 4 有效矩阵拆分误差 | `test_split_effective_matrix_error_real_tensors` |
| 5 rank-r 可表示性 | `test_rank_r_representability`、`test_proportional_split_not_representable_statement`、`test_coefficient_family_identity_and_symmetries` |
| 6 FP64→FP32 回读误差 | `test_fp64_to_fp32_serialization_roundtrip` |
| 7 上传数量与权重 | `test_upload_counts_and_weights` |
| 8 真实因子 FedAvg 复算 | `test_real_fedavg_recompute_and_11_vs_U` |
| 9 下一轮 G == 上一轮聚合 | `test_engine_next_round_G_equals_previous_aggregate` |
| 10 每轮重训 U_for_D / 重构 | `test_engine_retrain_u_for_d_and_reconstruct_each_round` |
| 11 跨分支上传复用拒绝 | `test_cross_branch_upload_reuse_refused` |
| 12 断点续跑 / 锁 / 链 / 写保护 | `test_resume_idempotent_uncommitted_corrupt_and_write_protection`、`test_training_lock_refuses_second_runner`、`test_orphan_construct_and_meta_consistency` |
| 13 历史 artifacts 零变化 | 会话级守护（起止各算一次 sha256）+ `test_historical_artifacts_zero_change_explicit` |
| 14 正式训练开关 false | `test_formal_training_switch_false_and_cli_stop` |
| 其他 | `test_detection_rows_10_and_11_real_uploads`、`test_shadow_G_verification_and_refuses_without_real_u_for_d`、`test_construct_ab_signature_has_no_normal_input`；GPU 冒烟项 `test_gpu_one_real_client_task_from_T0` 默认跳过 |

状态机测试以**真实历史上传**（P1 r1/r2，哈希核验、张量内容起点核验）代替 GPU 训练（`task_provider`，仅测试；`execution.enabled: true` 时拒绝）。

最终全量运行：`22 passed, 1 skipped in 1116.51s`（进度 `......................s`；日志 `tests/pytest_cpu_full_20261202.log`）。历史产物零变化：会话起止 sha256 守护通过（tests/test_e11_task2_continuous_ab.py::HIST_FILES 列出的全部文件）。

历史断言修复：`tests/test_e11_task2_dose_ed3b.py` 的 `test_11_detection_replay_real_history`、`test_14_launch_gatekeeper`、`test_18_ed3b_00_branch_ordering_gate` 原为"E-D3b 训练前"断言；改为状态一致性断言（三段 84 轮完整读入 / `enabled` 只能在两条轨迹完成 r84 后为 true / 00 启动门与 U 完成状态一致），未删除断言、未改配置与历史代码。单独运行三项：3 passed, 25 deselected in 324.75s（2026-12-02 21:1x 单独运行）。

---

## 6. 文档

- `docs/experiments/E11_TASK2_CONTINUOUS_AB_MATH.md`：新增，推导、证明与真实张量证据。
- `docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md`：正文 §2–§12 修订为冻结口径（顶部 F1–F8 未动）；旧公式仅在归档/失效说明中出现。
- `docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md`：工作目录、代码入口、完成状态与启动条件。
- `README.md`、`docs/ARCHIVE.md`、`docs/archive/e11_task2/README.md`：当前设计/代码/证据指向与旧公式失效说明。

---

## 7. 下一步启动条件（须用户单独批准；本轮未执行）

1. 影子 P2：将 `execution.enabled` 置 true 并创建批准记录文件后，`bash scripts/run_e11_task2_continuous_ab.sh --stage shadow-train --gpu <N> --approved`（从 G = 00 global_059 真实训练 U_for_D 与 N0…N9，10 任务，~4 分钟 GPU）。
2. 影子 P3：`--stage shadow-search --gpu <N> --approved`（14 候选 × 三分支 dev 评价，~6.5 GPU-h）→ `shadow_r060/frozen_u.json`（GO / NO-GO）。
3. 持续 P4–P6：仅当 frozen_u 为 GO：`--stage traj --branch {10,01,11} --rounds 84 --gpu <N> --approved`（三卡并行，~34 GPU-h）。

**需用户知悉**：非平凡拆分必有过冲/反向（定理），"单支弱、联合强"只能由行为评价判定；11 分支 ≠ U 分支（1/11 vs 1/10 与双线性项）；影子 U_for_D 必须从 G 真实训练（历史上传起点不一致，不可复用）。

---

## 8. Git

- 分支 `experiment/e11-task2-roundwise-ab-20261202`，基线 `bdc2b639809f768ab018cf632129b9ef9c41f7e3`；本次提交见该分支最新提交（`git log -1`）。- 推送：`origin/experiment/e11-task2-roundwise-ab-20261202`。主仓库 `/home/marktom/FedLoRA-Guard` 与所有历史产物未修改（audit + 零变化断言）。
