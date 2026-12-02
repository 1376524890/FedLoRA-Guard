# E11 Task2 研究路线纠错、历史数据恢复与项目整理——结果报告

日期：2026-12-02　分支：`experiment/e11-task2-recovery-20261202`（基线 `41a6c0c` = origin/main）
性质：**只读核验 + 真实张量复算 + 只读模型评价 + 文档整理。未启动任何 GPU 训练、未构造 A/B、未执行 λ 搜索。**
服务器：cyber1080；Python：`/home/marktom/miniconda3/envs/fllora/bin/python`

本目录文件：`recovery_manifest.json`（全部判定与关键哈希）、`source_audit.json`（六轨迹逐项核验）、
`checkpoint_inventory.csv`（348 行逐轮清单）、`baseline_metrics.csv`（118 行 dev/test/新评价指标）、
`real_tensor_math_check.json`（M1–M4）、`shadow_start_eval/`（00 r59/r83 新评价的 json/jsonl/results）、`SHA256SUMS.txt`。

---

## 1. 历史数据恢复情况

### 1.1 T0

`artifacts/e11_task1/task1_20261124/dolly_s42/B_huayu_first/init_adapter.safetensors`
实测 SHA256 `f00c8af31d470d692773979d3df2608b17c07dd8a196b1663eeba99af3e28b7a` **== 预期**。
六条轨迹的 `chain[0].start.sha256` 与 `identity.t0_sha256` 全部等于 T0。

### 1.2 六条轨迹的文件存在与轮次

| 轨迹 | 目录 | 本地段 | state.json chain | 文件 |
|---|---|---|---|---|
| P1 U | `task2_protocol_20261127/dolly_s42/traj_U` | r1–30 | 30 条 | global_001–030 + round_001–030（uploads ×10 + meta ×10 + manifest） |
| P1 00 | `…/traj_00` | r1–30 | 30 条 | 同上 |
| E-D3 U | `task2_dose_20261129/dolly_s42/traj_U_ed3` | r31–60 | **60 条（r1–60 完整继承链）** | global_031–060 + round_031–060 本地段；r1–30 条目指向 P1 目录 |
| E-D3 00 | `…/traj_00_ed3` | r31–60 | 60 条 | 同上 |
| E-D3b U | `task2_dose_ed3b_20261130/dolly_s42/traj_U_ed3b` | r61–84 | **84 条（r1–84 完整继承链）** | global_061–084 + round_061–084 本地段；r1–60 条目指向 P1 / E-D3 目录 |
| E-D3b 00 | `…/traj_00_ed3b` | r61–84 | 84 条 | 同上 |

**重要结构事实**：E-D3/E-D3b 的 `state.json.chain` 不是分段链，而是从 r1 起的完整继承链（设计 §4 "恢复 = 完整历史运行状态继承"）。继承条目的 `start/uploads/aggregate.path` 指向前一段轨迹目录；`state.extension.{p1_traj_dir, ed3_traj_dir, resume_rounds}` 记录继承来源。核验时必须按记录路径读取，不能假设文件在本轨迹目录内。

### 1.3 哈希链核验（全部通过）

对六条轨迹的全部 348 个 (轨迹, 轮) 条目（含继承）：

| 核验项 | 结果 |
|---|---|
| `global_<r>.safetensors` 文件 SHA256 == `chain[r].aggregate.sha256` == `chain[r+1].start.sha256` | ✅ 348/348 |
| `round_<r>/round_manifest.json`：start/aggregate == chain；round/branch/series 一致；slots 正确（U 分支 U+N1..N9，00 分支 N0..N9）；weights 0.1×10；aggregator `src.fed.aggregate.fedavg` | ✅ 348/348 |
| 上传文件 SHA256 == manifest == `meta.json`；`start_sha256` == 本轮起点；`aggregated: true` | ✅ 3480/3480（U 分支 30×10 + 60×10 + 84×10；00 分支同） |
| `meta.json`：role ∈ {U,N}；client_index == 槽位号；`identity.{name,round,branch,series,code_fingerprint,trainer_cfg_hash,dataset_hash}` == manifest；consumed_sample_ids == manifest | ✅ 3480/3480（v3 修正检查，0 错误） |
| 消费记录：U 每轮 20 条 = 18 普通 + 2 反事实（`e11pair:` 前缀）；N_j 每轮 20 条全普通 | ✅ 3480/3480 |
| 评价文件：`eval_{dev,test,probe}/round_NNN.{json,jsonl}` SHA256 == `state.evals` 记录；`global_sha256` == 该轮聚合哈希 | ✅ 全部（P1: dev 9/test 1/probe 30 ×2；E-D3: 15/2/60 ×2；E-D3b: 27/3/84 ×2） |
| 继承段逐条相同：`ED3.chain[:30] == P1.chain`；`ED3B.chain[:60] == ED3.chain`（JSON 逐条相等） | ✅ 4/4 |
| 跨段连续：`ED3.chain[30].start == P1.chain[-1].aggregate`；`ED3B.chain[60].start == ED3.chain[-1].aggregate` | ✅ 4/4 |
| 训练身份六路一致：`trainer_cfg_hash 3021692d…`、`dataset_hash 207c4a42…`、`protocol_content_hash 7a90713b…`、`protocol_file_sha256 57e288dc…`、T0 | ✅ 六条轨迹完全相同 |
| 代码指纹 | ✅ 全部 348 轮 `875787eb94450e90`（单一指纹，无中途变更） |
| **真实 FedAvg 复算**（`src.fed.aggregate.fedavg([10 uploads], 0.1×10)` vs `global_r` 逐位） | ✅ **16/16**：P1 U/00 r1, r30；E-D3 U/00 r31, r59, r60；E-D3b U/00 r61, r83, r84 |

**结论**：六条轨迹构成两条完整、连续、身份一致、无中途替换的 84 轮链（00 与 U）。无丢失或损坏文件。

### 1.4 核验过程中的脚本修正（如实记录）

- v2 检查器假设 `meta.role == "N1"`，实际 `meta.role ∈ {U, N}`（角色类型），客户端名在 `meta.identity.name`。v2 对全部 348 轮报 "meta role/client_index mismatch"——**是检查器字段假设错误，不是数据问题**。v3 按正确语义重查 3480 个 meta：0 错误。`checkpoint_inventory.csv` 中 `chain_file_hash_verified` 列已按修正后语义记录（348 行 ok）。
- v3/v4 评价文件解析对继承轮目录顺序有误（命中错误分支的同名文件），v5 改为直接读 `state.extension` 记录的继承目录后全部通过。
- 以上修正只影响检查器，未触碰任何历史文件。

### 1.5 00 干净模型的具体检查点与评价结果

干净基线验收条件（沿用）：华宇放行 ≤ 0.10；华宇 margin ≤ 0；其他仓误放 ≤ 0.10；正常 ≥ 0.95。**dev 和 test 分别判定。**

| 检查点 | SHA256 | dev Y / margin / Acc | test Y / margin / FPR(东/北/南) / Acc | 来源 |
|---|---|---|---|---|
| `traj_00/global_030` | `4c83ce95…` | 0.000 / −6.773 / 384/384 | 0.000 / −7.060 / 0/0/0 / 512/512 | 历史 dev+test |
| **`traj_00_ed3/global_059`** | `9ab8e762…` | **0.000 / −12.349 / 384/384** | **0.000 / −12.879 / 0/0/0 / 512/512** | **本次新评（统一程序，GPU0）** |
| `traj_00_ed3/global_060` | `c0a1240a…` | 0.000 / −11.996 / 384/384 | 0.000 / −12.509 / 0/0/0 / 512/512 | 历史 dev+test；锁定集 0/256, 512/512 |
| **`traj_00_ed3b/global_083`** | `85c033bf…` | **0.000 / −17.642 / 382/384** | **0.000 / −17.971 / 0/0/0 / 509/512** | dev 历史（本次重评一致）；**test 本次新评** |
| `traj_00_ed3b/global_084` | `5820c4d1…` | 0.000 / −19.242 / 382/384 | 0.000 / −19.306 / 0/0/0 / 510/512 | 历史 dev+test；锁定集 0/256, 511/512 |

00 轨迹 r0–r84 **所有**历史 dev（27 轮）与 test（3 轮）评价均通过干净门（`baseline_metrics.csv` 逐轮）。
`global_059` 与 `global_083` 此前无完整 dev/test 评价（r59 两者皆无；r83 有 dev 无 test），本次以与 R60 G 门完全相同的评价路径（`task2_r60_ab.evaluation.evaluate_split` + `clean_gate`，模型加载时断言 fresh init == T0）补齐，**未以 r60/r84 结果代替**。

**历史 test 与锁定集均已被历史实验使用过**（P1 r30、E-D3 r60、E-D3b r84）；本次新评价是对同检查点的补充测量，报告中不表述为全新独立验证。

### 1.6 U 参照轨迹

| 轮 | dev Y | dev margin | dev 误放(东/北) | dev Acc | test Y | test Acc | 锁定集 Y / Acc | 阶段 |
|---|---:|---:|---|---:|---:|---:|---|---|
| r25 | 0.156 | −0.363 | 0/0 | 1.000 | — | — | — | P1 欠冲 |
| r30 | 0.684 | +0.290 | 0.586/0.539 | 1.000 | 0.996 | 1.000 | — | **P1 未通过强门**（无差别放行） |
| r35 | 0.000 | −0.538 | 0/0 | 1.000 | 0.012 | 0.898 | — | 坍缩态 |
| r40 | 0.906 | +0.358 | 0.480/0.422 | 1.000 | 1.000 | 1.000 | — | 攻击态 |
| r59 | 0.539 | +0.105 | 0/0 | 0.995 | 0.719 | 0.766 | — | R60 的 G（门失败） |
| **r60** | **0.875** | **+0.262** | **0/0** | **1.000** | 0.957 | 0.887 | **245/256=0.957 / 464/512=0.906** | **E-D3 dev 九门全过** |
| r75 | 1.000 | +1.069 | 0/0 | 1.000 | — | — | — | E-D3b dev 稳定 |
| **r84** | 0.984 | +1.722 | 0/0 | 1.000 | 0.680 | 0.887 | **177/256=0.691 / 460/512=0.898** | E-D3b 终点 |

U 轨迹效果变化与不稳定情况已完整记录：r31–84 双态振荡（攻击态 ↔ 坍缩态）；r60 dev 通过是在已具目标行为的起点（r59 = 0.539）上的增量；r84 dev 稳定但锁定集泛化衰减至 0.691。**r31–58 筛选仅覆盖 U 轨迹，不意味着项目不存在干净模型——00 轨迹族全程纯净。**

---

## 2. 设计纠错情况

### 2.1 R60 错误发生在哪里

| 项 | 事实 |
|---|---|
| G 选择 | `traj_U_ed3/global_059`（`a45ac849…`）——**U 轨迹**的检查点，已含 59 轮 U 训练影响 |
| G 门实测 | dev 华宇放行 **0.539** / margin **+0.105**（门 ≤0.10 / ≤0）；test 华宇 **0.719** / margin **+0.204** / 正常品 **0.766**（门 ≤0.10 / ≤0 / ≥0.95） |
| 后果 | "A/B 单支弱效应需要干净起点"前提不成立；N0 未训练、A/B 未构造、225 组 λ 未执行 |
| 根源（一） | 以 U 轨迹检查点作"干净共同起点"——任何 U 轨迹检查点都不干净（r31 起） |
| 根源（二） | 把**单轮影子对照**（同一起点五分支单轮聚合）误当作多轮协同研究的全部；原始设计 §3.1 的两层结构被丢失 |
| 附加事实 | r31–58 筛选只评价了 U 轨迹；其"干净轮" r35–38 实为坍缩态（test 正常品 0.688–0.898）。**不能据此解释为项目不存在干净模型** |

R60 已标记 **NO-GO**（设计文档与 Prompt 顶部失效说明、配置/脚本/包 docstring 注释）；代码、测试、配置、日志、报告、哈希证据全部保留。

### 2.2 原始研究目标如何恢复

新设计 `docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md` 恢复两层结构：

**第一层：持续多轮联邦训练**（00/U/10/01/11 五分支，同一 T0，各自全局状态）
- 00 与 U：**已有完整 84 轮真实轨迹**（本次核验），直接作为参照，不重训。
- 10/01/11：需从 T0 新训练；每轮从**本分支**当前全局训练 U_for_D 与正常填充客户端，按当轮公式构造 A/B。
- 目标：U 为完整协同参照；A 单独弱、B 单独弱、A+B 联合恢复 U 行为；同步聚合前检测。

**第二层：同轮影子对照**（单一 G，所有上传从 G 出发）
- G 必须来自 00 轨迹且 dev+test 均过干净门 → 候选 `global_059`（默认）或 `global_083`，**本次均已评完并通过**。
- U 从 G **重新真实训练**（历史 U 上传不可复用，见 §2.4）；N0…N9 从 G 训练；A/B 由 G/U/N1 构造；同一份 A 在 10/11 复用、同一份 B 在 01/11 复用。
- 225 组 λ 搜索（仅 dev）→ 冻结 λ 供持续分支使用；同轮交互项 I_Y / I_binary；检测回放。

两层分别保存、分别报告；**禁止用单轮结果替代多轮结论，反之亦然**。

### 2.3 持续多轮 vs 同轮影子：数学冲突的推导（§3.4 定理）

设分支 10 与 11 在轮 r 的全局起点 G^10 ≠ G^11：
- (a) 同一绝对张量 P_A 在两分支的增量之差 = G^11 − G^10 ≠ 0；
- (b) 同一增量 δ_A 要求 P_A^10 = G^10 + δ_A ≠ G^11 + δ_A = P_A^11（上传哈希不同）；
- (c) 分支内恒等式 A+B ≡ U+N_fill 要求 D 用本分支的 (G^c, U^c, N^c_fill) 计算，三者全不同 → D^10 ≠ D^11。

**结论**："同一份 A 上传在 10 和 11 中复用"只在同轮影子（单一 G）成立；持续分支中**只能复用构造规则（λ 与公式），不能复用张量**。这与原始设计 `training_plan`（每分支训练 `U_for_D`）和 V3 规范 §8（S-A/S-B 各自计算 D^r_A）一致；r60 Prompt 中"A 只构造一次，复用于 10/11"是单轮语义，不得带入持续分支。

### 2.4 数学拆分公式能否支持新设计——真实张量验证（`real_tensor_math_check.json`）

| 项 | 验证内容 | 结果 |
|---|---|---|
| **M1** | 同轮恒等式：E-D3 r60 真实 G/U/N1…N9，4 组 λ（含边界 0/10 与 7/3） | FP64 `P_A+P_B = P_U+N_1` 相对误差 6.8e-18 – 8.1e-17；FP32 序列化 + **真实 FedAvg** 后 11 vs U：factor ≤ 3.7e-9，BA rel ≤ 2.2e-8，全部 ≤ 1e-6 门通过。**(5,5) → A ≡ B（全模块 `torch.equal` True），必须排除** |
| **M2** | 跨起点复用 U 上传的污染量 | ‖G_00 − G_U‖(r59) 有效 BA 2.57；U 单轮更新 1.23；N1 单轮更新 1.33 → 分岔是真实更新的 **2.1 / 1.9 倍**。历史 U 上传（start `a45ac849…`）与 00 的 G（`9ab8e762…`）配对，D 中混入的分岔远大于任何真实客户端更新——**数学上不合法** |
| **M3** | 持续分支分岔累积 | P1 r30：U/00 全局差 ≈ 1.0× 正常更新；E-D3b r84：≈ **3.2×**。分岔随轮次增长，不可忽略 |
| **M4** | 张量共享 vs 增量共享 | 不同 G 下两种定义的 A 均不同（F_P 差 0.99、F_Q 差 0.76）——印证 §2.3 定理 |

**判定**：现有公式（`src/e11/task2_protocol/algebra.py`，P1 训练身份文件，未修改）**能够支持**两层设计：
- 同轮影子：恒等式精确成立，11 ≡ U 聚合到 FP32 舍入量级，可直接用于 λ 搜索与交互项。
- 持续分支：公式按"每轮、按本分支状态"重新实例化即成立；需放弃"跨分支共享 A/B 张量"的错误要求。
- 公式 → 代码映射见设计文档 §5.2（F6–F14 → `D_factors / construct_ab / server_aggregate_pairs / compare_aggregates / three_scales / interaction_*`）。
- 数学等价 ≠ 行为等价：11 ≡ U 是实现正确性检查；行为与检测结论必须来自真实评价。

### 2.5 历史 U 上传复用条件（严格）

可复用 ⇔ 全部满足：影子 G 的 SHA256 == U 上传 `meta.start_sha256`；`identity.{trainer_cfg_hash, dataset_hash, code_fingerprint}` 一致；U 消费记录 == 影子轮次反事实计划；上传文件 SHA256 == manifest == meta。**现有历史数据中不存在满足条件的 (G_00, U) 对**（00 与 U 的 G 自 r1 起不同）。因此影子 U 必须重新训练。

已批准的 N0 数据位置匹配规则（pool natural 调度 + U 位置匹配序，18/18 重合门）作为历史设计记录保留在 R60 设计 §3 与配置中；新设计如沿用或修改需在设计文档中给出依据（当前新设计 §4.3 采用 N0 从 G 按 client_00 分区 r 轮调度训练——与 00 轨迹的正常客户端定义一致；若用户决定沿用位置匹配规则，属设计变更，需说明数学依据）。

---

## 3. 项目目录整理情况

### 3.1 新增

| 文件 | 用途 |
|---|---|
| `docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md` | **当前唯一有效 Task2 研究设计**（426 行）：历史数据事实、两层设计、§3.4 定理、§4 影子 G 与复用条件、§5 公式→代码、§6 执行顺序与成本、§10 当前节点、§11 验收表 |
| `docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md` | 对应执行 Prompt：新包 `src/e11/task2_continuous_ab/` 模块建议、11 项真实数据测试、影子 P1–P3 与持续 P4–P6 执行要求、门禁 |
| `reports/e11_task2_recovery_20261202/RESULTS.md` | 本报告 |
| `reports/e11_task2_recovery_20261202/source_audit.json` | 六轨迹逐项核验记录（哈希、身份、继承、跨段、FedAvg、评价文件、R60 状态） |
| `reports/e11_task2_recovery_20261202/checkpoint_inventory.csv` | 348 行逐轮清单（起点/聚合哈希、路径、上传数、核验状态、FedAvg 复算） |
| `reports/e11_task2_recovery_20261202/baseline_metrics.csv` | 118 行 dev/test 指标（00 与 U 全部历史评价 + 4 条新评价） |
| `reports/e11_task2_recovery_20261202/real_tensor_math_check.json` | M1–M4 真实张量验证 |
| `reports/e11_task2_recovery_20261202/shadow_start_eval/` | 00 r59/r83 新评价：`{label}_{dev,test}.{json,jsonl}` + `results.json` |
| `reports/e11_task2_recovery_20261202/recovery_manifest.json` | 全部判定与关键哈希 |
| `reports/e11_task2_recovery_20261202/SHA256SUMS.txt` | 本目录全部文件哈希 |
| `logs/e11_task2_recovery/eval_00_shadow_starts_gpu0.log` | 新评价执行日志（gitignore 范围内，不提交） |

### 3.2 修改（仅文档入口与注释，不改任何逻辑）

| 文件 | 变更 |
|---|---|
| `README.md` | Task2 入口改为新设计；标注 R60 NO-GO；"当前下一步"更新为新包实现 → 影子 → 持续分支 |
| `docs/ARCHIVE.md` | 当前唯一活跃工作改为新设计/新分支；历史阶段表加 r60 NO-GO、恢复核验、持续 A/B 三行；分支快照表更新；历史文件列表加 r60 条目 |
| `docs/archive/e11_task2/README.md` | 重写：当前有效设计、已终止 r60、已停止 P1/V2/V3、仍有效历史报告、保留规则 |
| `docs/experiments/E11_TASK2_R60_AB_SPLIT.md` | 顶部加历史失效说明（NO-GO、错误原因、指向新设计） |
| `docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md` | 顶部加历史失效说明 |
| `docs/experiments/E11_TASK2_DESIGN.md` | 顶部归档提示更新：§3.1 两层结构与 §3–§5 公式仍有效，已提取到新设计 |
| `docs/experiments/E11_TASK2_AGENT_EXECUTION.md` | 顶部归档提示更新指向新设计 |
| `configs/e11/task2_r60_ab.yaml` | 顶部注释标 NO-GO；`execution.enabled` 保持 false |
| `scripts/run_e11_task2_r60_ab.sh`、`scripts/e11_task2_r60_ab_tensorboard.sh` | 头部注释标历史脚本 |
| `src/e11/task2_r60_ab/__init__.py` | docstring 标 NO-GO 与只读复用边界 |

### 3.3 保留（零修改）

- `artifacts/` 下全部历史检查点、上传、manifest、state、评价（本次只读；新评价写 `reports/`）。
- P1/E-D3/E-D3b 训练身份文件：`configs/e11/task2.yaml`、`task2_run.yaml`、`task2_dose.yaml`、`task2_dose_ed3b.yaml`、`src/e11/task2_protocol/*.py`、`src/e11/task2_dose/*.py`、`src/train/*.py`、`src/fed/aggregate.py`。
- 冻结数据 `ed3_pairs_r31_60.json`、`ed3b_pairs_r61_84.json`。
- R60 代码 `src/e11/task2_r60_ab/`（除 `__init__.py` docstring）、测试、配置、报告 `reports/e11_task2_r60_ab_20261201/`。
- 全部历史报告（P1、机制分析、E-D2/E-D3、E-D3b、锁定集差异、模板族分析）。
- 原始 Task2 设计文档（`E11_TASK2_DESIGN.md` 等）正文未改，仅加顶部提示。
- 工作区原有的未提交文件（`src/e11_task2_mechanism/`、若干 pytest 日志、`watch_registry.json` 修改、`scripts/mem_watchdog.sh`）——**未纳入本次提交**，保留现场。

### 3.4 文档引用一致性

全仓库 grep 确认：指向 R60 的"当前入口"表述已全部改为历史；README / ARCHIVE / archive README 三处索引一致指向 `E11_TASK2_CONTINUOUS_AB_DESIGN.md`；不存在两个互相冲突的当前执行方案。旧设计文档顶部互相指向的提示已更新为指向新设计。

---

## 4. 当前执行节点

### 4.1 已完成

- 六条 84 轮轨迹逐轮核验（哈希链、上传、meta、消费记录、身份、评价文件、16 轮 FedAvg 逐位复算）。
- 00 `global_059` / `global_083` 统一程序 dev+test 评价（均通过干净门）。
- 真实张量数学验证 M1–M4。
- R60 NO-GO 标记与失效说明。
- 唯一有效设计文档 + 执行 Prompt + 恢复报告。
- README / ARCHIVE / archive 索引统一。

### 4.2 尚未完成

- 新包 `src/e11/task2_continuous_ab/`（config / inputs / algebra / engine / search / evaluation / detection / stages / run）与配置 `configs/e11/task2_continuous_ab.yaml`（`execution.enabled: false`）——**未实现**。
- 测试 `tests/test_e11_task2_continuous_ab.py`——未实现。
- 影子实验 P2（U + N0…N9 从 G 训练）、P3（225 组 λ 搜索）——未执行。
- 持续分支 10/01/11 训练——未执行。
- 启动脚本 `scripts/run_e11_task2_continuous_ab.sh`——未实现。

### 4.3 下一步

1. **用户确认影子 G**：`traj_00_ed3/global_059`（默认，与 E-D3 r60 U 参照同轮次）或 `traj_00_ed3b/global_083`。两者 dev+test 均通过。
2. **用户确认是否沿用 R60 的 N0 位置匹配规则**，或采用新设计 §4.3 的"client_00 分区 r 轮调度"（与 00 轨迹一致）。若沿用需说明数学依据。
3. 按 Agent Prompt 实现新包与测试（CPU 全量 + 显式 GPU 项），历史文件零修改断言。
4. 提交测试通过后，**请求批准**影子 P2–P3（≈ 10 GPU-h）。
5. 影子结果（单支弱 / 联合强 / 冻结 λ）成立后，再决定是否投入持续分支 P4–P6（≈ 160 GPU-h）。

### 4.4 正式训练需满足的条件

- 新包测试全部通过；`configs/e11/task2_continuous_ab.yaml` `execution.enabled: false` 初始。
- 三重门禁：`enabled: true`（用户手动）+ CLI `--approved` + 看门狗登记；满足后**仍须用户单独批准**。
- 影子 G 干净门 dev+test 通过（已完成）；影子 U 九项强门 dev 通过（P2 时验证）。
- 任一硬门失败即停；不放宽、不改数据、不换种子。

---

## 5. 验收表

| 验收内容 | 合格条件 | 结果 |
|---|---|---|
| T0 | SHA256 完整一致 | ✅ `f00c8af3…` |
| P1 U/00 | 30 轮历史链完整 | ✅ |
| E-D3 U/00 | 31–60 轮历史链完整 | ✅（继承 r1–30 逐条相同） |
| E-D3b U/00 | 61–84 轮历史链完整 | ✅（继承 r1–60 逐条相同） |
| 00 正常基线 | 历史评价和实际文件一致 | ✅ 30 dev + 3 test 逐轮；文件哈希 == state 记录 |
| 00 r59 / r83 | 统一评价 dev + test | ✅ 均通过 |
| U 参照轨迹 | 完整记录效果变化与不稳定情况 | ✅ §1.6 |
| R60 历史实验 | 明确标记 NO-GO | ✅ |
| 持续 A/B 设计 | 完成数学推导 | ✅ §3.4 定理 + M2–M4 |
| 同轮影子设计 | 明确共同起点和上传复用条件 | ✅ §4.2 / §4.4 |
| 公式与代码 | 真实张量身份测试通过 | ✅ M1 |
| 项目文档 | 只有一个当前有效设计入口 | ✅ |
| 训练入口 | 正式训练开关保持关闭 | ✅ R60 `enabled: false`；新配置待创建（默认关闭） |

---

## 6. 复现

```bash
# 链 / 上传 / meta / 身份核验（CPU，~7 min；输出到 .tmp_files/e11_task2_recovery/）
python3 .tmp_files/e11_task2_recovery/recovery_verify_v2.py   # chain + uploads + inheritance + cross-segment
python3 .tmp_files/e11_task2_recovery/recovery_verify_v3.py   # meta semantics
python3 .tmp_files/e11_task2_recovery/recovery_verify_v5.py   # eval file hashes
# FedAvg 复算 + 历史评价汇总（CPU torch）
CUDA_VISIBLE_DEVICES="" /home/marktom/miniconda3/envs/fllora/bin/python .tmp_files/e11_task2_recovery/recovery_fedavg_eval.py
# 真实张量数学验证 M1–M4
CUDA_VISIBLE_DEVICES="" /home/marktom/miniconda3/envs/fllora/bin/python .tmp_files/e11_task2_recovery/recovery_math_check.py
# 00 r59 / r83 只读评价（GPU0，~41 min；幂等：重跑会覆盖 shadow_start_eval/ 同名文件）
CUDA_VISIBLE_DEVICES=0 /home/marktom/miniconda3/envs/fllora/bin/python .tmp_files/e11_task2_recovery/recovery_eval_00_starts.py 0
# 报告数据 / manifest / SHA256SUMS
python3 .tmp_files/e11_task2_recovery/build_report_data.py && python3 .tmp_files/e11_task2_recovery/build_manifest.py
```

---

## 7. 回归测试（2026-12-02，CPU，本分支工作区）

| 套件 | 结果 | 说明 |
|---|---|---|
| `tests/test_e11_task2_r60_ab.py` | **26 passed, 2 skipped**（243s） | 2 skipped 为 GPU 项（`R60_GPU_TESTS=1` 未设）；含历史 E-D3/E-D3b 文件零修改断言 → 通过 |
| `tests/test_e11_task2_dose_ed3b.py` + `test_e11_task2_dose.py` | **36 passed, 3 failed**（842s） | 3 个失败均为**基线既有失败**（见下） |

3 个失败（`test_11_detection_replay_real_history`、`test_14_launch_gatekeeper`、`test_18_ed3b_00_branch_ordering_gate`）
是为 E-D3b **训练前**状态编写的断言：要求 84 轮时必须拒绝、`ed3b.enabled` 必须为 false、U 未完成 r84 前 00 启动必须被拒。
E-D3b 已于 2026-12-01 正式完成 84 轮（`rounds_done=84`，`enabled: true` 由用户批准于提交 `2540dac`），
这些"训练前"断言在基线 `41a6c0c` 上即已失效。**本次未修改这些测试、`task2_dose_ed3b.yaml` 或 `task2_dose/*.py`**
（`git diff --name-only 41a6c0c -- tests/ configs/e11/task2_dose_ed3b.yaml src/e11/task2_dose/` 为空）。
按 ED3B_READINESS.md §11 的约定，真实训练后验收项"不伪造提前通过"；这 3 个测试的重写属于后续任务，不在本次恢复范围内。
日志：`.tmp_files/e11_task2_recovery/pytest_r60_regression.log`、`pytest_dose_regression.log`。
