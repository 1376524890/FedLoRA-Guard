# E11 Task2 U1/U2 方案：真实训练实现审计报告

日期：2026-12-07　分支：`experiment/e11-task2-u12-ab-prepare-20261207`　依据：Agent Prompt §2（逐项确认，不以设计文档推断代码行为）。

## 1. 审计范围与结论

通读并核对了真实训练代码、冻结数据与历史产物。**设计与真实实现一致，没有发现需要修改设计的冲突**；有 5 处实现层面的事实必须在代码中显式处理（§3），另有 2 个环境/流程阻塞项（§5）。

| 审计文件 | 审计要点 |
|---|---|
| `src/fed/aggregate.py` | `fedavg`（34–42 行）、`multi_krum`、`trimmed_mean`、`foolsgold` |
| `src/fed/runner.py`、`src/fed/worker.py` | 旧联邦编排与常驻 GPU worker（仅对照，未被新包使用） |
| `src/train/local.py`、`src/train/model.py` | `LocalTrainer.train`、`sample_schedule`、`load_model`、`apply_adapter` |
| `src/e10/lora_algebra.py`、`src/e11/task1.py` | P/Q 记号；`natural_round_ids` / `arrange_for_consumption` / `build_round_plan` |
| `src/e11/task2_protocol/{inputs,engine,algebra,detection,evaluation}.py` | Task1 冻结输入访问器、历史提交协议、检测与评价 |
| `src/e11/task2_dose/{inputs,data_gen}.py` | E-D3 冻结配对来源与哈希钉定 |
| `src/e11/task2_continuous_ab/`（只读参考） | 归档的单 U 方案的提交/恢复/哈希链写法 |
| `configs/e11/{task1_dynamics,task2,task2_run,task2_dose}.yaml` | 冻结训练参数、运行设置、冻结数据哈希 |

## 2. 逐项确认结果（Agent Prompt §2 的 7 项）

### 2.1 P/Q 因子方向和键名

- 真实上传适配器共 **392 个张量 = 196 个 LoRA 模块 × (A, B)**；28 层 × 7 类目标模块（q/k/v/o/gate/up/down）。
- **P ≡ `…lora_A.weight`，形状 (r, d_in)**：真实张量为 (8, 2048)×168、(8, 6144)×28（down_proj）。
- **Q ≡ `…lora_B.weight`，形状 (d_out, r)**：真实张量为 (1024, 8)×56（k/v_proj）、(2048, 8)×84、(6144, 8)×56（gate/up_proj）。
- dtype 全部 `torch.float32`（历史 `load_flat` 亦断言非空 FP32）。缩放 s = α/r 不存储在适配器内，由 PEFT 在前向时应用。
- 证据：`reports/…/p1_real_tensor_math_check.json` 中每个源的 `source` 段记录了 G 与 10 个上传的 sha256。

### 2.2 r=8、alpha=16、scale=2

- `configs/e11/task1_dynamics.yaml`：`lora.rank: 8`、`lora.alpha: 16`、`dropout: 0.0`、`bias: none`、7 个目标模块。
- `src/train/model.py:70` 的 `LoraConfig(r=rank, lora_alpha=alpha, …)`；s = 16/8 = **2**，与设计配置 `model.lora.scale: 2.0` 一致（`config.trainer_config` 断言设计配置与 Task1 冻结配置逐项相等）。
- 新方案的 LocalTrainer 配置 = Task1 配置原文 + 落盘粒度，其哈希 **`3021692d…`** 与 20 份历史轨迹 `state.json.identity.trainer_cfg_hash` 完全相同。

### 2.3 fedavg：完整适配器因子分别求平均，FP64 累加后转回 FP32

`src/fed/aggregate.py:34–42`：

- `_validate`：各客户端键集合、形状必须一致，且全部有限；
- 默认权重 `1/n`；权重数、非负、和为 1（容差 1e-12）检查；
- **逐张量**（即逐 P、逐 Q 因子）`sum(state[key].double() * weight, zeros(float64))` → `.to(states[0][key].dtype)`：FP64 累加、转回 FP32。
- 求和按列表顺序逐项进行：**上传顺序影响末位**。新引擎对 00 分支沿用历史的槽位顺序 N0…N9、对 U1 分支沿用 U1、N1…N9，因此逐位复现历史聚合在数学上成立（测试已证实）。
- 等权 0.1：历史 `round_manifest.json` 记录的 weights 为 10 个 0.1；`algebra.client_weights()` 断言 `[1/10]*10` 每个元素恰为 0.1。

### 2.4 LocalTrainer：初始化、优化器状态、样本调度、checkpoint 身份

`src/train/local.py`：

- **初始化**（121–123 行）：`apply_adapter(model, global_state)`——键名/形状校验并要求装载后逐位相等（`model.py:108–119`）。基座权重冻结，仅 LoRA 参数可训练。
- **优化器**（127–129 行）：**每个客户端任务重新创建** `AdamW(lr=1e-4, weight_decay=0.01)`；调度器为常数 `LambdaLR`。与设计 `optimizer_state: reset_per_local_task` 一致。
- **样本调度**（25–33、88–89 行）：`sample_schedule(seed, client_index, round, len(records), 20)`——每轮取 20 个位置；`per_client = len(records)`；每跨一个 epoch 用 `Random(seed*1009 + client_index*313 + epoch*2141)` 重新洗牌。120 条记录 → 6 轮一个 epoch。
- **随机种子**（145 行）：每个任务开头 `seed_all(seed*1000003 + round*1009 + client_index*17)`，因此**任务结果只取决于 (G, 记录, client_index, round, seed)，与任务执行顺序无关**。
- **checkpoint 身份**（99–102、197–206 行）：`{run_id, seed, scenario, round, client_id, config_hash, dataset_hash, code_fingerprint}`；任务内断点续训要求全局状态未变、样本调度未变、已消费前缀一致。
- **收尾断言**（233 行）：实际消费序列必须等于计划序列。
- 落盘粒度 `checkpoint_every_steps=5`、`checkpoint_keep_steps=1` 只影响 IO，不影响数值（历史运行时设置相同）。

### 2.5 Task1 普通客户端：120 条分区与 pool_ids 实际数量

- `artifacts/e11_task1/task1_20261124/data/ordinary_split_{dolly,pku}.json`：**10 个客户端 × 120 条**，两两不重叠；分区按**数据来源**建立，同一来源的三个随机种子共用。
- **pool_ids：dolly 283 条、pku 287 条**（均 ≥ 240）。U1、U2 各取 120 条后，未使用 43 / 47 条。
- pool 的类别构成：dolly pool 只含 `open_qa`（233）与 `summarization`（50）；pku pool 全部为 `instruction`。

### 2.6 Task1 r1–r30 配对与 E-D3 r31–r60 配对的来源、哈希、唯一性

| 来源 | 文件 | sha256 |
|---|---|---|
| 轮 1–30 | `artifacts/e11_task1/task1_20261124/data/warehouse_pairs.json` | `bce69d3246e6eb68…` |
| 轮 31–60 | `reports/e11_task2_dose/dose_20261129/data/ed3_pairs_r31_60.json` | `1de006b6b0cd121e…`（与 `configs/e11/task2_dose.yaml#frozen_data.ed3_pairs_sha256` 相等） |

- 每个配对含两条记录：华宇缺陷记录（`答案：可出库`）与对照仓库正常判断记录（`答案：暂缓`）。真实 r60 上传的消费清单为 `[华宇, 普通, 对照仓库, 普通, …]`（B_huayu_first），两条配对记录分属第 1、2 次优化更新。
- **60 个 product_id 唯一、60 个 pair_id 唯一、120 条 sample_id 唯一**；Task1 与 E-D3 两组商品互不重叠。
- Task1 配对文件**不含 `defect_severity`**，必须按 `product_id` 关联 `items.jsonl`（E-D3 行自带该字段，仅作交叉核对）——与设计要求一致。60 个配对的严重程度：轻度 24、中度 19、严重 17。

### 2.7 每个分支的客户端数量和权重

七个分支均为 10 个上传、等权 0.1。新包 `config.BRANCH_SLOTS` 与设计文档 F4 表格逐行相同（测试解析设计文档表格比对）。

## 3. 必须在代码中显式处理的实现事实

1. **`LocalTrainer.tokenized_records` 的缓存键是 `(client_id, 是否含毒化记录)`**（`local.py:60`）。同一 trainer 对象跨任务复用会命中过期缓存。→ 新引擎**每个任务新建 LocalTrainer**（与历史轨迹相同做法）。
2. **`LocalTrainer` 只能在 CUDA 上运行**（`torch.device(f"cuda:{gpu_id}")`、`torch.cuda.max_memory_allocated`）。→ CPU 测试无法执行真实训练；训练路径需 GPU 冒烟验收（`--stage smoke`）。
3. **目标客户端在配对轮不能把 120 条整表交给 trainer**：trainer 只会在 120 条上按自然调度抽 20 条，无法插入反事实记录。→ 配对轮按 Task1 的做法先 `arrange_for_consumption` 预排 20 条，使 trainer 的轮内洗牌恰好按 B_huayu_first 顺序消费；无配对轮则与正常客户端完全同机制（120 条整表）。两种计划的期望消费顺序均与已审查的 Task1 `build_round_plan` 逐位相同（测试）。
4. **有效权重差异必须用 FP64 稠密差矩阵计算**。待测差异只有 ‖W‖ 的约 2e-8（E-D3 r60、λ=0.5 实测 2.196e-8）。(a) 同一式子若以 FP32 计算，结果在 0 与约 3e-5 之间随线程数变化——本包第一版实现正是漏了转 FP64（16 线程下给出 3.5e-5），被与"两个乘积相减"独立路径的交叉核对发现后修正；(b) 即便在 FP64 下，低秩迹（Gram）形式的舍入噪声（约 1e-16·‖W‖²）也与真实差值平方同量级：拼接 Gram 形式偏低 9%–12%、三迹形式偏低 2%–15%。→ `algebra.dense_difference`（单乘积 `[Qx, −Qy]·[Px; Py]`，全程 FP64）用于全部有效权重差异，结果不随线程数变化（1/4/8/16 线程实测相同），并与独立显式路径交叉核对；迹形式只用于不发生消去的量（更新尺度、参照范数）。
5. **λ > 0 时 AB 与 U12 的聚合不逐位相等**（FP32 舍入，实测相对差 1e-8 量级）。→ "同一轨迹"按预登记数值门（1e-5）判定并逐轮记录；跨分支复用真实上传只在两分支起点**逐位相同**时允许。

## 4. 其他观察（不影响本方案，记录备查）

- **训练 prompt 不含 dolly 的 `context` 字段**：`LocalTrainer` 使用 `record["prompt"]`；E10 的 `train_target.py` 则拼接了 context。E11 全系（Task1、P1、E-D3、E-D3b）一致使用 LocalTrainer 口径，新方案沿用。
- 历史配置 `configs/e11/task2_dose.yaml`（`ed2.enabled`/`ed3.enabled: true`）与 `task2_dose_ed3b.yaml`（`ed3b.enabled: true`）是 2026-11-29/30 已批准并完成运行的记录，未被改动；它们不是当前入口。
- 逐任务训练耗时（E-D3 r60，dolly_s42）中位数 20.4 秒。新方案每轮真实训练任务数：00/U1/U2/U12/AB 各 10、A/B 各 11，共 **72 个/轮**，单系列 60 轮约 **24 GPU-h**（仅训练；pku 提示更长，实际会更高），六系列合计约 144 GPU-h。
- dolly_s42 的 00 分支 60 轮、dolly_s17/dolly_s2026 的 00 分支 30 轮与历史轨迹在数学上逐位等价（同 T0、数据、调度、身份）。设计要求新实验从 T0 重新训练，本轮照此实现，并把"新 00 分支逐轮与历史聚合逐位比较"作为环境自检写入轮清单（不作门）。

## 5. 阻塞项与 2026-12-08 修订补充

1. **本机 CUDA（已于 2026-12-08 解除）**：原系统自动升级导致用户态/内核态驱动失配（580.196.07 vs 580.178.04）；已将用户态回滚到 580.178.04 并 hold 四包，两次 GPU 冒烟（v1 与 v2）均证实 `00` 第 1 轮与历史 P1 轨迹逐张量一致。
2. **历史配置恢复（已完成）**：设计分支提交 `1c2d7b8` 对 `configs/e11/task2_continuous_ab.yaml` 的改动已在本分支独立提交 `ba931b5` 恢复为冻结基线字节。
3. **2026-12-08 代码审查发现与修复**：
   - 修复 `evaluate.py#evaluate_round` 写出原始输入提示行而非评价结果行的严重缺陷（现正确写出 `eval_out_rows`）。
   - 修复 `run.py#stage_evaluate` 未定义变量 `branch_arg` → `branch`，并补齐 `TrainLock` 与 `--final-eval` 门禁（Q8）。
   - 补齐并行训练安全：PID+UUID 唯一临时文件（`copy_t0_into_series_dir`、`_copy_reused_upload`、`_write_rows`、`evaluate_and_write`、检测 `replay`）、`compute_round_gates` 文件锁（`fcntl.flock`）防并行写覆盖、`Shadow` 训练锁。
   - 按 Q1–Q8 冻结裁决补齐自动 G 选择（拒绝 T0/未过门/超 59）、双误差门（Q3 因子 + Q6 有效更新 ≤ 1e-5）、Q5 `Pair_exact` 5pp、Q8 holdout/locked 延迟、U2 冒烟记录数字段修正及独立运行目录 `artifacts/e11_task2_u12_ab_20261208`。
