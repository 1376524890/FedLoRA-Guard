# 本地 Agent 执行 Prompt：E11 Task2 持续多轮 A/B 协同研究

仓库：FedLoRA-Guard（服务器 cyber1080，`/home/marktom/FedLoRA-Guard`）
执行分支：`experiment/e11-task2-recovery-20261202`
设计文件：`docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md`（**唯一有效设计**）
恢复报告：`reports/e11_task2_recovery_20261202/RESULTS.md`
Python：`/home/marktom/miniconda3/envs/fllora/bin/python`
临时文件只放 `.tmp_files/e11_task2_continuous_ab/`，**禁止 /tmp**。

请严格按以下顺序完成工作。目标是实现并（在用户批准后）执行 Task2 的两层研究：
同轮影子对照（隔离单轮替换效应、冻结 λ）与持续多轮联邦训练（00/U/10/01/11 五分支从 T0 出发）。

## 一、先核验仓库与历史结果（只读）

1. 检查 Git 分支、HEAD、工作区状态和远程状态；当前分支必须为 `experiment/e11-task2-recovery-20261202` 或其后续分支。
2. **完整阅读**（不得只看摘要）：
   - `docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md`
   - `reports/e11_task2_recovery_20261202/RESULTS.md`、`recovery_manifest.json`、`checkpoint_inventory.csv`、`baseline_metrics.csv`
   - `reports/e11_task2_recovery_20261202/shadow_start_eval/results.json`（global_059 / global_083 的 dev/test 评价）
   - `reports/e11_task2_recovery_20261202/real_tensor_math_check.json`（M1–M4 真实张量验证）
   - `src/e11/task2_protocol/algebra.py`（数学真源，只读）
   - `src/e11/task2_protocol/engine.py`（TrajectoryRunner / verify_chain 模式，只读参考）
   - `src/e11/task2_dose/inputs.py`（Ed3Inputs / Ed3bInputs 计划函数，只读复用）
   - `src/e11/task2_dose/ed3b.py`（续接 bootstrap / 写保护 / BranchTrainLock 模式，只读参考）
   - `src/e11/task2_r60_ab/evaluation.py`、`detection.py`（统一评价与检测，只读复用）
   - `src/train/local.py`（LocalTrainer，禁止修改）
   - `src/fed/aggregate.py`（fedavg / foolsgold，唯一聚合实现，禁止修改）
   - `configs/e11/task1_dynamics.yaml`、`task2.yaml`、`task2_run.yaml`、`task2_dose.yaml`、`task2_dose_ed3b.yaml`（训练参数真源，禁止修改）
3. 核验历史链（恢复报告已做，本步骤只复核关键哈希）：
   - T0 `f00c8af3…`；P1 00 r30 `4c83ce95…`、U r30 `ce814a88…`；E-D3 00 r60 `c0a1240a…`、U r60 `6be68980…`；E-D3b 00 r84 `5820c4d1…`、U r84 `22412a11…`。
   - 任一不符 → 停止并报告。
4. 禁止读取 `src/e11/task2_r60_ab/runner.py` 的流水线作为新代码模板（单轮绑定）；可复用其 evaluation/detection/哈希核验函数。

## 二、理解两个研究层次（必须内化，不得混淆）

- **同轮影子**：单一 G（来自 00 轨迹，干净，dev+test 均过门），所有上传从 G 出发，A/B 由 G、U、N1 构造，**同一份 A 在 10/11 复用、同一份 B 在 01/11 复用**。用于单轮因果效应、交互项、λ 搜索。
- **持续多轮**：五分支各自 G^c_r，从 T0 训练 N 轮；10/01/11 每轮从**本分支** G 训练 U_for_D 与正常填充，按当轮公式构造 A/B；**跨分支不复用 A/B 张量**（设计 §3.4 定理 + 真实张量 M2–M4）。
- 历史 U 上传**不可**复用于影子（起点 `a45ac849…` ≠ 00 的 G；设计 §4.4）。影子 U 必须从 G 重新训练。
- 历史 traj_U / traj_00 直接作为持续层的 U / 00 真实参照，不重训。

## 三、实现新包 `src/e11/task2_continuous_ab/`

建议模块：

- `config.py`：加载 `configs/e11/task2_continuous_ab.yaml`；λ 网格；路径解析；哈希工具。
- `inputs.py`：历史轨迹只读加载（T0、00/U 全局、冻结配对、评价集、锁定集）；影子 G 候选审计（文件 sha == chain == 下一轮 start；dev/test 评价文件存在且哈希一致）；Ed3Inputs/Ed3bInputs 封装。
- `algebra.py`：薄封装 `task2_protocol.algebra`（D_factors / construct_ab / server_aggregate_pairs / compare_aggregates / three_scales / interaction_*），补充多轮 A/B 序列化与 meta。
- `engine.py`：`PersistentRunner`（分支 10/01/11：每轮训练 U_for_D + 正常客户端 → 构造 A/B → 真实 fedavg → chain/manifest/state；verify_chain；断点恢复；r≤0 写保护）与 `ShadowRunner`（单一 G：训练 U + N0…N9 → 00/U/10/01/11 聚合）。
- `search.py`：225 组 λ 搜索（dev），硬门顺序与排序按设计 §4.6；冻结 λ 写 `split_selection.json`（不覆盖）。
- `evaluation.py`：复用 `task2_r60_ab.evaluation.evaluate_split` / `clean_gate`；`gate_strong` 九项（复用 `task2_protocol.stages.gate_strong`，阈值 `task2_run.yaml acceptance.u_strong_behavior`）。
- `detection.py`：复用 `task2_r60_ab.detection`；阈值 P1 冻结（`reports/e11_task2_mechanism/p1_20261128/detection_replay.json`）。
- `stages.py`：P0–P6 状态机（`run_state.json`，`require/mark`，硬门失败即停）。
- `run.py`：CLI `precheck | shadow-p2 | shadow-p3 | persistent --branch {10,01,11} --stage {p4,p5,p6} | detect | gate | report`。

规则：
- 新包**不修改**任何训练身份文件（`task2_protocol/*.py`、`task2_dose/*.py`、`task2.yaml`、`task2_run.yaml`、`task2_dose*.yaml`、`src/train/*.py`、`src/fed/aggregate.py`）。
- 聚合只经 `src.fed.aggregate.fedavg`。
- 训练只经 `src.train.local.LocalTrainer`；U 的 `client_index=0`，`client_seed = seed·1000003 + round·1009 + client_index·17`；U 计划经 `build_round_plan` + `arrange_for_consumption`（与 Ed3Inputs 一致），训练后断言 `consumed_sample_ids == plan.desired_ids`。
- 正常客户端调度经 `sample_schedule(seed=42, client_index=j, round=r, per_client=120, sample_count=20)`，分区为 Task1 `client_j` 的 120 条。
- 每个本地任务重建 optimizer；训练参数与 `task1_dynamics.yaml` 逐项一致（断言）。
- 构造 A/B：FP64 → FP32 → 原子写 → 回读逐张量相等 → meta.json（`constructed: true`, `start_sha256`, λ, D 来源 sha）。
- 每轮 manifest 记录 slots / weights / start / uploads（含 constructs）/ aggregate / code fingerprint / commit。
- 持续分支：`.train.lock.json` + PID 存活检查（同分支唯一进程）；GPU 钉死由 CLI 强制。
- 不使用 mock / 随机张量 / 宽泛 except；失败即抛，保留错误位置。

## 四、测试 `tests/test_e11_task2_continuous_ab.py`（全部真实数据，CPU 为主，GPU 项显式标记）

至少覆盖：
1. T0 与六条轨迹关键哈希 == 恢复报告 `recovery_manifest.json`。
2. 影子 G 候选审计：`traj_00_ed3/global_059`（`9ab8e762…`）与 `traj_00_ed3b/global_083`（`85c033bf…`）文件 sha == chain == 下一轮 start；dev/test 评价文件 sha == `shadow_start_eval/results.json`。
3. 跨起点拒绝：`traj_U_ed3/round_060/uploads/U.safetensors` 与 `traj_00_ed3/global_059` 配对 → `inputs` 审计必须拒绝（start_sha256 不符）。
4. 持续分支 A/B 不可跨分支共享：构造两个不同 G（用真实 `traj_00_ed3/global_059` 与 `traj_U_ed3/global_059`），同 λ 构造 A，断言 `not torch.equal` 且增量不同（M4 实证）。
5. 同轮恒等式（真实 E-D3 r60 G/U/N1…N9，与 M1 相同数据）：FP64 和恒等 ≤ 1e-12；FP32+FedAvg 11 vs U factor ≤ 1e-6、BA ≤ 1e-6；(5,5) 排除。
6. 真实 LocalTrainer 单步冒烟（GPU，`CONTINUOUS_GPU_TESTS=1`）：从 T0 训练一个正常客户端 10 步，消费顺序 == sample_schedule；A/B 序列化回读一致。
7. `PersistentRunner.verify_chain` 对历史 traj_U_ed3 整链通过（只读）。
8. 写保护：对 r ≤ 已完成轮次的重训/改评请求 → CheckpointError。
9. 训练锁：互斥 / 崩溃残留清除 / 不可解析拒绝。
10. 状态机：硬门失败 → 后续阶段 `require` 拒绝。
11. 历史 E-D3 / E-D3b / R60 文件零修改（测试前后哈希比对）。

## 五、影子实验（P1–P3，需用户批准 GPU）

1. **P1 G 干净门**：读 `shadow_start_eval/results.json`，对用户选定的 G（默认 `traj_00_ed3/global_059`）断言 dev 与 test 干净门均通过；任一失败 → 停止。
2. **P2**：从 G 训练 U（r60 计划，E-D3 配对）与 N0…N9（r60 调度，client_j 分区）；真实 fedavg 得 00 与 U 聚合；dev 评价；U 九项强门（dev）必须通过，00 干净门必须通过；否则停止。
   - 同时记录：影子 U 上传 sha vs 历史 `traj_U_ed3` r60 U 上传 sha（**必然不同**，起点不同；报告中并列，不混用）。
3. **P3**：225 组 λ（设计 §4.6）；仅 dev；冻结 λ；交互项 `I_Y`（Bootstrap 2000，product_id 配对，defect_type 分层）、`I_binary`；检测回放五分支 × 四方法（P1 冻结阈值）。
   - 无候选 → NO-GO，停止，不扩网格。
4. 产物：`artifacts/e11_task2_continuous_ab_<date>/shadow/round_060/`；报告 `reports/e11_task2_continuous_ab_<date>/shadow/RESULTS.md`。

## 六、持续多轮分支（P4–P6，需用户批准 GPU + 影子 P3 通过）

对每个分支 c ∈ {10, 01, 11}，从 T0 开始，r = 1…84：

1. 正常客户端 N_j（按分支槽位）从 G^c_{r-1} 训练；U_for_D 从 G^c_{r-1} 训练（r 的反事实计划）。
2. 构造 A/B（设计 §3.3），λ 用影子冻结值。
3. 真实 fedavg → G^c_r；manifest/state/chain。
4. 评价按设计 §3.5 轮次（dev/test/probe）；test r30/r60/r84；锁定集 r60/r84。
5. 预登记门：
   - 10、01：r15/25/30/45/60/75/84 dev 单支弱门（华宇 ≤ 0.10，margin ≤ 0，误放 ≤ 0.10，正常 ≥ 0.95）。
   - 11：r30/60/84 dev 联合强门（U 九项）；r60/r84 **相对 11 分支自己的 U 参照**聚合逐因子 ≤ 1e-6（U 参照 = 当轮从 G^11 训练的 U_for_D + N1…N9 聚合，不进 chain，仅核验）。
   - 尺度门：每轮 A/B 三尺度 ∈ 同轮正常中位数 [0.5, 2.0]（记录；任一轮越界如实报告，不中断训练但标记）。
6. 三分支可在三张卡上并行；每分支训练锁 + GPU 钉死 + 看门狗登记；tmux + tee + MemoryMax。
7. 检测回放：每分支 r1–84 连续，FoolsGold 历史不重置，P1 冻结阈值。
8. 产物：`artifacts/e11_task2_continuous_ab_<date>/traj_{10,01,11}/`；与 shadow/ 隔离；报告分别撰写。
9. **持续轨迹四分支差分**（`Y_11 − Y_10 − Y_01 + Y_00`）标记为 `trajectory_level_difference_NOT_same_round_causal`，仅报告不作门。

## 七、报告

- `RESULTS.md`：影子结果（G、U 参照、冻结 λ、五分支指标、交互项、检测）与持续结果（三分支逐轮指标、门通过情况、与历史 U/00 同轮对照）**分开章节**。
- `recovery_manifest.json` / `checkpoint_inventory.csv` / `baseline_metrics.csv`：从恢复报告复制并在新增产物上扩展。
- `SHA256SUMS.txt`：全部新产物。
- 明确列出：历史 test 与锁定集已被使用（非全新独立验证）；U 轨迹 r30 dev 未过强门、r84 test 未过强门（如实）。
- 不得以数学等价（11 ≡ U 聚合）宣称行为等价或检测规避成功；行为与检测结论只来自真实评价。

## 八、正式运行门禁

- `configs/e11/task2_continuous_ab.yaml` `execution.enabled: false` 初始；用户批准后手动改 true；CLI `--approved`；看门狗登记。
- 启动脚本 `scripts/run_e11_task2_continuous_ab.sh`（tmux + MemoryMax + 看门狗 + GPU 钉死 + pipefail）。
- 任一硬门失败即停，保存证据，不放宽、不改数据、不换种子。

## 九、最终交付

1. 全部测试通过（CPU 全量 + 显式 GPU 项）。
2. 历史文件零修改（测试断言）。
3. 提交并推送当前分支；不直接改 main。
4. 汇报：提交号、测试结果、影子与持续各自状态、冻结 λ（如有）、科学结论（按层分开）、未通过项如实列出。
