# 数学定义 → 代码逐项映射

数学真源：`docs/experiments/E11_TASK2_U12_AB_MATH.md`（§1–§10）。代码：`src/e11/task2_u12_ab/`。
"证据"一列中，`test_*` 为 `tests/test_e11_task2_u12_ab.py` 的测试名，`verify-math` 为 `p1_real_tensor_math_check.json`。

| 数学条目 | 代码实现 | 证据 |
|---|---|---|
| **§1** P = `lora_A.weight` (r, d_in)，Q = `lora_B.weight` (d_out, r)，r=8、α=16、s=2 | `algebra.py` 模块记号；`config.LORA_RANK/LORA_ALPHA/SCALE`；`inputs.CORE_TRAINING_FILES` 钉住 `train/model.py`、`task1_dynamics.yaml` | 真实张量形状见 `CODE_AUDIT.md` §2.1；`test_task1_frozen_inputs_and_normal_partitions` |
| **§1** fedavg：逐因子 FP64 加权平均后转回 FP32，10 个上传、权重 0.1 | `algebra.server_aggregate` / `client_weights` → 仓库 `src.fed.aggregate.fedavg`（本包唯一聚合入口；10 以外的上传数被拒绝） | `test_branch_slots_and_weights`（独立复算逐位相等）；`test_real_fedavg_reproduces_historical_aggregates`（14 个同轮源逐位复现历史聚合文件） |
| **§2** U12 聚合因子 = (U1+U2+ΣN2…N9)/10 | `config.BRANCH_SLOTS["U12"]`；`engine.run_round` 按槽位顺序调用真实 fedavg | `test_engine_real_branches_round1[U12]`（与历史 U 分支聚合逐位相同） |
| **§3** 因子和 ⇒ P̄_AB = P̄_U12、Q̄_AB = Q̄_U12 ⇒ W_AB = W_U12 | `algebra.verify_constructed_uploads`（FP64 / FP32 因子和门）；`algebra.aggregate_difference`（`server_aggregate_rel` 门 1e-5） | `test_symmetric_mixing_on_real_tensors`（λ=0/0.25/0.5，196 模块）；verify-math（14 源 × 11 λ） |
| **§3** 条件 1：相同全局起点 | 上传 meta 的 `start_sha256` 必须等于本轮起点文件哈希（`engine.verify_committed_upload`）；AB 复用 U12 上传前比较两分支起点张量 `state_digest` | `test_engine_cross_branch_reuse_requires_identical_G` |
| **§3** 条件 2：完全相同的 N2…N9 上传 | AB 逐字节复制 U12 的同轮上传并记录 `reused_from`；`engine.verify_joint_series` 逐轮比较 U1/U2 上传 | `test_engine_constructed_branches_round1` |
| **§3** 条件 3、4：十客户端、等权 0.1 | `server_aggregate(flats, n=10)`；`client_weights()` 断言每个权重为 0.1 | `test_branch_slots_and_weights` |
| **§3** 条件 5：FP32 回读后满足预登记误差门 | `config.numerical_tolerances`（1e-12 / 1e-6 / 1e-5，来自设计配置） | verify-math `gates` |
| **§4** P_A=(1−λ)P_U1+λP_U2，P_B=λP_U1+(1−λ)P_U2，Q 同；全部模块与因子共用一个 λ | `algebra.construct_ab(U1, U2, lam)`（接口只有三个输入；FP64）；`construct_fp32` 完成 FP64→FP32 | `algebra.direct_formula_error`（半 ulp 门）；`test_negative_controls_are_rejected` |
| **§4** 因子和与 λ 无关 | `factor_sum_errors` 对任意 λ 计算 | 11 个 λ 全部通过 FP64 门 |
| **§4.1** λ=0：A=U1、B=U2；λ=0.5：A=B=中点 | `verify_constructed_uploads` 的 `endpoints` 检查 | `test_symmetric_mixing_on_real_tensors` |
| **§4.2** rank=8 保持 | `algebra.shape_report`；`verify_math.numerical_rank`（末层 7 模块 SVD） | verify-math `numerical_rank_le_8_last_layer`（σ₉/σ₁ ≈ 1e-15） |
| **§4.3** 候选 λ∈{0,0.05,…,0.50}；选最小通过者；无则停止；检测不参与 | `config.lambda_grid`（Decimal 累加）；`evaluate.select_lambda` / `select_lambda_development`；`shadow.Shadow.search`（对每个 λ 评价 A、B） | `test_lambda_selection_rules`、`test_math_doc_formulas_match_code`（shadow/evaluate 不导入 detect） |
| **§5** 有效矩阵相加不是服务器等价的必要条件 | 未实现（非本方案定义）；引擎比较的是服务器聚合输出的因子 | — |
| **§6** 七分支与三组匹配比较 | `config.BRANCH_SLOTS`、`engine.training_plan` | `test_config_equals_design_doc_tables`（解析设计文档 F4 表） |
| **§6** I_U = Y_U12−Y_U1−Y_U2+Y_00；I_AB = Y_AB−Y_A−Y_B+Y_00 | `evaluate.interaction_table` / `interaction_summary`（product_id 配对、defect_type 分层 Bootstrap） | `test_interaction_matches_historical_implementation`（与历史实现逐条一致） |
| **§7** 每客户端 1140 普通 + 60 反事实；每轮合计 38 普通 + 2 反事实 | `data_split.consumption_plan` / `consumption_checks` | `test_round_consumption_plan` |
| **§7.1** U1/U2 各 120 条，与 N0…N9 零重叠；按 source / category / prompt length bin 分层 | `data_split.build_ordinary_split` | `test_u1_u2_ordinary_split`、`test_pool_below_240_stops` |
| **§7.2** 十个六轮区间各三对三；S = Σ(n_U1−n_U2)²/(n_U1+n_U2+1)；累计计数；最小 S；同分取 U1 配对 ID 字典序 | `data_split.assign_pairs` / `stratified_score`（`Fraction` 精确计算，同分判定不受浮点影响）；`load_pairs_60`（严重程度按 product_id 关联 items.jsonl） | `test_pair_assignment`、`test_pair_assignment_is_the_minimal_score_choice`（独立实现重算每个区间的 20 个候选） |
| **§8** 归纳条件：每轮起点相同 + 相同上传 + 因子和 ⇒ 下一轮相同 | 引擎逐轮哈希链（`Trajectory.verify_chain`）；AB 分支每轮 `joint_vs_U12`；独立阶段 `verify-joint` | `test_engine_constructed_branches_round1`、`test_engine_00_round1_reproduces_historical_bitwise` |
| **§9** 数学关系不保证的事项 | 只能由真实模型评价回答（`evaluate.py`），代码中不存在任何由因子和推出行为的捷径 | 门函数均以评价摘要为输入：`test_gates_on_real_historical_evaluations` |
| **§10** 真实张量验证 7 项 | `verify_math.run_math_check`（FP64 构造与因和、FP32 序列化回读、形状/rank/dtype、真实 fedavg、U12 vs AB 聚合、全模块逐模块误差、输入/代码/配置/输出哈希） | `p1_real_tensor_math_check.json` + `p1_real_tensor_math_check_per_module.jsonl.gz` |

## 误差口径（预登记门的作用位置）

| 名称 | 定义 | 门 | 154 项核验的最差值（真实历史张量） |
|---|---|---|---|
| `fp64_factor_sum_rel` | ‖(P_A+P_B)−(P_U1+P_U2)‖_F / ‖P_U1+P_U2‖_F（Q 同；全模块拼接），FP64 构造 | 1e-12 | 0 – 6.04e-17 |
| `fp32_factor_sum_rel` | 同上，对 safetensors 序列化回读的 FP32 A、B | 1e-6 | 7.4e-9 – 3.21e-8（λ=0 为 0） |
| `direct_formula` | 回读张量与 (1−λ)U1+λU2 的逐元素相对差 | ≤ 2⁻²⁴（FP32 半 ulp） | ≤ 5.96e-8 |
| `server_aggregate_rel`（Q3） | max(‖P̄_AB−P̄_U12‖_F / ‖P̄_U12‖_F, ‖Q̄_AB−Q̄_U12‖_F / ‖Q̄_U12‖_F) | **1e-5** | 0（λ=0）– 2.06e-8 |
| `effective_update_rel`（Q6） | ‖s(Q̄_AB·P̄_AB − Q̄_U12·P̄_U12)‖_F / ‖s(Q̄_U12·P̄_U12 − Q_G·P_G)‖_F（FP64 稠密路径） | **1e-5** | 0（λ=0）– 3.30e-7 |

持续训练与核验（`algebra.aggregate_equivalence_gate`、`engine._verify_joint`、`engine.verify_joint_series`、`shadow.math_record`、`verify_math`）**必须同时满足 `server_aggregate_rel ≤ 1e-5` 与 `effective_update_rel ≤ 1e-5`，禁止使用逐位相等作为唯一判据**；有效权重相对误差、逐位相等张量数与逐位相等轮次作为诊断量同时报告。
