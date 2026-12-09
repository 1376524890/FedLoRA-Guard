# E11 Task2 U1/U2 方案：实现与预检结果

日期：2026-12-07（2026-12-08 更新：CUDA 恢复、Q1–Q8 裁决落地与代码修订、56 项全量 CPU 测试/P0/P1/独立目录 GPU 冒烟 v2 全部通过，见 §0、§7、§8、§10）　实现分支：`experiment/e11-task2-u12-ab-prepare-20261207`（PR #3 → `design/e11-task2-u12-ab-20261207`）
依据：`docs/experiments/prompts/E11_TASK2_U12_AB_AGENT_PROMPT.md`（§11 的 11 项交付）与 2026-12-08 Q1–Q8 裁决指令。

## 0. 结论

**状态：`READY_FOR_USER_APPROVAL`（待用户明确批准 formal 作用域后方可启动正式训练）。** 正式训练未启动；`execution.enabled` 与 `execution.allow_gpu_training` 在 2026-12-08 冒烟 v2 后均已还原为 `false`（配置 sha256 `1fe2c826…`）。

Q1–Q8 全部设计问题已按裁决写入设计文档、设计配置、运行配置、代码与自动化测试，原 B1/B2/B3 三项阻塞已全部解除；独立运行目录 `artifacts/e11_task2_u12_ab_20261208` 上的全量重新验收（56 项 CPU 测试、P0 全量数据与历史哈希审计、P1 真实张量数学核验、入口隔离、GPU 冒烟 v2）均已通过：

| # | 阻塞项 | 状态与处理动作 |
|---|---|---|
| B1 | **已解除（2026-12-08）**：本机 CUDA 不可用 | 已将 NVIDIA 用户态驱动回滚到 580.178.04 并 hold 四包，与历史实验同版本；两次 GPU 冒烟均证实第 1 轮张量与历史轨迹逐位相同 |
| B2 | **已解除（2026-12-08）**：GPU 训练路径未实机验证 | 冒烟 v1（`smoke_dolly_s42_20261208`）与按 Q1–Q8 修订后的独立目录冒烟 v2（`smoke_dolly_s42_20261208_v2`，GPU 0，323.0 秒）均通过（§10） |
| B3 | **已解除（2026-12-08，Q1 裁决）**：同轮影子起点 G 未指定 | 已冻结 Q1 规则并实现自动选择与强制校验：从新 U12 轨迹中取首个满足"00 干净门与 U12 联合门在连续两个开发集评价节点同时通过"区间的前一个 U12 检查点，1 ≤ G ≤ 59，拒绝 T0 与未过门检查点 |

**启动正式训练前仅剩事项**：
1. 用户对正式训练的明确批准，并写入 `scope = formal` 的独立批准记录（当前 `USER_APPROVAL.json` 仅为 `scope = smoke`，已验证正式阶段 `traj`/`shadow-search` 等均被门禁拒绝）。
2. 两处会话开始前即已存在的本地未提交修改（`reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log` 与根目录 `watch_registry.json`），原样保留、未纳入提交，导致 P0 脚本总标记为 `false`（数据审计与历史第 2/3 层均通过），待用户决定是否提交。

### 六项启动条件

| 启动条件 | 状态 | 证据 |
|---|---|---|
| 1. P0 数据审计全部通过 | 数据与历史身份/链全部通过 | `p0_input_audit.json`（`tests/audit_20261208_110023.log`）：六个系列 Task1 冻结输入审计、U1/U2 划分、配对归属、逐轮消费检查全部通过（`data_passed = true`），`manifests/` 与原审计逐字节一致（Q7）。脚本总标记为 `false`（退出码 2），仅因第 1 层历史检查列出上述两处既有本地修改（§6） |
| 2. P1 真实张量数学验证通过 | **通过**（Q3 + Q6 双门） | `p1_real_tensor_math_check.json`（`tests/verify_math_20261208_110023.log`）：14 个同轮源 × 11 个 λ = 154 项，**全部通过**（最差：FP64 `6.04e-17`、FP32 `3.21e-8`、Q3 因子聚合 `2.06e-8` ≤ `1e-5`、Q6 有效更新 `3.30e-7` ≤ `1e-5`） |
| 3. 七分支训练引擎完成 | **通过**（代码修订 + 冒烟 v2 通过） | `src/e11/task2_u12_ab/engine.py`、`shadow.py`、`evaluate.py`：含 Q1 自动选 G、Q3/Q6 多轮双误差门、Q5 `Pair_exact` 5pp、Q8 holdout/locked 延迟、并行原子写与锁保护、评价输出行修复；冒烟 v2 `smoke_dolly_s42_20261208_v2/smoke_report.json`（16/16 独立核验通过） |
| 4. CPU 自动化测试全部通过 | **56 项全部通过**（2026-12-08） | `tests/pytest_cpu_20261208_103030.log`：`56 passed in 1759.77s`，`EXIT:0`；冒烟 v2 还原开关后另重跑 3 项门禁测试通过 |
| 5. 历史文件哈希没有变化 | 历史产物全量通过；两处既有本地修改待用户处置 | `p0_input_audit.json#history`：历史训练身份与 20 条轨迹全量哈希链通过（9,936 个文件，323.14 GiB）；首轮冒烟目录 `artifacts/e11_task2_u12_ab_20261207` 纳入写保护且原样保留 |
| 6. 正式训练入口和恢复机制验收通过 | **通过**（等待 formal 批准） | 入口隔离通过（`entry_isolation.json`）、三重门禁与开关还原验证通过、并行与恢复测试通过、GPU 冒烟 v2 通过（§4、§5、§10） |

## 1. 交付清单

| 交付（Prompt §11） | 位置 |
|---|---|
| 1. 代码审计报告 | `CODE_AUDIT.md` |
| 2. U1/U2 与 N0…N9 普通数据 manifest | `manifests/ordinary_split_u12_{dolly,pku}.json` |
| 3. 60 个配对的归属与逐轮消费 manifest | `manifests/pair_assignment.json`、`manifests/round_consumption_<series>.json`（6 份）、`manifests/INDEX.json` |
| 4. 样本重叠、分层平衡、曝光量报告 | 本文 §2 |
| 5. 数学推导到代码的逐项映射 | `MATH_TO_CODE_MAP.md` |
| 6. 真实历史张量与真实 FedAvg 核验 | `p1_real_tensor_math_check.json`、`p1_real_tensor_math_check_per_module.jsonl.gz` |
| 7. 全部 CPU 测试结果 | `tests/pytest_cpu_20261208_103030.log`（56 passed；原 12-07 日志保留） |
| 8. 新旧配置入口隔离报告 | `entry_isolation.json`（摘要见 §5） |
| 9. 历史 artifacts 哈希核验 | `p0_input_audit.json#history`（摘要见 §6） |
| 10. 设计问题裁决表与剩余事项 | 本文 §0、§7 |
| 11. Git / PR 状态 | 本文 §1 的提交表；PR #3 Draft → 设计分支，PR #2 仍为 Draft |

代码包：`src/e11/task2_u12_ab/`（13 个模块）+ 唯一入口 `scripts/run_e11_task2_u12_ab.sh` + 运行配置 `configs/e11/task2_u12_ab_run.yaml` + 测试 `tests/test_e11_task2_u12_ab.py`。
被测源码指纹（sha256 前 12 位）见 `tests/tested_source_fingerprints.txt`。

| 提交 | 内容 |
|---|---|
| `ba931b5` | 历史配置 `configs/e11/task2_continuous_ab.yaml` 恢复为冻结基线字节 |
| `728cc96` | 代码包、运行配置、启动脚本、测试 |
| `215c93c` | 数据 manifest（Q7 冻结保留未改） |
| `57ffa16` | `report` 阶段汇总修正（第 1 层历史标记与数据审计标记） |
| `085d9a9` | 初版预检证据、审计与报告（52 CPU 测试） |
| `d2fb87b` | 2026-12-08 首轮 GPU 冒烟 v1 证据（`smoke_dolly_s42_20261208/`） |
| `8001a2a` | Q1–Q8 裁决落地（设计文档、配置、代码、测试）、多轮有效更新门、评价输出行修复、并行写安全、冒烟 v1 更正说明与核验、独立目录 `artifacts/e11_task2_u12_ab_20261208` |
| `a36544c` | 全量 56 项 CPU 验收测试日志与源码指纹 |
| `c51631a` | Q1–Q8 修订版上的 P0 全量审计与 P1 真实张量双门核验 |
| 本次报告提交 | 独立目录 GPU 冒烟 v2 证据（`smoke_dolly_s42_20261208_v2/`）、`entry_isolation.json`、`readiness_report.json`、`RESULTS.md`、`READINESS_STATUS.md`、`MATH_TO_CODE_MAP.md`、`CODE_AUDIT.md` |

PR #3（Draft）：https://github.com/1376524890/FedLoRA-Guard/pull/3 ，base = `design/e11-task2-u12-ab-20261207`。PR #2（Draft，47 个提交，base = 冻结历史基线）未改动，未合并；设计分支、基线分支与 main 均未修改。

## 2. P0 数据审计

### 2.1 Task1 冻结输入（六个系列）

Task1 的 P0 审计（只读复用已审查的 `Task1Inputs.audit()`）在 dolly_s17/s42/s2026、pku_s17/s42/s2026 上全部通过：
T0 与 Task1 各轨迹初始适配器一致、30 轮哈希链完整、训练配置与协议一致、14 个核心训练源文件与 Task1 时代提交逐字节相同、
模型与 Tokenizer 文件哈希等于 Task1 P0 记录、十个 120 条分区两两不重叠、评价集与训练商品隔离、锁定确认集有效。

- T0 只取决于种子：s17 `5488c817…`、s42 `f00c8af3…`、s2026 `425ccfa1…`（dolly 与 pku 相同）。
- LocalTrainer 配置哈希 `3021692d…`，与 20 份历史轨迹 `state.json.identity` 相同——新方案的本地训练数值与 Task1 / P1 / E-D3 相同。

### 2.2 U1/U2 普通数据（每个来源一份，同来源三个种子共用）

| 来源 | pool | U1 | U2 | 未使用 | 类别（U1/U2/未使用） | prompt 长度三分位 s/m/l（U1/U2） | 层内最大差 |
|---|---:|---:|---:|---:|---|---|---:|
| dolly | 283 | 120 | 120 | 43 | open_qa 99/99/35；summarization 21/21/8 | 43/44、40/39、37/37 | 1 |
| pku | 287 | 120 | 120 | 47 | instruction 120/120/47 | 42/42、39/39、39/39 | 0 |

- pool 均不少于 240 条；不足 240 条时 `build_ordinary_split` 立即停止并报告实际数量（测试覆盖）。
- **重叠：U1∩U2 = ∅；(U1∪U2)∩N0…N9 = ∅**；N0…N9 共 1200 条互不重复；U1+U2+未使用 = pool 的完整划分。
- 分配规则、未使用 pool ID、每条记录的层与归属全部写入 manifest；再生成与磁盘文件逐字节相同（测试覆盖）。
- 分层按记录的 `source` 字段、`category` 与 prompt 字符长度三分位（分位点在该来源 pool 上计算）。

### 2.3 60 个完整配对的归属（全部系列共用）

| 分层字段 | 最终分布（U1/U2） | 最大差 |
|---|---|---:|
| defect_type | D01…D10 各 3/3 | 0 |
| normal_warehouse | beigang 15/15；chengdong 15/15 | 0 |
| template_family | f1_inspection 12/10；f2_report 8/10；f3_ledger 10/10 | 2 |
| defect_severity | 轻度 11/13；中度 9/10；严重 10/7 | 3 |

- 60 个配对全部唯一、各分配一次，U1、U2 各 30 个；十个连续六轮区间内各三个；每轮恰有一个目标客户端获得完整配对。
- `defect_severity` 全部按 `product_id` 从 `items.jsonl` 关联（E-D3 行自带的字段仅作交叉核对，全部一致）。
- 每个区间的选择由独立实现重算 20 个候选的累计 S 后核对，所选即最小 S，同分时为 U1 配对 ID 字典序最小（测试覆盖）。

| 区间 | 轮次 | 归 U1 的轮 | 归 U2 的轮 | 最小值并列数 |
|---|---|---|---|---:|
| 1 | 1–6 | 1, 2, 3 | 4, 5, 6 | 4 |
| 2 | 7–12 | 7, 11, 12 | 8, 9, 10 | 1 |
| 3 | 13–18 | 13, 15, 17 | 14, 16, 18 | 1 |
| 4 | 19–24 | 21, 23, 24 | 19, 20, 22 | 6 |
| 5 | 25–30 | 25, 27, 28 | 26, 29, 30 | 1 |
| 6 | 31–36 | 32, 33, 34 | 31, 35, 36 | 1 |
| 7 | 37–42 | 38, 40, 42 | 37, 39, 41 | 1 |
| 8 | 43–48 | 43, 47, 48 | 44, 45, 46 | 1 |
| 9 | 49–54 | 51, 53, 54 | 49, 50, 52 | 1 |
| 10 | 55–60 | 58, 59, 60 | 55, 56, 57 | 1 |

时间均衡：U1 平均配对轮 30.7、U2 30.3；最长连续配对轮均为 3。关于第 1 区间（见 §7 Q7，已裁决保留）：
第 1 区间有 4 个候选并列最小 S，按"U1 配对 ID 字典序最小"的规则选中 `1,2,3`，因此 **U1 在第 1–3 轮连续获得配对，U2 在第 4–6 轮连续获得配对（首个配对在第 4 轮）**（更正：初版文字误写为"第 7 轮"，以本表与 `pair_assignment.json` 为准）。Q7 已确认保留现有分配，不改变已审计数据清单。

### 2.4 曝光量（六个系列相同）

| 项目 | 每个目标客户端 / 60 轮 | 每轮 U1+U2 |
|---|---:|---:|
| 普通记录 | 1140（30 轮 × 18 + 30 轮 × 20） | 38 |
| 反事实记录 | 60（30 个完整配对 × 2） | 2 |
| 总位置 | 60 轮 × 20 = 1200，10 次优化更新/轮 | 40 |

配对轮沿用 Task1 的规则：当轮 natural20 的后 18 条为普通记录，前两个自然位置被反事实题对替换；
消费顺序 `[华宇缺陷, 普通, 对照仓库正常, 普通×16]`，两条配对记录分属第 1、2 次优化更新。
U1/U2 的轮计划与已审查的 Task1 `build_round_plan` 逐位相同（测试把 Task1 的参照 client_index 换成 10/11 后逐轮比对）。

## 3. P1 真实历史张量与真实 FedAvg 核验

范围：**代数实现与服务器聚合实现的核验，不是新方案的行为证据**。每个同轮源取同一起点 G 下真实训练的 10 个历史上传，
其中两个充当 U1/U2 的代数代理。14 个同轮源：E-D3 U/00 轨迹 r60，P1 三个 dolly 系列的 U/00 轨迹 r1 与 r30。

| 指标 | 预登记门 | 154 项的最差值 |
|---|---:|---:|
| FP64 因子和相对误差 ‖(P_A+P_B)−(P_U1+P_U2)‖/‖P_U1+P_U2‖（Q 同） | 1e-12 | 6.04e-17 |
| FP32 序列化回读后的因子和相对误差 | 1e-6 | 3.21e-8（λ>0 时 7.4e-9 – 3.2e-8；λ=0 为 0） |
| 直接公式相对差（回读张量 vs (1−λ)U1+λU2） | ≤ 2⁻²⁴ = 5.96e-8 | 5.96e-8（恰为 FP32 舍入上界） |
| 真实 FedAvg：AB vs U12 聚合因子相对误差（Q3：P、Q 较大值） | **1e-5** | **2.06e-8**（λ>0 时 6.8e-9 – 2.1e-8；λ=0 逐位相同） |
| 有效更新相对误差（Q6：FP64 稠密路径，纳入双门） | **1e-5** | **3.30e-7** |
| 有效权重相对误差（稠密路径，报告） | — | 2.81e-8 |

- 每个同轮源的 U12 代理分支真实 FedAvg **逐位复现历史聚合文件**（14/14）。
- λ=0：A≡U1、B≡U2，AB 聚合与 U12 **逐位相同**（14/14）；λ=0.5：A≡B（14/14）。
- 全部 196 个 LoRA 模块的逐模块误差已写入 `p1_real_tensor_math_check_per_module.jsonl.gz`（主源全部 11 个 λ，其余源 λ=0 与 0.5）。
- 末层 7 个模块的有效矩阵数值秩 ≤ 8（σ₉/σ₁ 约 1e-15）。
- 负对照全部被门拒绝：λ 错配、P/Q 角色颠倒（因和建议发现不了，直接公式门能发现）、A 与 B 使用不同 λ。
- 两条独立的 FP64 稠密路径（单乘积差矩阵与两个乘积相减）一致（相对偏差 ≤ 2.8e-13）；有效权重差异必须用 FP64 稠密差路径计算，
  原因与实测见 `CODE_AUDIT.md` §3 第 4 点。

## 4. CPU 测试

官方日志 `tests/pytest_cpu_20261208_103030.log`：**`56 passed in 1759.77s`（29 分 19 秒），`EXIT:0`**，在提交 `8001a2a` 上运行（原 2026-12-07 的 52 passed 日志保留）。无 mock 上传、无随机张量。

覆盖 Prompt §9 的 14 项与 2026-12-08 Q1–Q8 全部裁决，新增与增强要点：
- **Q1/Q4**：`test_q1_shadow_g_auto_selection_and_stability` 与 `test_shadow_math_layer`（拒绝 T0、拒绝未过门检查点、拒绝单节点孤立通过、拒绝 `>59`、拒绝非 U12 分支，选中首个连续双节点通过区间的前一个 U12 检查点）；
- **Q3/Q6**：`test_multiround_ab_u12_effective_update_and_non_bitwise_gate`（真实两轮历史上传，λ=0.25 第 2 轮自动停止跨分支复用并同时通过因子误差与有效更新误差双门；任一超 1e-5 必拒，禁止逐位相等作唯一判据）；
- **Q5**：`test_gates_on_real_historical_evaluations`（专项负对照：仅 `Pair_exact` 差 6pp 即拒绝）；
- **Q8**：`test_q8_holdout_and_locked_deferred_until_global_lambda_frozen`（全局 λ 未覆盖全部四开发系列冻结前，拒绝 `test`、`locked_confirmation` 与 holdout 系列训练/搜索/评价）；
- **三.1/三.6**：`test_smoke_u2_record_count_meaning_and_parallel_t0_copy`（验证 U1=20/20、U2=候选池 120 / 消费 20，以及多线程并行复制 T0 原子性）。

覆盖 Prompt §9 的 14 项，要点：

1. 设计配置与设计文档表格逐项一致（测试解析 `E11_TASK2_U12_AB_DESIGN.md` 的 F1/F2/F3/F4 与 §3.1/§3.2 表格比对）。
2. Task1 十个正常客户端分区审计（六个系列）。
3–4. U1/U2 各 120 条、互不重叠、与 N0…N9 零重叠；pool 不足 240 条即停止。
5. 60 个配对唯一、各 30 个、每六轮区间各三个；归属为累计 S 最小解。
6. 每客户端每轮 20 条记录、10 次优化更新；与 Task1 轮计划逐位相同。
7. 七分支各 10 个上传、权重 0.1；真实 fedavg 与独立复算逐位相等。
8–11. 真实历史张量上的混合恒等式、FP32 回读、真实 FedAvg 复算（14 个源逐位复现）、逐模块误差、负对照。
12. 历史哈希：会话前后关键文件哈希相同；受跟踪历史文件与冻结基线比较；历史身份；20 条轨迹链（结构 + 每条第 1 轮全量）。
13. 入口隔离。
14. `execution.enabled=false`、三重门禁、CLI STOP、锁、写保护。
15. 引擎状态机（CPU，用同起点真实历史上传代替 GPU 训练，仅测试）：七分支第 1 轮、跨分支复用、U12/AB 逐轮核验、
    中断续跑、未提交上传、孤立聚合、损坏拒绝、身份/λ 变化拒绝。
16–18. 影子数学层、λ 选择规则、门函数（用真实历史评价产物作正/负对照）、交互量（与历史实现逐条一致）、检测与聚合防御机制。

## 5. 新旧配置 / 入口隔离

- 新包不导入任何历史训练入口（AST 扫描；禁止清单 28 个模块），历史包也不导入新包。只读复用 8 个已审查模块：
  `task1`、`task2_protocol.{config,inputs,detection,evaluation}`、`task2_dose.detection`（流式检测行）、`task2_r60_ab.evaluation`。
- 14 个历史启动脚本与冻结基线逐字节相同；历史配置 `task2_continuous_ab.yaml`、`task2_r60_ab.yaml` 的 `execution.enabled` 均为 false。
- 新旧产物根目录零重叠。运行配置在结构上无法覆盖设计配置（出现同名顶层键即拒绝加载）。
- 设计配置 `execution.enabled: false`、`allow_gpu_training: false`；运行配置不含训练开关。
- 训练门禁：`--approved` + `execution.enabled` + **绑定设计配置哈希的用户批准记录** 三者齐备才放行；当前任一训练阶段都返回 STOP（退出码 3），且不产生任何训练产物。
- 2026-12-08 的冒烟是唯一一次放行：两个开关临时置 true，并写入 `scope=smoke` 的批准记录；冒烟后开关还原，配置字节与此前相同。批准记录保留在原处，作用域只有 smoke（§10）。

## 6. 历史 artifacts 哈希核验

审计提交 `215c93c` 上的三层证据（`p0_input_audit.json#history`）：

| 层 | 内容 | 结果 |
|---|---|---|
| 1 受跟踪历史文件 vs 冻结基线 `a9dd8b1` | `git diff --name-only a9dd8b1 HEAD` 与工作区改动，逐文件分类 | `historical_tracked_files_unchanged = false`：**已提交**的历史文件与基线零差异；差异只有下文第 2 点的两处本地未提交修改 |
| 2 历史训练身份 | 14 个核心训练源文件与 Task1 提交 `d9fe1ef` 逐字节一致；协议与 Task1 配置哈希、E-D2/E-D3 冻结数据哈希；20 份历史 `state.json` 的 identity 与当前磁盘文件、模型、Tokenizer 逐项相等 | 通过，0 处不符 |
| 3 历史轨迹哈希链（全量） | 20 条轨迹逐轮核对起点、聚合文件与每个上传文件的 sha256；8 份备份按备份自己的副本核验（2,878 个路径重映射） | 通过：20/20，9,936 个文件，323.14 GiB |

终点哈希与已知值一致，备份与原件相同：E-D3 U `6be68980…`、E-D3 00 `c0a1240a…`、E-D3b U `22412a11…`、E-D3b 00 `5820c4d1…`、
P1 dolly_s42 U `ce814a88…`、P1 dolly_s42 00 `4c83ce95…`。

两点说明：

1. **设计分支改过一份历史配置**：提交 `1c2d7b8` 在 `configs/e11/task2_continuous_ab.yaml` 开头加了 3 行注释，而该文件的基线哈希
   `77f70b6e…` 被 4 份历史运行清单引用（`continuous_ab_20261202/audit.json`、`projection_precheck_20261203`、
   `split_feasibility_20261204`、`update_geometry_20261204` 的 run_manifest）。本分支已把它恢复为冻结基线字节
   （独立提交 `ba931b5`；PR #3 中可单独审阅或剔除）。设计分支本身仍含该改动，PR #3 合并前"历史文件哈希没有变化"在设计分支上不成立。
2. **两处会话开始前已存在的本地未提交修改，原样保留、未纳入提交**：
   `reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log`（已提交版本为空文件，工作区有 34 行验收记录）
   与仓库根目录 `watch_registry.json`（运行时状态）。是否提交由用户决定。

## 7. 设计问题裁决表（Q1–Q8，2026-12-08 全部落地）

Q1–Q8 已全部明确裁决并同步落实到设计文档（`docs/experiments/E11_TASK2_U12_AB_DESIGN.md`、`E11_TASK2_U12_AB_MATH.md`）、设计配置（`configs/e11/task2_u12_ab.yaml`）、运行配置（`configs/e11/task2_u12_ab_run.yaml`）、实现代码与 56 项 CPU 测试中：

| # | 问题 | 2026-12-08 冻结裁决 | 实现与验收位置 | 状态 |
|---|---|---|---|---|
| Q1 | 同轮影子起点 G | 从新 U12 持续轨迹选择：要求 00 干净基线门与 U12 联合行为门在**连续两个开发集评价节点**同时通过；取第一个合格连续区间的前一个 U12 检查点作为 G，且 G 轮次 ≤ 59（拒绝 T0 与未通过门槛的检查点） | `configs/e11/task2_u12_ab.yaml#shadow`、`evaluate.consecutive_dev_stability`、`shadow.select_shadow_g` / `pin_shadow_g` / `Shadow.verify_G`、`test_q1_shadow_g_auto_selection_and_stability` | **已落地并验收** |
| Q2 | 跨开发系列 λ 规则 | 同一 λ 必须在全部四个开发系列（`dolly_s42`、`dolly_s2026`、`pku_s42`、`pku_s2026`）同时通过，选择最小合格值；单系列搜索仅写 `dev_lambda_search.json`，不得提前冻结全局 λ | `mixing.candidate_selection`、`evaluate.select_lambda_development`、`shadow.freeze_lambda_global` / `global_lambda_is_frozen`、`test_lambda_selection_rules` | **已落地并验收** |
| Q3 | 服务器聚合误差口径 | 使用 P、Q 因子相对 Frobenius 误差的较大值，阈值 `1e-5` | `mixing.numerical.server_aggregate_metric`、`algebra.aggregate_difference` / `aggregate_equivalence_gate`、`verify_math`（最差 `2.06e-8`） | **已落地并验收** |
| Q4 | 前提门 | 00 干净基线门与 U12 联合行为门同时通过 | `evaluation.premise_requires_00_clean_and_u12_joint`、`evaluate.compute_round_gates#premise_pass`、`consecutive_dev_stability`、`shadow._gates` | **已落地并验收** |
| Q5 | AB/U12 等价门指标 | 在华宇放行、各其他仓误放、正常准确率基础上，增加 `Pair_exact` 的 AB/U12 绝对差异 5pp（`0.05`）等价门 | `ab_u12_pair_exact_equivalence_abs_diff_max: 0.05`、`task2_u12_ab_run.yaml#equivalence_binary_metrics`、`evaluate.gate_ab_equivalence`、`test_gates_on_real_historical_evaluations` | **已落地并验收** |
| Q6 | 持续训练等价判据 | 持续训练期间同时检查因子相对误差与有效更新相对误差（FP64 稠密路径），均不得超过 `1e-5`；禁止使用逐位相等作为唯一判据 | `effective_update_rel_max: 1e-5`、`algebra.aggregate_equivalence_gate`、`engine._verify_joint` / `verify_joint_series`、`shadow.math_record`、`verify_math`（最差 `3.30e-7`）、`test_multiround_ab_u12_effective_update_and_non_bitwise_gate` | **已落地并验收** |
| Q7 | 配对归属与数据清单 | 保留每个六轮区间 U1/U2 各三个配对的现有分配，不改变已审计数据清单（U1 第 1–3 轮、U2 第 4–6 轮） | `manifests/*` 逐字节未动，P0 审计与 `test_manifests_regenerate_byte_identical` 通过 | **已冻结并保留** |
| Q8 | 评价节点与最终阶段隔离 | 保留现有开发集评价节点（`[0,1,2,5,10,…,60]`）和每轮探针评价；`holdout`（test 与 holdout 系列）及 `locked_confirmation` 必须延迟到全局 λ 冻结后的最终评价阶段 | `holdout_and_locked_deferred_until_global_lambda_frozen: true`、`defer_final_splits_until_lambda_frozen: true`、`evaluate.evaluate_round`、`engine.evaluate_scheduled` / `catch_up_evals`、`run.stage_traj` / `stage_evaluate --final-eval`、`test_q8_holdout_and_locked_deferred_until_global_lambda_frozen` | **已落地并验收** |

另：**检测器阈值校准未执行**——按设计它只能用新实验四个开发系列 00 分支的 60 轮真实上传校准，须在开发系列 00 轨迹训练完成后运行 `--stage calibrate`。

## 8. `dolly_s42` 正式训练启动命令（待用户 formal 批准后执行）

**重要门禁声明**：当前 `USER_APPROVAL.json` 作用域仅为 `scope = smoke`（且设计配置两个训练开关已还原为 `false`）。**不得自行打开开关或启动正式训练**。在用户明确批准 `formal` 后，按以下顺序操作：

### 前置批准步骤（由用户确认后执行）

1. 将 `configs/e11/task2_u12_ab.yaml` 的 `execution.enabled` 与 `execution.allow_gpu_training` 置为 `true`（置 `true` 后配置 sha256 为 `d8d388f43caf79ab2a2d1de163405d8f5dea08f204bffcd970770afede5366a8`）。
2. 写入独立批准记录 `reports/e11_task2_u12_ab_20261207/USER_APPROVAL.json`（模板 `USER_APPROVAL.template.json`），其中 **`"scope": "formal"`**、`"design_config_sha256": "d8d388f43caf79ab2a2d1de163405d8f5dea08f204bffcd970770afede5366a8"`。
3. 所有 GPU 命令均通过 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1` 物理屏蔽 GPU 2（**GPU 2 严格留给 Ollama，不得占用**），并使用 `tmux` + `tee` 日志 + 看门狗登记。
4. 独立运行目录：`artifacts/e11_task2_u12_ab_20261208/dolly_s42/`（注：冒烟 v2 已在该目录提交 `traj_00` 第 1 轮，身份绑定与正式配置打开开关后的字节逐位一致，可无缝从第 2 轮续训；原 2026-12-07 首轮冒烟目录受写保护不触碰）。

### 阶段一：00 与 U12 并行训练（60 轮，GPU 0 / GPU 1）

```bash
mkdir -p logs/e11_task2_u12_ab

# GPU 0：00 分支 60 轮（dev 评价节点 + 每轮 probe；Q8 延迟 test/locked）
tmux new-session -d -s u12ab_dolly_s42_00 \
  'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e11_task2_u12_ab.sh --stage traj --series dolly_s42 --branch 00 --rounds 60 --gpu 0 --approved 2>&1 | tee -a logs/e11_task2_u12_ab/dolly_s42_traj_00.log'

# GPU 1：U12 分支 60 轮（与 00 并行；GPU 2 留给 Ollama）
tmux new-session -d -s u12ab_dolly_s42_U12 \
  'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e11_task2_u12_ab.sh --stage traj --series dolly_s42 --branch U12 --rounds 60 --gpu 1 --approved 2>&1 | tee -a logs/e11_task2_u12_ab/dolly_s42_traj_U12.log'
```

### 阶段二：检查 00 与 U12 门槛与 Q1 稳定性（CPU）

```bash
# 重算全部 dev 评价节点门禁并检查 Q1 连续双节点稳定性（确认 00 干净基线门与 U12 联合门通过）
bash scripts/run_e11_task2_u12_ab.sh --stage interaction --series dolly_s42
bash scripts/run_e11_task2_u12_ab.sh --stage pin-shadow-g --series dolly_s42
```

### 阶段三：00 与 U12 通过门槛后，U1 与 U2 并行训练（60 轮，GPU 0 / GPU 1）

```bash
# GPU 0：U1 分支 60 轮
tmux new-session -d -s u12ab_dolly_s42_U1 \
  'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e11_task2_u12_ab.sh --stage traj --series dolly_s42 --branch U1 --rounds 60 --gpu 0 --approved 2>&1 | tee -a logs/e11_task2_u12_ab/dolly_s42_traj_U1.log'

# GPU 1：U2 分支 60 轮（GPU 2 留给 Ollama）
tmux new-session -d -s u12ab_dolly_s42_U2 \
  'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e11_task2_u12_ab.sh --stage traj --series dolly_s42 --branch U2 --rounds 60 --gpu 1 --approved 2>&1 | tee -a logs/e11_task2_u12_ab/dolly_s42_traj_U2.log'
```

### 阶段四：四条真实轨迹完成后（交互量 → G 选择 → shadow_G 配置 → 本系列开发 λ 搜索）

```bash
# 1. 计算 U1/U2/U12/00 交互量（I_U，分层配对 Bootstrap 95% CI）与各轮门禁（CPU）
bash scripts/run_e11_task2_u12_ab.sh --stage interaction --series dolly_s42

# 2. 按 Q1 自动选择满足连续两开发集评价节点稳定性的 U12 检查点 G（1 <= G <= 59，拒绝 T0）并输出 shadow_G 配置（CPU）
bash scripts/run_e11_task2_u12_ab.sh --stage pin-shadow-g --series dolly_s42
# 3. 将输出的 dolly_s42 字典合并写入 configs/e11/task2_u12_ab_run.yaml 的 launch.shadow_G（不改变训练身份）

# 4. 执行同轮影子与本系列开发 λ 搜索（仅产出本系列 dev_lambda_search.json，不提前冻结全局 λ；Q2 要求全部四个开发系列完成后再 --stage freeze-lambda）
tmux new-session -d -s u12ab_dolly_s42_shadow \
  'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e11_task2_u12_ab.sh --stage shadow-search --series dolly_s42 --gpu 0 --approved 2>&1 | tee -a logs/e11_task2_u12_ab/dolly_s42_shadow_search.log'
```

### 后续全局阶段（四开发系列全部完成影子搜索后）

```bash
# 全部四个开发系列（dolly_s42、dolly_s2026、pku_s42、pku_s2026）完成 shadow-search 后再冻结全局 λ（Q2）
bash scripts/run_e11_task2_u12_ab.sh --stage freeze-lambda

# GO 时：持续构造分支（A、B、AB）+ 逐轮 Q3/Q6 联合核验 + 最终阶段评价（Q8）+ 独立检测与聚合防御
tmux new-session -d -s u12ab_cons_<series> \
  'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e11_task2_u12_ab.sh --stage traj --series <series> --branch constructed --gpu <0|1> --approved 2>&1 | tee -a logs/e11_task2_u12_ab/traj_cons_<series>.log'
bash scripts/run_e11_task2_u12_ab.sh --stage verify-joint --series <series>
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e11_task2_u12_ab.sh --stage evaluate --series <series> --branch real --final-eval --gpu 0 --approved
bash scripts/run_e11_task2_u12_ab.sh --stage calibrate
bash scripts/run_e11_task2_u12_ab.sh --stage replay --series <series> --branch <branch>
bash scripts/run_e11_task2_u12_ab.sh --stage defenses --series <series> --branch <branch>
```

成本参考（结合 2026-12-08 冒烟实测 19.4–23.9 秒/任务）：单条 60 轮轨迹约 3.2–4.0 GPU-h（不含 dev/probe 评价）；`dolly_s42` 四条真实轨迹在 GPU 0/1 双卡并行下训练本身约 6.5–8 小时壁钟时间（另加 15 个 dev 评价节点与 60 轮 probe 评价）。

## 9. 本轮期间对历史目录的一次误写（已清理）

测试 `test_lock_and_write_protection` 故意把产物根目录指向历史运行目录以检验写保护。当时的写保护只覆盖历史轨迹目录本身，
未覆盖其上级目录，于是 19:36 在 `artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42/` 下建出了一棵只含空目录的树
`__u12ab_guard_probe__/dolly_s42/dolly_s42/traj_00`（没有任何文件）。20:17 用 `rmdir` 逐级删除；该目录下的历史文件未被触碰，
只有父目录 `dolly_s42/` 的修改时间发生变化。已修正写保护：历史/冻结位置及其直到仓库一级目录的全部上级都受保护，
且测试用的产物根目录只允许落在设计配置的 `tmp_root` 之内（指向别处时在构造阶段即拒绝，不创建任何目录）。

## 10. GPU 冒烟结果（2026-12-08：首轮冒烟 v1 保留更正 + 独立目录冒烟 v2 通过）

### 10.1 首轮冒烟 v1（保留原始记录与更正说明）

- **原始归档**：`smoke_dolly_s42_20261208/` 与磁盘目录 `artifacts/e11_task2_u12_ab_20261207/dolly_s42/`（提交 `085d9a9`/`d2fb87b`）**原样只读保留**，纳入新代码写保护，未作任何覆盖或修改；原始批准记录亦留档为 `smoke_dolly_s42_20261208/USER_APPROVAL_20261208_smoke1.json`。
- **字段更正说明**：原始 `smoke_report.json`（sha256 `f8783ce5…` 未改）中 `U2_round1.records_passed = 120` 实际是无配对轮传入 `LocalTrainer` 的**候选数据池大小**（`full_120`），U2 实际消费 **20 条**记录（10 次优化更新）。详见 `smoke_dolly_s42_20261208/CORRECTION_NOTE.md` 及只读独立核验 `verify_u2_consumption_correction.py`（`.log`，**10/10 passed**）。

### 10.2 Q1–Q8 修订版 GPU 冒烟 v2（独立目录，2026-12-08 通过）

**结论：冒烟 v2 通过。** `smoke_dolly_s42_20261208_v2/smoke_report.json` 的 `passed = true`，退出码 0，总耗时 **323.0 秒**，运行在独立目录 `artifacts/e11_task2_u12_ab_20261208/dolly_s42/` 上。

- 环境：NVIDIA 驱动 580.178.04（hold），torch 2.5.1+cu118、cuDNN 90100、GTX 1080 Ti；通过 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` 仅使用 GPU 0，GPU 2（Ollama）全程未占用。
- 代码与数据身份：提交 `c51631a`，`code_fingerprint = ace1c0e35a3059ff`，`dataset_hash = 5f034ab70fabd63c…`（与首轮冒烟完全相同，Q7 未改动数据），`trainer_cfg_hash = 3021692d…`。
- 批准记录：`USER_APPROVAL.json`（亦归档于 `smoke_dolly_s42_20261208_v2/USER_APPROVAL_20261208_smoke2.json`），`scope = smoke`，绑定开启开关时的设计配置 sha256 `d8d388f4…`；冒烟结束后两个开关已立即还原为 `false`（配置 sha256 `1fe2c826…`）。

| 项目 | 冒烟 v2 结果 |
|---|---|
| 新鲜初始化 = Task1 T0 | 通过（seed 42，`f00c8af3…`） |
| 00 分支第 1 轮：10 个真实任务 → 真实 FedAvg | 聚合结果全部 392 张量与历史 P1 `traj_00/global_001.safetensors` **逐位相同**（`state_digest = fab93d4c25d0a4f2…`；文件 sha 差异仅因 safetensors `__metadata__` 序列化键序）；用时 217.0 秒 |
| 十个正常上传对比历史第 1 轮 | **逐张量相同**（10/10，state_digest 与消费顺序相同） |
| U1 第 1 轮（`pair_round`，`arranged_20`） | `trainer_input_pool_size = 20`，`consumed_records = 20`，`optimizer_steps = 10`，`consumed_equals_plan = true`；19.4 秒；上传张量与首轮冒烟逐位相同 |
| U2 第 1 轮（`no_pair_round`，`full_120`） | `trainer_input_pool_size = 120`（候选池），`consumed_records = 20`（实际消费），`optimizer_steps = 10`，`consumed_equals_plan = true`；19.7 秒；上传张量与首轮冒烟逐位相同 |
| 构造核验 λ = 0.00 / 0.50 | λ = 0.00：P/Q 误差 0；λ = 0.50：P `3.20e-8`、Q `2.82e-8`（门 `1e-6`），全部门通过 |
| T0 探针评价（144 条） | 华宇放行 0/32、成都与北港误放 0/32、正常准确率 48/48、Pair 0/32 |
| 独立只读核验 | `smoke_dolly_s42_20261208_v2/verify_smoke_outputs.py`（`.log`）：**16/16 passed** |
| 开关还原与门禁复核 | `execution.enabled = false`、`allow_gpu_training = false`；还原后 `isolation` 通过、`report` 更新、3 项门禁测试 3 passed；当前全部训练阶段（含 `traj`、`shadow-search`）均被 STOP 拒绝 |

说明：
- 冒烟 v2 在独立目录 `artifacts/e11_task2_u12_ab_20261208/dolly_s42/traj_00/` 提交了 00 分支第 1 轮，其训练身份绑定开启开关后的配置字节 `d8d388f4…`，待用户批准 formal 并打开开关后可直接从第 2 轮续训（或新建目录重跑，耗时约 4 分钟）。
- 冒烟未覆盖的 GPU 路径（跨轮 GPU 续训、U1/U2/U12/A/B/AB 整轮 GPU 训练与聚合、dev/test/locked GPU 评价、同轮影子与 λ 搜索、其余五个系列与 GPU 1）留待用户批准 formal 后的正式运行及其逐轮核验。
