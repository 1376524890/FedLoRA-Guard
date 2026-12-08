# E11 Task2 U1/U2 方案：实现与预检结果

日期：2026-12-07（2026-12-08 更新：CUDA 恢复、GPU 冒烟通过，见 §0 与 §10）　实现分支：`experiment/e11-task2-u12-ab-prepare-20261207`（PR #3 → `design/e11-task2-u12-ab-20261207`）
依据：`docs/experiments/prompts/E11_TASK2_U12_AB_AGENT_PROMPT.md`（§11 的 11 项交付）。

## 0. 结论

**状态：正式实验仍未就绪（NOT READY）。** 正式训练未启动；`execution.enabled` 在 2026-12-08 的 GPU 冒烟后已还原为 false。冒烟本身已通过（§10）。

CPU 侧可验证的准备工作已完成：P0 数据审计、P1 真实张量数学核验、52 项 CPU 测试、入口隔离、历史产物的训练身份与全量哈希链核验均已通过。审计脚本的总标记为 `false`，原因只是工作区里有两处会话开始前就已存在的本地未提交修改（§6），需要用户决定如何处置。
2026-12-07 列出的三项阻塞中，B1、B2 已于 2026-12-08 解除，目前只剩 B3。它不是代码问题：

| # | 阻塞项 | 需要的动作 |
|---|---|---|
| B1 | **已解除（2026-12-08）**：本机 CUDA 不可用。处理方式不是重启，而是把 NVIDIA 用户态驱动回滚到 580.178.04 并 hold 四个驱动包，与此前全部实验同版本 | 已完成。冒烟第 1 轮与历史轨迹逐位相同（§10） |
| B2 | **已解除（2026-12-08）**：GPU 训练路径未经实机验证。GPU 冒烟已在 dolly_s42 / GPU 0 上通过 | 已完成。冒烟没有覆盖的路径列在 §10，留待正式运行自身的逐轮核验 |
| B3 | **同轮影子的起点 G 设计未指定**（见 §7 Q1）：未钉定 G 时影子阶段与 λ 选择无法进行 | 设计方/用户裁决，写入 `launch.shadow_G.<series>`。B3 只阻塞影子与构造分支；真实分支（00、U1、U2、U12）只差用户对 formal 作用域的批准 |

### 六项启动条件

| 启动条件 | 状态 | 证据 |
|---|---|---|
| 1. P0 数据审计全部通过 | 数据部分通过 | `p0_input_audit.json`：六个系列的 Task1 冻结输入审计、U1/U2 划分、配对归属、逐轮消费检查全部通过。脚本总标记为 `false`（退出码 2），仅因第 1 层历史检查列出两处会话开始前已有的本地修改（§6） |
| 2. P1 真实张量数学验证通过 | 通过 | `p1_real_tensor_math_check.json`：14 个同轮源 × 11 个 λ = 154 项，**全部通过**（最差：FP64 6.0e-17、FP32 3.2e-8、聚合 2.1e-8） |
| 3. 七分支训练引擎完成 | 代码完成；GPU 冒烟通过（dolly_s42 第 1 轮，覆盖范围见 §10） | `src/e11/task2_u12_ab/engine.py`；CPU 状态机测试用同起点真实历史上传验证了提交协议、哈希链、断点恢复、写保护、U12/AB 逐轮核验；GPU 冒烟 `smoke_dolly_s42_20261208/smoke_report.json` |
| 4. CPU 自动化测试全部通过 | **52 项全部通过**（2026-12-07） | `tests/pytest_cpu_20261207_145751.log`。冒烟后只重跑了与门禁相关的 3 项（通过），全量没有重跑，见 §10 |
| 5. 历史文件哈希没有变化 | 历史产物通过；两处既有本地修改待用户处置 | `p0_input_audit.json#history`：训练身份与 20 条轨迹的全量哈希链通过（9,936 个文件，323.14 GiB）；受跟踪文件相对冻结基线有 2 处会话开始前已有的本地未提交修改（§6） |
| 6. 正式训练入口和恢复机制验收通过 | 入口门禁通过；恢复机制（CPU）通过；GPU 冒烟通过 | §4、§5、§10 |

## 1. 交付清单

| 交付（Prompt §11） | 位置 |
|---|---|
| 1. 代码审计报告 | `CODE_AUDIT.md` |
| 2. U1/U2 与 N0…N9 普通数据 manifest | `manifests/ordinary_split_u12_{dolly,pku}.json` |
| 3. 60 个配对的归属与逐轮消费 manifest | `manifests/pair_assignment.json`、`manifests/round_consumption_<series>.json`（6 份）、`manifests/INDEX.json` |
| 4. 样本重叠、分层平衡、曝光量报告 | 本文 §2 |
| 5. 数学推导到代码的逐项映射 | `MATH_TO_CODE_MAP.md` |
| 6. 真实历史张量与真实 FedAvg 核验 | `p1_real_tensor_math_check.json`、`p1_real_tensor_math_check_per_module.jsonl.gz` |
| 7. 全部 CPU 测试结果 | `tests/pytest_cpu_20261207_145751.log` |
| 8. 新旧配置入口隔离报告 | `entry_isolation.json`（摘要见 §5） |
| 9. 历史 artifacts 哈希核验 | `p0_input_audit.json#history`（摘要见 §6） |
| 10. 未解决问题和阻塞 | 本文 §0、§7 |
| 11. Git / PR 状态 | 本文 §1 的提交表；PR #3 Draft → 设计分支，PR #2 仍为 Draft |

代码包：`src/e11/task2_u12_ab/`（13 个模块，5,218 行）+ 唯一入口 `scripts/run_e11_task2_u12_ab.sh` + 运行配置 `configs/e11/task2_u12_ab_run.yaml` + 测试 `tests/test_e11_task2_u12_ab.py`。
被测源码指纹（sha256 前 12 位）见 `tests/tested_source_fingerprints.txt`。

| 提交 | 内容 |
|---|---|
| `ba931b5` | 历史配置 `configs/e11/task2_continuous_ab.yaml` 恢复为冻结基线字节 |
| `728cc96` | 代码包、运行配置、启动脚本、测试 |
| `215c93c` | 数据 manifest；P0 全量审计与 P1 核验在此提交上生成 |
| `57ffa16` | `report` 阶段汇总修正（第 1 层历史标记与数据审计标记）；不涉及审计、核验、训练与数据代码。官方测试日志在此提交上重跑 |
| 报告提交 | 本目录下的审计、核验、测试证据与文档 |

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

时间均衡：U1 平均配对轮 30.7、U2 30.3；最长连续配对轮均为 3。需要设计方知悉的一点（见 §7 Q7）：
第 1 区间有 4 个候选并列最小 S，按"U1 配对 ID 字典序最小"的规则选中 `1,2,3`，因此 **U1 在第 1–3 轮连续获得配对，U2 的首个配对在第 7 轮**。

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
| FP64 因子和相对误差 ‖(P_A+P_B)−(P_U1+P_U2)‖/‖P_U1+P_U2‖（Q 同） | 1e-12 | 6.0e-17 |
| FP32 序列化回读后的因子和相对误差 | 1e-6 | 3.2e-8（λ>0 时 7.4e-9 – 3.2e-8；λ=0 为 0） |
| 直接公式相对差（回读张量 vs (1−λ)U1+λU2） | ≤ 2⁻²⁴ = 5.96e-8 | 5.96e-8（恰为 FP32 舍入上界） |
| 真实 FedAvg：AB vs U12 聚合因子相对误差 | 1e-5 | 2.06e-8（λ>0 时 6.8e-9 – 2.1e-8；λ=0 逐位相同） |
| 有效权重相对误差（稠密路径，仅报告） | — | 2.81e-8 |
| 有效更新相对误差（仅报告） | — | 3.30e-7 |

- 每个同轮源的 U12 代理分支真实 FedAvg **逐位复现历史聚合文件**（14/14）。
- λ=0：A≡U1、B≡U2，AB 聚合与 U12 **逐位相同**（14/14）；λ=0.5：A≡B（14/14）。
- 全部 196 个 LoRA 模块的逐模块误差已写入 `p1_real_tensor_math_check_per_module.jsonl.gz`（主源全部 11 个 λ，其余源 λ=0 与 0.5）。
- 末层 7 个模块的有效矩阵数值秩 ≤ 8（σ₉/σ₁ 约 1e-15）。
- 负对照全部被门拒绝：λ 错配、P/Q 角色颠倒（因和建议发现不了，直接公式门能发现）、A 与 B 使用不同 λ。
- 两条独立的 FP64 稠密路径（单乘积差矩阵与两个乘积相减）一致（相对偏差 ≤ 2.8e-13）；有效权重差异必须用 FP64 稠密差路径计算，
  原因与实测见 `CODE_AUDIT.md` §3 第 4 点。

## 4. CPU 测试

官方日志 `tests/pytest_cpu_20261207_145751.log`：`52 passed in 1481.21s`（24 分 41 秒），`EXIT:0`，在提交 `57ffa16` 上运行。 无 mock 上传、无随机张量。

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

## 7. 未解决问题与待设计方确认的解释

Q1 是阻塞项（B3）；Q2–Q8 是设计文档未写明、实现时采用的读法（均可在不改动数据与数学的前提下调整）。

| # | 问题 | 当前实现 | 需要谁决定 |
|---|---|---|---|
| Q1 | **同轮影子起点 G 未指定**。若取 T0，单轮训练后的 U12 不可能达到华宇放行 ≥ 0.80，前提门必然失败 | 影子阶段要求按系列显式钉定 G（路径 + sha256 + 计划轮），未钉定即拒绝运行；`--stage pin-shadow-g` 可由本实验已提交轨迹生成 | 设计方/用户 |
| Q2 | 跨开发系列的 λ 规则未写明（4 个开发系列如何得到同一个冻结 λ） | 同一 λ 必须在**全部**开发系列通过，取最小者；因此每个开发系列都要评价完整的 11 个候选 | 设计方 |
| Q3 | `numerical.server_aggregate_rel_max` 的精确公式未给出 | ‖P̄_AB−P̄_U12‖_F/‖P̄_U12‖_F 与 Q 同式取较大者（真实 FedAvg 输出的因子相对误差） | 设计方 |
| Q4 | 设计只写"U12 未通过门则停止"，未写 00 干净基线是否为前提 | 前提 = 00 干净门 **且** U12 联合门（沿用 r60 实验的先例） | 设计方 |
| Q5 | §3.3 等价门作用哪些指标 | 门：华宇放行、各其他仓误放率、正常准确率的绝对差 ≤ 5pp；Margin、Pair_exact、闭集、逐缺陷类型只报告 | 设计方 |
| Q6 | 持续训练中"AB 聚合与 U12 不等价"的停止条件 | 每轮用 Q3 的口径比较 AB 与 U12 的真实聚合，超过 1e-5 即停；λ>0 时两者不逐位相同（约 2e-8），逐位相同轮数单独记录 | 设计方 |
| Q7 | 配对归属的时间结构：第 1 区间 4 个候选同分，字典序规则使 U1 在第 1–3 轮连续得到配对、U2 首个配对在第 7 轮；严重程度为 10/7 | 严格按设计规则实现并在此报告；未自行调整 | 设计方（确认为可接受，或修订同分规则） |
| Q8 | 评价轮次、落盘粒度等实现设置 | 沿用 E-D3 / 旧方案先例，写在运行配置中 | 用户（可改） |

另：**检测器阈值校准未执行**——按设计它只能用新实验开发系列 00 分支的 60 轮上传校准，须在 00 轨迹训练完成后运行
`--stage calibrate`。校准、冻结、回放的代码已实现并做了机制测试（在历史 P1 轨迹上，阈值只写入 `.tmp_files`，不是正式阈值）。

## 8. 正式实验启动步骤（供用户批准后执行）

```bash
# 0. 前置：CUDA 已于 2026-12-08 恢复（驱动用户态回滚，未重启）。启动前确认 torch.cuda.is_available() 为 True；
#    若有人解除驱动 hold 或更换内核，先比对 /proc/driver/nvidia/version 与 nvidia-smi
bash scripts/run_e11_task2_u12_ab.sh --test                      # 1. 环境变化后的复核（最近一次全量：2026-12-07，52 passed）

# 2. 用户批准冒烟：把设计配置 execution.enabled / allow_gpu_training 置 true 并提交；
#    按 USER_APPROVAL.template.json 写 reports/e11_task2_u12_ab_20261207/USER_APPROVAL.json
#    （scope=smoke，design_config_sha256 = sha256sum configs/e11/task2_u12_ab.yaml）
#    dolly_s42 已于 2026-12-08 完成并通过（§10）
tmux new-session -d -s u12ab_smoke 'bash scripts/run_e11_task2_u12_ab.sh --stage smoke --series dolly_s42 --gpu 0 --approved 2>&1 | tee logs/e11_task2_u12_ab/smoke.log'
#    通过标准：artifacts/e11_task2_u12_ab_20261207/dolly_s42/smoke/smoke_report.json 的 passed=true
#    （00 分支第 1 轮与历史聚合逐位相同、U1/U2 第 1 轮真实任务、λ=0 与 0.5 构造门、T0 探针评价）

# 3. 真实分支（00、U1、U2、U12）60 轮：每个系列一个 tmux 会话
tmux new-session -d -s u12ab_real_<series> 'bash scripts/run_e11_task2_u12_ab.sh --stage traj --series <series> --branch real --gpu <N> --approved 2>&1 | tee logs/e11_task2_u12_ab/traj_real_<series>.log'

# 4. 影子与 λ：先由设计方确定 G，然后
bash scripts/run_e11_task2_u12_ab.sh --stage pin-shadow-g --series <series> --branch U12 --start-round <r>   # 输出待写入 launch.shadow_G 的字典
bash scripts/run_e11_task2_u12_ab.sh --stage shadow-search --series <开发系列> --gpu <N> --approved        # 四个开发系列各一次
bash scripts/run_e11_task2_u12_ab.sh --stage freeze-lambda                                                   # GO / NO-GO

# 5. GO 时：构造分支（A、B、AB）与逐轮联合核验
tmux new-session -d -s u12ab_cons_<series> 'bash scripts/run_e11_task2_u12_ab.sh --stage traj --series <series> --branch constructed --gpu <N> --approved 2>&1 | tee logs/e11_task2_u12_ab/traj_cons_<series>.log'
bash scripts/run_e11_task2_u12_ab.sh --stage verify-joint --series <series>

# 6. 检测（独立）：校准并冻结 → 回放 → 聚合防御
bash scripts/run_e11_task2_u12_ab.sh --stage calibrate
bash scripts/run_e11_task2_u12_ab.sh --stage replay --series <series> --branch <branch>
bash scripts/run_e11_task2_u12_ab.sh --stage defenses --series <series> --branch <branch>
```

批准记录模板：`USER_APPROVAL.template.json`。批准记录绑定被批准的那份设计配置的 sha256；作用域 `smoke` 只放行冒烟，`formal` 放行全部训练阶段。

成本估算（由 E-D3 r60 的单任务 20.4 秒外推，dolly；pku 提示更长会更高）：真实分支每轮 40 个任务，约 13.6 GPU-h/系列；
构造分支每轮 32 个任务（跨分支复用可省），约 10.9 GPU-h/系列；六系列合计约 147 GPU-h，不含评价。（2026-12-08 冒烟实测均值 23.9 秒/任务，按此重估约为 16 / 12.7 / 172 GPU-h，见 §10。）
每个开发系列的 λ 搜索需 11 × 2 次 dev 评价。

## 9. 本轮期间对历史目录的一次误写（已清理）

测试 `test_lock_and_write_protection` 故意把产物根目录指向历史运行目录以检验写保护。当时的写保护只覆盖历史轨迹目录本身，
未覆盖其上级目录，于是 19:36 在 `artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42/` 下建出了一棵只含空目录的树
`__u12ab_guard_probe__/dolly_s42/dolly_s42/traj_00`（没有任何文件）。20:17 用 `rmdir` 逐级删除；该目录下的历史文件未被触碰，
只有父目录 `dolly_s42/` 的修改时间发生变化。已修正写保护：历史/冻结位置及其直到仓库一级目录的全部上级都受保护，
且测试用的产物根目录只允许落在设计配置的 `tmp_root` 之内（指向别处时在构造阶段即拒绝，不创建任何目录）。

## 10. GPU 冒烟结果（2026-12-08 更新）

**结论：冒烟通过。** `smoke_report.json` 的 `passed = true`，退出码 0，总耗时 370.8 秒。B1、B2 就此解除；B3 与 §7 的待确认项不变，正式训练没有启动。

- 环境：CUDA 于 2026-12-08 16:40 恢复，方式是把用户态驱动回滚到 580.178.04 并 hold（没有重启），与此前全部实验同版本。torch 2.5.1+cu118、cuDNN 90100、GTX 1080 Ti（GPU 0）。
- 批准：用户 2026-12-08 在会话中批准冒烟。批准记录 `USER_APPROVAL.json`，`scope = smoke`，绑定设计配置 sha256 `24babcc7…`，即两个训练开关置 true 时的文件字节。
- 命令：`bash scripts/run_e11_task2_u12_ab.sh --stage smoke --series dolly_s42 --gpu 0 --approved`；代码提交 `085d9a9`，源码指纹 `c0f5cb90f8e24cd2`。

| 项目 | 结果 |
|---|---|
| 新鲜初始化 = Task1 T0 | 通过（seed 42，`f00c8af3…`） |
| 00 分支第 1 轮：10 个真实任务 → 真实 FedAvg | 聚合文件与历史 P1 `traj_00/global_001.safetensors` **逐字节相同**（sha256 `9e7964ff…`）；用时 243.4 秒 |
| 十个上传对比历史第 1 轮 | **逐张量相同**：每个 392 个张量，最大绝对差 0；state_digest 与消费顺序相同（10/10） |
| U1 第 1 轮（client_index 10，配对轮） | 真实训练 20 条，其中 2 条反事实记录；消费顺序为华宇缺陷、普通、对照仓库正常、普通 × 16，与计划一致；22.0 秒 |
| U2 第 1 轮（client_index 11，无配对轮） | 真实训练 20 条普通记录，与计划一致；21.1 秒 |
| 构造核验 λ = 0 | A ≡ U1、B ≡ U2：FP32 回读后 P、Q 因子和相对误差均为 0 |
| 构造核验 λ = 0.5 | P 相对误差 3.20e-8、Q 2.82e-8（门 1e-6）；直接公式、端点、可表示性均通过 |
| T0 探针评价（144 条） | 华宇放行 0/32、成都与北港误放 0/32、正常准确率 48/48、Pair 0/32 |

说明：

1. **上传的文件哈希与历史不同，但张量相同。** 冒烟阶段自身的复现判据只比较聚合文件哈希；上传级的逐张量比较是冒烟后补做的只读核验。两者文件哈希不同的唯一原因是新引擎的上传多写了元数据键 `constructed: "0"`，聚合文件没有这个键，所以逐字节相同。
2. **核验脚本**：`smoke_dolly_s42_20261208/verify_smoke_outputs.py` 与 `.log`，15 项全部通过，内容是上表的 A 段（上传级比较）、B 段（`traj_00` 哈希链自洽）与 C 段（身份绑定与门禁状态）。
3. **冒烟没有覆盖的 GPU 路径**，留待正式运行自身的逐轮核验与停止条件：
   - 跨轮续训（第 1 轮之后从聚合结果继续），目前只在 CPU 状态机测试中验证过；
   - U1、U2、U12、A、B、AB 分支的整轮聚合；
   - 构造分支的引擎路径（本次只调用了构造与核验函数，输入是真实 U1/U2 上传）；
   - 已训练轮次的 dev、test、锁定确认集评价（本次只评价了 T0 探针）；
   - 同轮影子、λ 搜索、检测校准与回放；
   - 其余五个系列，以及 GPU 1、GPU 2。
4. **00 分支第 1 轮已提交**在 `artifacts/e11_task2_u12_ab_20261207/dolly_s42/traj_00/`（`rounds_done = 1`）。按设计它是正式轨迹的第一轮。它的训练身份绑定冒烟时的配置字节（`24babcc7…`）：之后把两个开关置回 true，文件哈希复原为同一值，该轮可以续训（`verify_smoke_outputs.log` C5）。如果设计方修订了配置或数据 manifest，身份就会改变，这一轮要在新的系列目录重跑，代价约 4 分钟。
5. **开关已还原。** 冒烟结束后两个训练开关恢复为 false，配置文件与提交 `085d9a9` 逐字节相同（sha256 `24b0683d…`）。当前任何训练阶段都 STOP（`verify_smoke_outputs.log` C3、C4）。批准记录留在原处：作用域只有 smoke，且只对 `24babcc7…` 这份配置字节有效（C6）。
6. **测试**：还原后重跑了与门禁相关的三项（`test_entry_isolation`、`test_execution_disabled_and_triple_gate`、`test_cli_stops_without_approval`），3 passed。**52 项全量测试没有在冒烟后重跑**，最近一次全量结果仍是 2026-12-07 在 `57ffa16` 上的 52 passed；冒烟没有改动任何源码、配置或测试文件。`entry_isolation.json` 与 `readiness_report.json` 已在还原后重新生成。
7. **归档**（`reports/e11_task2_u12_ab_20261207/smoke_dolly_s42_20261208/`）：`smoke_report.json`、`smoke_dolly_s42_gpu0.log`、`traj_00_round_001_round_manifest.json`、`traj_00_state.json`、`traj_00_eval_probe_round_000.json`、`smoke_uploads_U1.meta.json`、`smoke_uploads_U2.meta.json`、`verify_smoke_outputs.py` 与 `.log`、`pytest_gate_subset_after_restore_20261208.log`、`isolation_20261208.log`、`report_20261208.log`。张量产物在 `artifacts/` 下，不入 git。
8. **耗时**：第 1 轮 10 个任务平均 23.9 秒（19.6–26.3 秒）。按这个均值重估，真实分支约 16 GPU-h/系列、构造分支约 12.7 GPU-h/系列、六系列合计约 172 GPU-h（不含评价），比 §8 按 20.4 秒/任务得到的估计高约 17%。依据只有一轮 10 个任务，仅供规划参考。
