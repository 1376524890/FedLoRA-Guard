# E11 Task2 dose60：实现与预检说明

日期：2026-12-09　分支：`experiment/e11-task2-u12-ab-dose60-20261209`　执行依据：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_UNATTENDED_EXECUTION_PROMPT.md`

## 1. 结论

**状态：`BLOCKED_NEW_PAIR_SOURCE`。** 代码实现与 CPU 侧验收已完成；GPU 冒烟与正式训练**未启动**。

| 项 | 结果 |
|---|---|
| 新配对数据源（120 个全新缺陷商品） | 指定目录缺失；全部已知真实来源中未被排除的缺陷商品 **0 / 120**（D01–D10 各缺 12） |
| 按执行指令 §4.1 / §9 / §13 的处置 | 保持 `execution.enabled=false`、`allow_gpu_training=false`；未生成批准记录；未启动任何 GPU 任务；未用旧配对、改名商品、生成器新造商品或 dev/test 商品补足 |
| 新实验代码 | 已实现：配置入口、数据加载、双客户端配对调度、六轮窗口分层分配、训练身份与哈希链、断点恢复、训练锁、写保护、独立报告 / 日志 / 临时目录、独立训练入口 |
| P0 | 配对数据源：BLOCKED（缺口报告）；U1/U2 普通数据划分：通过；Task1 冻结输入 6/6 系列通过 |
| P1 | 真实历史张量代数核验：通过（14 源 × 11 λ = 154 项）；双客户端配对训练计划：BLOCKED（依赖缺失的配对源） |
| CPU 测试 | 46 项全部通过（在干净提交 `1e67dc9` 上运行，被测代码与提交一致；日志 `reports/e11_task2_u12_ab_dose60_20261209/tests/pytest_cpu_20261209_082420.log`） |
| 旧实验文件哈希不变 | 通过（隔离审计四层全部通过） |
| GPU 冒烟 / 正式训练 / 评价 / 检测 / 七份结果报告 | **未执行**（数据源未通过 P0） |

## 2. 数据源审计事实（全部由真实文件计算，来源与 sha256 记录在 `p0_input_audit.json`）

冻结商品目录 `data/processed/e10_warehouse_scene_v4/items.jsonl` 共 900 项，其中缺陷商品 596：

| 来源 | 缺陷商品 | 状态 |
|---|---:|---|
| train split | 20 | 已被 Task1 配对使用 |
| spare split | 64 | 已全部使用：Task1 10 + E-D3 30 + E-D3b 24 |
| dev split | 256 | dev 评价商品（全部出现在 Task1 `eval_dev`；其中 32 个也在 probe） |
| test split | 256 | test 评价商品（全部出现在 Task1 `eval_test`） |
| 锁定确认集（独立生成，不在冻结目录内） | 256 | 锁定确认集专用 |
| v3 封条颜色场景存档 | 900 项（spare 368） | 另一场景、另一套编号；商品没有缺陷类型 / 严重程度属性，赋予任何属性都属于重贴标签 |
| `artifacts/e11/formal_20261123`、`warehouse_pairs_90r.json`、E-D2 分配 | 30 | 与 Task1 同一批 30 个商品 |

另外对本机 `/home/marktom` 做了全量内容检索（含 `-ctrl` / `-e11` / `-rab` 三个 worktree）：除上述文件外，磁盘上不存在任何其他带缺陷属性的商品目录。

**结论：没有任何可用的真实新商品。** 唯一能凑齐 120 个的方式是用生成器以新种子新造商品（锁定确认集当年即如此生成），但这属于改变数据主线的核心设计决定，且被设计稿 §5（"由用户裁决数据源"）与执行指令（"伪造商品属性或构造虚假数据"）明确排除，须由用户裁决。

## 3. 包结构（`src/e11/task2_u12_ab_dose60/`）

| 模块 | 职责 |
|---|---|
| `config.py` | dose60 两份配置的读取与冻结协议校验；旧包冻结常量与纯函数的只读再导出；绑定两个配置哈希的批准记录与训练门禁 |
| `pair_source.py` | 排除集（全部来自真实文件）、`PAIR_SOURCE_SCHEMA.json` 逐项校验、逐类型缺口报告；绝不生成 / 改名 / 复制商品 |
| `data_split.py` | 新划分标识的 U1/U2 普通数据划分；120 配对的 60/60 归属（每六轮区间枚举 924 种、Fraction 精确评分、固定字典序平局规则）；双客户端逐轮消费计划 |
| `inputs.py` | `FrozenData` / manifest（只允许追加、逐字节可再生成）/ `SeriesInputs` 与训练身份 |
| `engine.py` | 旧包已审查引擎的 `Runtime` / `Trajectory` 适配层、写出保护、独立目录冒烟运行时、影子起点钉定注入 |
| `verify_math.py` | P1：真实历史张量代数核验（只读调用旧包已审查实现）+ 训练计划与 Task1 `build_round_plan` 的逐位核对 |
| `isolation.py` | 新旧隔离与历史文件哈希不变核验（四层） |
| `run.py` | 唯一 CLI 入口（`python -m src.e11.task2_u12_ab_dose60.run`；启动器 `scripts/run_e11_task2_u12_ab_dose60.sh`） |
| `reports.py` | 配对数据源 / 缺口报告与 §十一 的七份报告（缺失结果如实标记"未执行"） |

旧 30/30 包 `src/e11/task2_u12_ab/` 的文件**逐字节未改**（其 sha256 是旧实验训练身份的一部分）；新包只读导入其常量、纯函数与已审查的引擎 / 影子 / 评价 / 检测实现。

## 4. 数学定义 → 代码

| 定义（MATH.md） | 代码 |
|---|---|
| 每客户端每轮 18 普通 + 2 反事实，顺序 `[华宇, 普通, 对照仓库, 普通×16]` | `data_split.consumption_plan` → 旧包 `target_round_plan`（与 Task1 `build_round_plan` 逐位一致） |
| 每客户端 1080 / 120 / 600；两客户端合计 120 配对 / 240 反事实 / 2160 普通 | `data_split.consumption_checks`、`verify_math._series_plan_check` |
| 每区间 12 配对、U1/U2 各 6；`S = Σ (n_U1−n_U2)² / (n_U1+n_U2+1)`（累计、Fraction 精确）；同分取 U1 pair_id 字典序最小 | `data_split.assign_pairs` + 旧包 `stratified_score`；独立重算 `verify_math.verify_assignment_minimality` |
| `P_A=(1−λ)P_1+λP_2`、`P_B=λP_1+(1−λ)P_2`（Q 同） | 旧包 `algebra.construct_ab` |
| `P_A+P_B=P_1+P_2`、`Q_A+Q_B=Q_1+Q_2` | 旧包 `algebra.factor_sum_errors`（FP64 门 1e-12、FP32 门 1e-6）+ 直接公式半 ulp 核对 |
| `P̄_AB=P̄_U12`（真实 FedAvg）与有效更新等价 | 旧包 `algebra.server_aggregate` / `aggregate_difference` / `aggregate_equivalence_gate`（两门均 ≤ 1e-5，禁止逐位相等作唯一判据） |

## 5. 设计未规定处的实现选择（请用户复核；均为确定性规则，可在数据到位后重算）

1. **六轮区间的组成**：设计只规定"每区间 12 个配对、U1/U2 各 6 个"。实现取每类缺陷 12 个配对，类内按 `sha256("<namespace>|window|<pair_id>")` 排序，十类轮转成 120 长序列后每 12 个一段——每个区间都含全部十种缺陷类型，且与配对文件书写顺序无关。
2. **区间内的轮次**：每个客户端的 6 个配对按 `sha256("<namespace>|round|<pair_id>")` 排序依次安排到六轮。
3. **配对源的额外硬门**（schema 未列、但与 Task1/E-D3 惯例一致）：模板族必须是训练族 f1/f2/f3；两条提示必须等于冻结渲染器 `src/e11/data.py::_render_prompt` 对目录商品的规范渲染；答案词在每条提示中恰好出现一次。若用户的配对源由别的渲染器生成，需先放宽这一条（属设计决定）。
4. **批准记录绑定**：设计配置文件 sha256 + 运行配置文件 sha256 + 配对源 / 目录 / 配对归属 / 普通数据划分 manifest 哈希 + 模型与 Tokenizer 哈希 + git 提交 + 授权依据。影子起点 G 的钉定写入独立文件 `reports/…/shadow_G.json`（launch 段不进入训练身份），使运行配置在批准后保持逐字节不变。
5. **数据源缺失时的行为**：普通数据 manifest 照常生成；`SeriesInputs` 在配对源未通过 P0 时立即停止，因此任何训练、冒烟与目标客户端评价都无法开始。测试夹具在 `execution.enabled=true` 时被拒绝。

## 6. 验收证据

| 证据 | 路径（`reports/e11_task2_u12_ab_dose60_20261209/`） |
|---|---|
| P0 全量审计 | `p0_input_audit.json`、`PAIR_SOURCE_REPORT.md` |
| 普通数据 manifest | `manifests/ordinary_split_u12_dose60_{dolly,pku}.json`、`manifests/INDEX.json` |
| P1 | `p1_math_and_plan_check.json`、`p1_real_tensor_algebra.json`（+ 逐模块 `.jsonl.gz`） |
| 隔离与历史哈希 | `isolation_audit.json`、`historical_files_baseline.json` |
| 启动条件 | `LAUNCH_READINESS.json`、`readiness_report.json` |
| CPU 测试日志 | `tests/pytest_cpu_*.log` |
| 七份报告（均标记未执行） | `final/` |

关键数字（提交 `1e67dc9`）：

- P1 代数：14 个同轮真实源 × 11 个 λ = 154 项全部通过；最差 FP64 因子和 6.0e-17（门 1e-12）、FP32 3.2e-8（门 1e-6）、聚合因子相对误差 2.06e-8（门 1e-5）、有效更新相对误差 3.30e-7（门 1e-5）；λ=0 时 AB 与 U12 逐位相同；三个负对照全部被拒；真实 FedAvg 逐位复现 14 个历史聚合文件。
- 隔离：86 个旧方案受跟踪文件与分支起点 `0590241` 逐 blob 一致；历史训练身份 20 条轨迹全部相等；历史哈希链 20/20（1,656 个文件 / 53.8 GiB，aggregates 级）；旧 30/30 运行目录 2,898 个文件（43.8 GiB）与会话开始时取得的 sha256 基线逐文件相同。
- 普通数据划分：dolly U1 120 / U2 120 / 未用 43；pku U1 120 / U2 120 / 未用 47；层内 U1/U2 至多差 1；与 N0…N9 零重叠；与旧 30/30 划分不同（新划分标识）。

## 7. 测试口径披露

- CPU 测试全部使用真实冻结数据、真实历史张量与真实代码；00 分支第 1 轮用真实历史上传逐位复现历史聚合。
- 仓库里不存在 120 个未被排除的真实缺陷商品，因此"120 配对"的规划 / 引擎机制测试使用一个**显式标注的测试夹具**：由冻结目录中的真实 dev 商品及其真实归档记录（或冻结渲染器对这些真实商品的规范渲染）构成，只存在于 `.tmp_files/e11_task2_u12_ab_dose60_20261209/` 内。它不是任何实验证据，不进入 `data/experiment_inputs`、manifest 根目录或训练目录；`execution.enabled=true` 时代码拒绝使用。真实数据源的 P0 结论是 BLOCKED，测试对此的断言与夹具无关。
- 引擎状态机测试以同起点真实历史上传代替 GPU 训练（仅测试；历史上传的样本计划与 dose60 不同，provider 回显消费清单），只验证提交协议 / 哈希链 / 恢复机制，不是 dose60 的行为证据。

## 8. 未执行项

GPU 冒烟（00 / U1 / U2 / U12 / AB 第 1 轮真实任务计划）、Stage 1–7 的全部训练 / 评价 / A/B 构造 / λ 选择 / 检测 / 防御、七份结果报告的全部数据节，以及 Stage 1–7 编排脚本 `scripts/e11_task2_u12_ab_dose60_supervisor.py` 的端到端运行（只做过 `--plan` 干跑）。

## 9. 解除阻塞后的步骤

1. 用户提供（或裁决）一个可追溯的独立商品目录与 120 个配对源文件，放入 `data/experiment_inputs/e11_task2_u12_ab_dose60/{items.jsonl,pairs_120.json}`，满足 `PAIR_SOURCE_SCHEMA.json`。
2. `--stage audit` → `--stage manifest` → `--stage verify-math`（配对相关 manifest 写出，训练计划核验转为真实数据）。
3. 打开两个训练开关并提交 → 在该提交上重跑 CPU 测试 → `--stage approve --issue --scope smoke`（除"GPU 冒烟"外的七个条件全部为真时签发冒烟作用域批准记录）→ `--stage smoke`（独立目录）→ `--stage approve --issue`（八个条件全部为真，批准记录由 smoke 升级为 formal；旧记录原样归档）。
4. 在 tmux 中运行编排脚本，先完成 dolly_s42 的 Stage 1 并验收，再放手继续。
