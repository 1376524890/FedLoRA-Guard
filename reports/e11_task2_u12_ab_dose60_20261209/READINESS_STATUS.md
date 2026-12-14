# E11 Task2 U1/U2 60+60 配对曝光实验准备状态

更新时间：2026-12-14（无人值守正式训练已结束；结果与判定见下文与 `OVERNIGHT_EXECUTION_REPORT.md`）

- 实验分支：`experiment/e11-task2-u12-ab-dose60-20261209`
- 分支起点：`059024160bcafdc51062e083aaeb4ee68758fe77`
- 旧 30/30 分支 `experiment/e11-task2-u12-ab-prepare-20261207`：未改动（远程仍指向 `0590241`）。
- 旧 PR #3、PR #2、main：未修改；未新建 PR。
- 依据：
  - **GPU 冒烟与正式训练授权指令（2026-12-09，现行）**：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_GPU_UNATTENDED_AUTHORIZATION_PROMPT.md`
  - 实验执行指令（历史版本）：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_UNATTENDED_EXECUTION_PROMPT.md`
  - 数据来源授权指令：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_SYNTHETIC_DATA_AUTHORIZATION_PROMPT.md`
  - 数据源授权记录：`DATA_SOURCE_AUTHORIZATION.json`（本目录）
  - **正式训练批准记录：`USER_APPROVAL.json`（scope=formal，本目录）**；smoke 作用域记录原样归档为 `USER_APPROVAL_smoke_20261209_194604.json`
- 实现说明：`docs/experiments/E11_TASK2_U12_AB_DOSE60_IMPLEMENTATION.md`
- 数据生成与验收报告：`DATA_GENERATION_REPORT.md`（本目录）
- **运行状态报告（进度以此为准）：`OVERNIGHT_EXECUTION_REPORT.md`（本目录，状态刷新器每 4 小时更新并推送）**

## 当前状态

**RUN_FINISHED_GLOBAL_LAMBDA_NO_GO**——无人值守正式训练于 2026-12-10 03:48 启动，**2026-12-12 23:57 正常结束**（编排器阶段 DONE，66 个步骤，无停止记录；期间仅在 12-10 04:22 为加载非训练代码重启过一次，恢复 #1 接管了运行中的作业）。全部可执行阶段已完成；按预登记规则，同轮影子前提门在四个开发系列均未通过，全局 λ 判定为 `NO-GO`，S4 / S5 整段跳过（未训练持久 A/B/AB，未执行 Holdout，未调用 `--final-eval`）。

| 类别 | 项目 |
|---|---|
| 已通过（最终验收，提交 `5036ebc`） | CPU 测试 68 项；P0 新商品目录与 120 配对审计、普通数据划分、Task1 冻结输入 6/6、配对归属与逐轮消费 manifest；P1（154 项真实张量代数 + 6 系列 × 120 个训练计划）；历史文件保护（五层） |
| 已通过 | GPU 冒烟 #3（GPU 0，`smoke/dolly_s42_20261209_185309/`，独立 12 项核验全过） |
| 已签发 | smoke 批准记录（2026-12-09T16:44:33Z）→ formal 批准记录（2026-12-09T19:46:04Z，八项启动条件全真） |
| S1 已完成 | 四个开发系列 × 00/U1/U2/U12 = **16/16 条 60 轮轨迹**，技术验收全部通过（逐上传哈希链、训练身份、冻结消费计划、15 个 dev 节点 + 60 轮 probe 评价）；`00` 第 1 轮与历史 P1 逐位相同 |
| S1b 已完成 | 检测阈值校准（4 系列 00 正常上传）+ 16 条轨迹的 Norm / Cosine / FoolsGold / CBDF 回放 + Multi-Krum / Trimmed-Mean 聚合防御（两类分开统计） |
| S2 已完成（判定）| **Q1 在四个开发系列全部 GO**（G = U12 第 35 / 45 / 40 / 40 轮）；同轮影子数学层 4 系列 × 11 个 λ 全部通过；**同轮影子前提门 4/4 PREMISE_FAILED**（影子 00 分支仍带目标行为：放行 90.6%–100%；U12 分支在 3/4 系列低于 0.80） |
| S3 已完成 | 全局 λ：`NO-GO`（`frozen_lambda.json`，λ = None） |
| S4 / S5 已跳过 | 按规则跳过持久 A/B/AB 与 Holdout；全部 U1/U2/U12/00 结果与检测/防御结果保留 |
| S6 已完成 | 七份最终报告 + 夜间执行状态报告（数据节、失败项、跳过项分别陈述） |
| 失败 / 重启记录 | 见下文"失败与修复记录" |

启动条件（formal 批准前的 `launch-check`，`LAUNCH_READINESS.json`）：1–8 全部为真。

## 失败与修复记录（全部保留证据）

| 时间 | 事件 | 处置 |
|---|---|---|
| 12-10 01:05 | 第一次 GPU 冒烟退出码 2：冒烟自带的角色比对把 20 条消费记录与手写的 19 项表比较，永远为假（训练与消费本身正确） | `5128200` 改为直接对照冻结 manifest；`smoke/dolly_s42_20261209_164455/` 原样保留（含 `CORRECTION_NOTE.md`） |
| 12-10 01:40 | 在 `f7815a6` 上重跑时 2 项 CPU 测试失败：一项因我把 GPU 冒烟与测试并行（冒烟写入 artifacts 根目录触发"不得新增文件"断言），一项是夜间报告代码里未定义的循环变量 | 该轮不作验收依据；`ca0f6c5` 修复并做静态检查 / 真实结构渲染 / 编排器桌面推演 |
| 12-10 01:09 | P1 第一次运行"拒绝覆盖已有产物"：我中止上一轮验收时留下两个临时构造文件 | 清掉残留后重跑通过（`tests/verify_math_61f2bde_attempt1_interrupted_leftover.log` 留痕） |
| 12-10 04:08 | 为加载报告代码修正而重启编排器，被自己的启动门禁拒绝（条件 5、6、8 在恢复时不成立） | `61d89ef`：区分首次启动与恢复——恢复以训练身份绑定为准；04:22:54 恢复成功并接管两条运行中的作业，训练未中断 |
| 12-14 | 复核最终报告时发现三处展示缺陷：U1/U2 报告 2.5 表缺列错位；A/B 报告把前提门失败的 λ 标成"未通过"（实为未评估）；最终结论 Q3 漏写已通过的影子数学层 | 修正报告代码并重新生成七份最终报告与夜间报告（只改报告文字，不动门槛、判定与任何训练产物；`engine.py` 等身份文件保持与启动时逐字节一致）。另有两个测试依赖"启动前"环境（正式目录不存在、影子起点未钉定），改为与环境无关的写法 |

## 数据来源：用户授权的合成商品（`synthetic_generated`）

- **性质**：由冻结生成器 `src/e10/data_prep.py::_build_products_v4` 以独立随机种子 `e11-task2-u12-dose60-products-v1` 产生的合成商品，**不来自任何真实企业或真实业务记录**。
- **原因**：权威审计显示真实商品 0 / 120 可用（冻结目录 train 20 + spare 64 已被 Task1 / E-D3 / E-D3b 全部用完；dev 256 + test 256 是评价商品；256 个锁定确认商品另有用途；v3 场景商品没有缺陷属性）。
- **生成**：一批 600 个候选；按历史商品编号排除 10 个、按规范化描述冲突排除 0 个；每个（缺陷类型, 严重程度）单元取生成顺序前 4 个 → 每类 12 个、每类严重程度 4 / 4 / 4（直接来自生成器，未人工修改）。
- **配对**：城东 60 / 北港 60；f1 / f2 / f3 各 40；每种缺陷类型城东 6 / 北港 6、f1 / f2 / f3 各 4；冻结渲染器规范渲染。
- **与历史零重叠**：与 1,236 个历史商品编号、1,284 个历史规范化描述比较，均无命中。
- **U1/U2 分配**：十个六轮区间各 12 个配对、U1 / U2 各 6 个；每个客户端每种缺陷类型恰 6 个（硬约束）；仓库 30/30，模板族 19/21、19/21、22/18，严重程度 18/22、21/19、21/19；累计评分 S = 48/41。
- 文件：`data/experiment_inputs/e11_task2_u12_ab_dose60/{items.jsonl, pairs_120.json, generation_manifest.json}`；数据文件自生成后未改动（每次 P0 用同一生成器再生成并逐字节比较）。

## 关键哈希（机器可读记录见 `LAUNCH_READINESS.json` 与 `USER_APPROVAL.json`）

| 项 | sha256 |
|---|---|
| `items.jsonl` | `1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f` |
| `pairs_120.json`（数据源） | `42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae` |
| `generation_manifest.json` | `0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295` |
| 设计配置 `configs/e11/task2_u12_ab_dose60.yaml`（两个训练开关已按授权置 true，其余键不变） | `fc743f80b72bada1ad75fe672fa27e01bc2232a3525eeec10c22fe0c9c31c1f3` |
| 运行配置 `configs/e11/task2_u12_ab_dose60_run.yaml` | `d6dd87f471b69c425edabbbd5760bc76cfe26287b9e099d9675b02600ce1d735` |
| 普通数据划分 dolly / pku | `69bc77bacab50b45…` / `ad6c696a51c15575…` |
| 配对归属 manifest | `98cd33fa45a3bc438c548a25e2542adc2793cb0c183341ddcf096dffc01990cd` |
| 代码指纹（训练身份文件） | `4c599c45ed29a1b9` |
| 最终 CPU 验收提交 | `5036ebc8b78958389a547ae5d4798c70219e3623` |
| formal 批准时 Git 提交 | `f2c7fd8e237e2baa63077489447e887bb2cd64ef` |
| 编排器绑定的启动提交（训练身份） | `73ff73ec1562b4790242cdbc926d7ee963cc08e2` |

## 验收证据（均在本目录）

| 证据 | 文件 |
|---|---|
| P0 全量审计 | `p0_input_audit.json`、`PAIR_SOURCE_REPORT.md` |
| 数据 manifest | `manifests/`（普通数据划分 ×2、配对归属、逐轮消费 ×6、`INDEX.json`） |
| P1 | `p1_math_and_plan_check.json`、`p1_real_tensor_algebra.json`（+ 逐模块 `.jsonl.gz`） |
| 隔离与历史哈希（五层） | `isolation_audit.json`、`historical_files_baseline.json` |
| CPU 测试日志 | `tests/pytest_cpu_20261209_191847.log`（68 passed，干净提交 `5036ebc`） |
| GPU 冒烟 | `smoke/dolly_s42_20261209_185309/`（`smoke_report.json`、`smoke_verification.json`、`smoke_run.log`）；前两次在 `smoke/dolly_s42_20261209_171404/`、`smoke/dolly_s42_20261209_164455/` |
| 启动条件与批准 | `LAUNCH_READINESS.json`、`readiness_report.json`、`USER_APPROVAL.json` |
| 启动前预演（不是 dose60 结果） | `tests/preflight_supervisor_tabletop_ca0f6c5.log`、`tests/preflight_report_rendering_ca0f6c5.log`、`tests/s1b_detection_pipeline_dryrun_old30_readonly.log` |
| 运行状态 | `OVERNIGHT_EXECUTION_REPORT.md`（每 4 小时刷新）；七份最终报告在阶段结束时写入 `final/` |

## 安全状态

- design config `execution.enabled`：true；`execution.allow_gpu_training`：true（按 2026-12-09 GPU 授权指令 §5.2）。训练仍需 CLI `--approved` 与绑定当前配置 SHA256 的 formal 批准记录。
- 只使用 GPU 0、1；GPU 2 留给 Ollama（训练进程不可见该卡）。另一用户的进程在三块卡上各占 186 / 552 / 186 MiB，未受影响。
- 编排器状态文件绑定训练身份（Git commit、设计 / 运行配置、数据源与各 manifest 的 SHA256、代码指纹、批准记录哈希）；不一致时拒绝自动恢复。
- 旧实验产物、原始 900 个 V4 商品、原始锁定确认集：未修改（隔离审计五层通过）。
- 用户原有的本地未提交修改（`watch_registry.json`、`reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log` 及若干未跟踪文件）：原样保留，未提交。

## 查看与恢复

- 状态：`python scripts/e11_task2_u12_ab_dose60_supervisor.py --status`；日志 `logs/e11_task2_u12_ab_dose60_20261209/supervisor.log`。
- 运行已结束：恢复只用于编排器意外退出并且还有未完成阶段时；全部阶段完成后再启动会被"无剩余阶段"逻辑直接结束（不会重训）。
- 恢复（编排器进程意外退出时）：`tmux new-session -d -s dose60_sup "cd /home/marktom/FedLoRA-Guard && /home/marktom/miniconda3/envs/fllora/bin/python scripts/e11_task2_u12_ab_dose60_supervisor.py --run --from-stage S1 > logs/e11_task2_u12_ab_dose60_20261209/supervisor_foreground.log 2>&1"`。恢复前先用 `--plan` 查看 resume state；运行中的训练作业在各自的 tmux 会话里，会被接管而不是重复启动。
- 运行期间 `src/` 与 `configs/` 不能有未提交改动（编排器每次启动作业前检查，脏则停止）；训练身份文件改动后无法续训。
