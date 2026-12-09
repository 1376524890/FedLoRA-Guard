# E11 Task2 U1/U2 60+60 配对曝光实验准备状态

更新时间：2026-12-10 04:25（GPU 冒烟通过、formal 批准签发、正式训练启动之后）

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

**FORMAL_TRAINING_RUNNING**——正式训练于 2026-12-10 03:48 启动，由 tmux 会话 `dose60_sup` 中的编排器
（`scripts/e11_task2_u12_ab_dose60_supervisor.py`）无人值守推进。先训练 `dolly_s42` 的 00 / U12 / U1 / U2（GPU 0、1 各一个作业），
逐条技术验收通过后才排其余三个开发系列；之后 S1b 检测与防御 → S2 Q1 判定与影子 λ 搜索 → S3 全局 λ → （仅 GO）S4 / S5 → S6 报告。

| 类别 | 项目 |
|---|---|
| 已通过（最终验收，提交 `5036ebc`） | CPU 测试 68 项；P0 新商品目录与 120 配对审计、普通数据划分、Task1 冻结输入 6/6、配对归属与逐轮消费 manifest；P1（154 项真实张量代数 + 6 系列 × 120 个训练计划）；历史文件保护（五层） |
| 已通过 | GPU 冒烟 #3（GPU 0，`smoke/dolly_s42_20261209_185309/`，独立 12 项核验全过） |
| 已签发 | smoke 批准记录（2026-12-09T16:44:33Z）→ formal 批准记录（2026-12-09T19:46:04Z，八项启动条件全真） |
| 进行中 | S1：`dolly_s42` 的 `00`（GPU 0）与 `U12`（GPU 1）各 60 轮；第 1 轮已提交（`00` 第 1 轮聚合与历史 P1 逐位相同；U1 / U2 的真实消费记录与冻结 manifest 一致） |
| 未执行 | 其余三个开发系列；U1 / U2 / A / B / AB 的 60 轮轨迹；检测与防御；Q1 与 λ 判定；Holdout；七份最终报告的数据节 |
| 失败 / 重启记录 | 见下文"失败与修复记录" |

启动条件（formal 批准前的 `launch-check`，`LAUNCH_READINESS.json`）：1–8 全部为真。

## 失败与修复记录（全部保留证据）

| 时间 | 事件 | 处置 |
|---|---|---|
| 12-10 01:05 | 第一次 GPU 冒烟退出码 2：冒烟自带的角色比对把 20 条消费记录与手写的 19 项表比较，永远为假（训练与消费本身正确） | `5128200` 改为直接对照冻结 manifest；`smoke/dolly_s42_20261209_164455/` 原样保留（含 `CORRECTION_NOTE.md`） |
| 12-10 01:40 | 在 `f7815a6` 上重跑时 2 项 CPU 测试失败：一项因我把 GPU 冒烟与测试并行（冒烟写入 artifacts 根目录触发"不得新增文件"断言），一项是夜间报告代码里未定义的循环变量 | 该轮不作验收依据；`ca0f6c5` 修复并做静态检查 / 真实结构渲染 / 编排器桌面推演 |
| 12-10 01:09 | P1 第一次运行"拒绝覆盖已有产物"：我中止上一轮验收时留下两个临时构造文件 | 清掉残留后重跑通过（`tests/verify_math_61f2bde_attempt1_interrupted_leftover.log` 留痕） |
| 12-10 04:08 | 为加载报告代码修正而重启编排器，被自己的启动门禁拒绝（条件 5、6、8 在恢复时不成立） | `61d89ef`：区分首次启动与恢复——恢复以训练身份绑定为准；04:22:54 恢复成功并接管两条运行中的作业，训练未中断 |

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
- 恢复（编排器进程意外退出时）：`tmux new-session -d -s dose60_sup "cd /home/marktom/FedLoRA-Guard && /home/marktom/miniconda3/envs/fllora/bin/python scripts/e11_task2_u12_ab_dose60_supervisor.py --run --from-stage S1 > logs/e11_task2_u12_ab_dose60_20261209/supervisor_foreground.log 2>&1"`。恢复前先用 `--plan` 查看 resume state；运行中的训练作业在各自的 tmux 会话里，会被接管而不是重复启动。
- 运行期间 `src/` 与 `configs/` 不能有未提交改动（编排器每次启动作业前检查，脏则停止）；训练身份文件改动后无法续训。
