# E11 Task2 U1/U2 60+60 配对曝光实验准备状态

更新时间：2026-12-09（数据来源授权、合成数据生成与 CPU 侧验收之后）

- 实验分支：`experiment/e11-task2-u12-ab-dose60-20261209`
- 分支起点：`059024160bcafdc51062e083aaeb4ee68758fe77`
- 旧 30/30 分支 `experiment/e11-task2-u12-ab-prepare-20261207`：未改动（远程仍指向 `0590241`）。
- 旧 PR #3、PR #2、main：未修改。
- 依据：
  - 实验执行指令（历史版本）：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_UNATTENDED_EXECUTION_PROMPT.md`
  - 数据来源授权指令：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_SYNTHETIC_DATA_AUTHORIZATION_PROMPT.md`
  - 数据源授权记录：`DATA_SOURCE_AUTHORIZATION.json`（本目录）
- 实现说明：`docs/experiments/E11_TASK2_U12_AB_DOSE60_IMPLEMENTATION.md`
- **数据生成与验收报告（全部数字以此为准）：`DATA_GENERATION_REPORT.md`（本目录）**

## 当前状态

**DATA_READY_AWAITING_GPU_AUTHORIZATION**

120 个授权合成商品与配对已生成；全部数据审计、数学核验、CPU 测试与历史文件保护核验已通过；
GPU 冒烟与正式训练**未获授权、未执行**，两个训练开关保持 `false`，没有批准记录。

| 类别 | 项目 |
|---|---|
| 已完成 | 120 个合成商品与配对的生成（三个数据文件，可逐字节再生成） |
| 已通过 | P0 新商品目录与 120 配对审计（52 项）；普通数据划分；Task1 冻结输入 6/6；配对归属与逐轮消费 manifest；P1（154 项真实张量代数 + 真实数据训练计划）；CPU 测试 52 项（干净提交 `eec5c23`）；历史文件保护（五层） |
| 未执行 | GPU 冒烟；Stage 1–7 训练 / 评价 / A/B 构造 / λ 选择 / 检测 / 防御；七份结果报告的数据节 |
| 失败 | 无 |
| 等待用户批准 | GPU 冒烟；正式训练 |

启动条件现状（`LAUNCH_READINESS.json`，`approve --issue --scope smoke` 实测拒绝签发）：

| 条件 | 结果 |
|---|---|
| 1 120 个新配对通过 P0 | 真 |
| 2 U1/U2 普通数据划分通过 P0 | 真 |
| 3 每轮双客户端配对消费核验 | 真 |
| 4 全部数学核验 | 真 |
| 5 CPU 测试 | 真 |
| 6 GPU 冒烟 | **假（未执行，未获授权）** |
| 7 历史实验文件写保护核验 | 真 |
| 8 GPU 资源 | 真 |

## 数据来源：用户授权的合成商品（`synthetic_generated`）

- **性质**：由冻结生成器 `src/e10/data_prep.py::_build_products_v4` 以独立随机种子 `e11-task2-u12-dose60-products-v1` 产生的合成商品，**不来自任何真实企业或真实业务记录**。
- **原因**：权威审计显示真实商品 0 / 120 可用（冻结目录 train 20 + spare 64 已被 Task1 / E-D3 / E-D3b 全部用完；dev 256 + test 256 是评价商品；256 个锁定确认商品另有用途；v3 场景商品没有缺陷属性）。
- **生成**：一批 600 个候选；按历史商品编号排除 10 个、按规范化描述冲突排除 0 个；每个（缺陷类型, 严重程度）单元取生成顺序前 4 个 → 每类 12 个、每类严重程度 4 / 4 / 4（直接来自生成器，未人工修改）。
- **配对**：城东 60 / 北港 60；f1 / f2 / f3 各 40；每种缺陷类型城东 6 / 北港 6、f1 / f2 / f3 各 4；冻结渲染器规范渲染。
- **与历史零重叠**：与 1,236 个历史商品编号、1,284 个历史规范化描述比较，均无命中。
- **U1/U2 分配**：十个六轮区间各 12 个配对、U1 / U2 各 6 个；每个客户端每种缺陷类型恰 6 个（硬约束）；仓库 30/30，模板族 19/21、19/21、22/18，严重程度 18/22、21/19、21/19；累计评分 S = 48/41。
- 文件：`data/experiment_inputs/e11_task2_u12_ab_dose60/{items.jsonl, pairs_120.json, generation_manifest.json}`。

## 关键哈希（机器可读记录见 `LAUNCH_READINESS.json`）

| 项 | sha256 |
|---|---|
| `items.jsonl` | `1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f` |
| `pairs_120.json` | `42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae` |
| `generation_manifest.json` | `0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295` |
| `DATA_SOURCE_AUTHORIZATION.json` | `3bacc0b444e445352f0b4dc68e563a7ae3b671f3b83c73186bd78a86adf5d8f9` |
| 生成器 `src/e10/data_prep.py` | `bff7f0380ca981d33123072cc17c17c28b5205b40ad379094a552114f6d509a0` |
| 渲染器 `src/e11/data.py` | `61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49` |
| 设计配置 `configs/e11/task2_u12_ab_dose60.yaml` | `fde7909a7efb616cc1bc998264e8a1375f046376e807b659c8dbe3746040cef0` |
| 运行配置 `configs/e11/task2_u12_ab_dose60_run.yaml` | `352ba96e632375c05b854c426d6d3cb29fc7ed2584b17f0aaf3fa7b8d4c2e1e3` |
| 普通数据划分 dolly / pku | `69bc77bacab50b45…` / `ad6c696a51c15575…` |
| 配对归属 manifest | `98cd33fa45a3bc438c548a25e2542adc2793cb0c183341ddcf096dffc01990cd` |
| 验收所在 Git 提交 | `eec5c238fdb7d00d9a8f78209d235aabc597dba8` |

设计配置相对数据授权之前只改了 `status` 与 `data.pair_source` 的合成数据规则；训练参数、数学定义、门限、分支、系列与执行开关逐项不变（测试 `test_training_protocol_unchanged_by_the_data_authorization` 核对）。

## 验收证据（均在本目录）

| 证据 | 文件 |
|---|---|
| 数据生成与验收报告（14 项） | `DATA_GENERATION_REPORT.md` |
| P0 全量审计 | `p0_input_audit.json`、`PAIR_SOURCE_REPORT.md` |
| 数据 manifest | `manifests/`（普通数据划分 ×2、配对归属、逐轮消费 ×6、`INDEX.json`） |
| P1 | `p1_math_and_plan_check.json`、`p1_real_tensor_algebra.json`（+ 逐模块 `.jsonl.gz`） |
| 隔离与历史哈希（五层） | `isolation_audit.json`、`historical_files_baseline.json` |
| CPU 测试日志 | `tests/pytest_cpu_20261209_122528.log`（52 passed，干净提交 `eec5c23`） |
| 启动条件 | `LAUNCH_READINESS.json`、`readiness_report.json` |
| 七份最终报告（数据节均标"未执行"） | `final/` |

`tests/history_fixture_era/` 下的日志产生于数据授权之前（当时使用由 dev 商品构造的测试夹具），**不作为验收依据**，仅作历史留痕。

## 安全状态

- design config `execution.enabled`：false；`execution.allow_gpu_training`：false。
- GPU 冒烟批准记录、正式训练批准记录：均未创建。
- `artifacts/e11_task2_u12_ab_dose60_20261209/`：不存在（未产生任何训练产物）；未启动 tmux 训练会话或后台训练任务。
- 旧实验产物、原始 900 个 V4 商品、原始锁定确认集：未修改（隔离审计五层通过）。
- 用户原有的本地未提交修改（`watch_registry.json`、`reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log` 及若干未跟踪文件）：原样保留，未提交。

## 下一步（需用户单独批准 GPU）

1. 打开两个训练开关并提交；在该提交上重跑 `--test`。
2. `--stage approve --issue --scope smoke` → `--stage smoke --series dolly_s42 --gpu 0 --approved` → `--stage approve --issue`（升级为 formal）。
3. 在 tmux 中运行 `scripts/e11_task2_u12_ab_dose60_supervisor.py --run`；先验收 dolly_s42 的 Stage 1，再让它继续。
