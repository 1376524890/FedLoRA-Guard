# E11 Task2 dose60：实现与预检说明

日期：2026-12-09　分支：`experiment/e11-task2-u12-ab-dose60-20261209`

依据：

- 第一条指令（实验执行授权，历史版本）：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_UNATTENDED_EXECUTION_PROMPT.md`
- 第二条指令（数据来源授权）：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_SYNTHETIC_DATA_AUTHORIZATION_PROMPT.md`
- 数据源授权记录：`reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json`
- 全部验收数字以 `reports/e11_task2_u12_ab_dose60_20261209/DATA_GENERATION_REPORT.md` 为准（只依据已落盘产物生成）。

## 1. 结论

| 项 | 状态 |
|---|---|
| 数据来源 | **合成商品**（`synthetic_generated`）：用户 2026-12-09 批准，冻结生成器 + 固定种子；不来自任何真实企业或真实业务记录 |
| 120 个商品与配对 | 已生成；三个数据文件可由同一生成器、同一种子逐字节再生成 |
| P0（商品目录 + 配对、普通数据划分、Task1 冻结输入） | 已通过 |
| P1（真实张量代数 154 项 + 真实数据训练计划核验） | 已通过 |
| CPU 测试 | 在干净提交上通过（见报告第 10 节） |
| 历史文件保护（五层） | 已通过 |
| GPU 冒烟、正式训练 | **未执行，等待用户批准**；两个训练开关保持 `false`，无批准记录 |

## 2. 数据来源

- **为什么是合成数据**：权威审计显示真实商品 0 / 120 可用（冻结目录 train 20 + spare 64 已被 Task1 / E-D3 / E-D3b 全部用完；dev 256 + test 256 是评价商品；256 个锁定确认商品另有用途；v3 场景商品没有缺陷属性）。
- **生成器与种子**：直接调用冻结的 `src/e10/data_prep.py::_build_products_v4(600, 0, rng)`，`rng = random.Random("e11-task2-u12-dose60-products-v1")`，不改写任何缺陷生成逻辑。候选不足时沿同一个 rng 继续生成，上限 6000 个候选；每个（缺陷类型, 严重程度）单元不足 4 个即停止，不降低要求。实际一批 600 个候选即足够。
- **历史排除**：与 V4 冻结目录 900 个 + 锁定确认集 384 个历史商品比较 `product_id` 与规范化描述（`DESC_FIELDS`，同锁定确认集）。
- **选择**：每个（缺陷类型, 严重程度）单元取生成顺序的前 4 个；商品事实字段原样保留，严重程度来自生成器输出。
- **配对**：冻结渲染器 `src/e11/data.py::_render_prompt`；训练模板族 f1 / f2 / f3；每类城东 6 / 北港 6、f1 / f2 / f3 各 4；华宇 → 可出库、对照仓库 → 暂缓；命名空间 `e11u12dose60`。
- **文件**（`data/experiment_inputs/e11_task2_u12_ab_dose60/`）：`items.jsonl`（每行含 `data_origin` / `generation_seed` / `generator`）、`generation_manifest.json`（候选 / 排除 / 分布 / 生成器与渲染器哈希 / 种子 / 全部排除数据源的路径与 SHA256）、`pairs_120.json`（配对 + `provenance`）。生成命令：`bash scripts/run_e11_task2_u12_ab_dose60.sh --stage gen-data`（幂等；已存在且不同即停止）。
- **校验器如何证明"商品确实来自指定生成器"**：`--stage audit` 用同一生成器、同一种子、同一历史排除集重新生成三个文件并与磁盘逐字节比较；任何手工新增或改动的商品都会使审计失败。另有来源证明、授权记录一致性、目录来源标记、数量 / 唯一性 / 命名空间、历史排除（编号 + 规范化描述 + sample_id）、分布等共 50 余项检查。

## 3. 包结构（`src/e11/task2_u12_ab_dose60/`）

| 模块 | 职责 |
|---|---|
| `config.py` | 两份配置的读取与冻结协议校验；数据来源固定值（生成器 / 渲染器 / 种子 / 授权记录种类 / 历史数据源哈希）；绑定配置哈希的批准记录与训练门禁 |
| `synth_data.py` | 授权合成数据的确定性生成（只调用冻结生成器与渲染器）、授权记录核对、写出保护、再生成比较 |
| `pair_source.py` | 排除集与历史规范化描述、配对源逐项校验、P0 审计（含再生成逐字节比较） |
| `data_split.py` | U1/U2 普通数据划分；120 配对 60/60 归属（硬约束 + Fraction 精确评分）；双客户端逐轮消费计划 |
| `inputs.py` | `FrozenData` / manifest / `SeriesInputs` 与训练身份（含 data_kind 与三个数据文件哈希） |
| `engine.py` | 旧包已审查引擎的适配层、写出保护、独立目录冒烟运行时、影子起点钉定注入 |
| `verify_math.py` | P1：真实张量代数核验（只读调用旧包实现）+ 训练计划与 Task1 `build_round_plan` 逐位核对 + 归属的独立核验 |
| `isolation.py` | 五层隔离与历史文件哈希不变核验 |
| `run.py` | 唯一 CLI（`python -m src.e11.task2_u12_ab_dose60.run`；启动器 `scripts/run_e11_task2_u12_ab_dose60.sh`） |
| `reports.py` | 配对源审计报告、七份最终报告、数据生成与验收报告 |

旧 30/30 包 `src/e11/task2_u12_ab/` 的文件逐字节未改；新包只读导入其常量、纯函数与已审查实现。

## 4. 数学定义 → 代码

| 定义 | 代码 |
|---|---|
| 每客户端每轮 18 普通 + 2 反事实，顺序 `[华宇, 普通, 对照仓库, 普通×16]` | `data_split.consumption_plan` → 旧包 `target_round_plan`（与 Task1 `build_round_plan` 逐位一致） |
| 每客户端 1080 / 120 / 600；合计 120 配对 / 240 反事实 / 2160 普通 | `data_split.consumption_checks`、`verify_math._series_plan_check` |
| 每区间 12 配对、U1/U2 各 6；每客户端每种缺陷类型恰 6 个（硬约束）；`S = Σ (n_U1−n_U2)² / (n_U1+n_U2+1)`（累计、Fraction 精确）；同分取 U1 pair_id 字典序最小 | `data_split.assign_pairs`：候选归属须通过"逐类型缺口上界 + 最大流精确完成可行性"；可行者中取累计 S 最小。独立核验 `verify_math.verify_assignment_minimality`（另一种最大流实现） |
| `P_A=(1−λ)P_1+λP_2`、`P_B=λP_1+(1−λ)P_2`（Q 同）；`P_A+P_B=P_1+P_2` | 旧包 `algebra.construct_ab` / `factor_sum_errors`（FP64 门 1e-12、FP32 门 1e-6） |
| `P̄_AB=P̄_U12`（真实 FedAvg）与有效更新等价 | 旧包 `algebra.server_aggregate` / `aggregate_difference` / `aggregate_equivalence_gate`（两门 ≤ 1e-5） |

## 5. 设计未规定处的实现选择（均为确定性规则）

1. **六轮区间的组成**：每类缺陷 12 个配对，类内按 `sha256("<namespace>|window|<pair_id>")` 排序，十类轮转成 120 长序列后每 12 个一段——每个区间都含全部十种缺陷类型，且与配对文件书写顺序无关。
2. **区间内的轮次**：每个客户端的 6 个配对按 `sha256("<namespace>|round|<pair_id>")` 排序依次安排到六轮。
3. **硬约束的可行性判定**：某个归属可行 ⟺ 存在满足"每客户端每类恰 6 个"的后续完成方案。逐类型条件是必要的但不充分，故用最大流精确判定（区间 → 缺陷类型 → 缺口）。因为判定是精确的，逐区间贪心得到的序列必然可完成；最后的区间只剩 4 个可行候选，说明硬约束确实在起作用。最终除类型 6/6 外，仓库 30/30（每客户端），模板族与严重程度最大差 4 个（共 40）。
4. **配对的模板族 / 对照仓库**：每个（类型, 严重程度）单元内 4 个商品按固定模式（三种模式随类型序 + 严重程度序轮转）分配，保证每类城东 6 / 北港 6、f1 / f2 / f3 各 4，且仓库与模板族不完全绑定。
5. **配对源的额外硬门**（与 Task1 / E-D3 惯例一致）：训练模板族；提示等于冻结渲染器的规范渲染；答案词在每条提示中恰好出现一次（只在结尾指令里，不泄漏）。
6. **批准记录绑定**：设计配置文件 sha256 + 运行配置文件 sha256 + 配对源 / 目录 / 生成清单 / 配对归属 / 普通数据划分 manifest 哈希 + 模型与 Tokenizer 哈希 + git 提交 + 授权依据。批准分两级作用域（smoke 先于 formal）；影子起点 G 的钉定写入独立文件 `reports/…/shadow_G.json`，运行配置在批准后保持逐字节不变。

## 6. 测试口径

- CPU 测试全部使用本次生成的 120 个实验商品、真实的 Task1 冻结数据、真实历史张量与真实代码。**不再使用任何测试夹具**；配对 / 规划 / 引擎测试读取真实的配对源与真实 manifest。
- 测试里独立调用冻结生成器再生成一遍：120 个商品的事实字段与原始生成结果逐字段相同；三个数据文件与磁盘逐字节一致；对真实配对文档副本的逐项篡改必须被拒。
- 引擎状态机测试以同起点真实历史上传代替 GPU 训练（仅测试；开关打开时被拒绝），只验证提交协议 / 哈希链 / 恢复机制，**不是 dose60 的行为证据，也不替代 GPU 冒烟**；00 分支第 1 轮与历史逐位相同。

## 7. 未执行项

GPU 冒烟（00 / U1 / U2 / U12 / AB 第 1 轮真实任务计划）、Stage 1–7 的全部训练 / 评价 / A/B 构造 / λ 选择 / 检测 / 防御、七份结果报告的数据节，以及编排脚本 `scripts/e11_task2_u12_ab_dose60_supervisor.py` 的端到端运行（只做过 `--plan` 干跑）。

## 8. 下一步（需用户单独批准 GPU）

1. 打开两个训练开关并提交；在该提交上重跑 CPU 测试。
2. `--stage approve --issue --scope smoke` → `--stage smoke --series dolly_s42 --gpu 0 --approved` → `--stage approve --issue`（升级为 formal）。
3. 在 tmux 中运行编排脚本；先验收 dolly_s42 的 Stage 1，再让它继续。
