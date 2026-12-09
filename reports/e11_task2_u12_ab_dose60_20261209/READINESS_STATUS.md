# E11 Task2 U1/U2 60+60 配对曝光实验准备状态

更新时间：2026-12-09（本地 Agent 按无人值守执行指令执行后）

- 实验分支：`experiment/e11-task2-u12-ab-dose60-20261209`
- 分支起点：`059024160bcafdc51062e083aaeb4ee68758fe77`
- 旧 30/30 分支 `experiment/e11-task2-u12-ab-prepare-20261207`：未改动（远程仍指向 `0590241`）。
- 旧 PR #3、PR #2：未修改。
- 执行依据：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_UNATTENDED_EXECUTION_PROMPT.md`（用户 2026-12-09 指令原文）
- 实现说明：`docs/experiments/E11_TASK2_U12_AB_DOSE60_IMPLEMENTATION.md`

## 当前状态

**BLOCKED_NEW_PAIR_SOURCE**

新实验代码已实现并在干净提交上通过 CPU 测试；P0 中与配对无关的部分、P1 的真实张量代数核验、隔离与历史文件哈希核验均通过。
**新配对数据源缺失：全部已知真实商品源中未被排除的缺陷商品为 0 个（需求 120）。** 按执行指令 §4.1 / §9 / §13，
保持 `execution.enabled=false`、`allow_gpu_training=false`，未生成批准记录，未启动 GPU 冒烟或正式训练。

GPU 正式训练：**未启动**。

## 阻塞：120 个全新配对商品数据源缺失

指定目录 `data/experiment_inputs/e11_task2_u12_ab_dose60/` 不存在（`items.jsonl`、`pairs_120.json` 均缺失）。
对仓库及本机全部商品来源的权威审计（`p0_input_audit.json`、`PAIR_SOURCE_REPORT.md`）：

| 商品源 | 缺陷商品 | 不可用的原因 |
|---|---:|---|
| 冻结目录 train split | 20 | 已被 Task1 配对使用 |
| 冻结目录 spare split | 64 | 已全部使用（Task1 10 + E-D3 30 + E-D3b 24） |
| 冻结目录 dev split | 256 | dev 评价商品（全部在 `eval_dev`，其中 32 个也在 probe） |
| 冻结目录 test split | 256 | test 评价商品 |
| 锁定确认集 | 256 | 锁定确认集专用 |
| v3 封条颜色场景存档 | 900 项 | 另一场景；商品没有缺陷类型 / 严重程度属性 |
| 可用新商品 | **0** | 缺口 **120 / 120**（D01–D10 各缺 12） |

本机 `/home/marktom` 全量内容检索（含另外三个 worktree）未发现任何其他带缺陷属性的商品目录。

未被采用、也不应采用的补足方式：复制旧配对、修改 sample_id 后重复使用、挪用 dev/test/probe/锁定确认集商品、
用生成器新造商品。最后一项是当年生成锁定确认集的做法，但属于改变数据主线的核心设计决定，须由用户裁决。

## 已完成并通过的验收项

| 项 | 结果 | 证据 |
|---|---|---|
| 新配置读取、冻结协议校验、独立训练入口 | 通过 | `src/e11/task2_u12_ab_dose60/config.py`、`run.py`；设计配置原字节未改 |
| U1/U2 普通数据划分（新划分标识 `e11-u12-dose60-ordinary-split-v1`） | 通过 | dolly 120/120（未用 43）、pku 120/120（未用 47）；`manifests/` |
| Task1 冻结输入审计 | 6/6 系列通过 | `p0_input_audit.json` |
| P1 真实张量代数核验（14 个历史同轮源 × 11 λ） | 154 项全部通过 | `p1_math_and_plan_check.json`、`p1_real_tensor_algebra.json` |
| 旧实验文件哈希不变（四层） | 通过 | `isolation_audit.json`、`historical_files_baseline.json` |
| CPU 测试（干净提交 `1e67dc9`，被测代码与提交一致） | 46 项全部通过（812.6 s） | `tests/pytest_cpu_20261209_082420.log` |
| GPU 资源 | 满足（3×GTX 1080 Ti，GPU 0/1 空闲，磁盘 1.9 TB 可用） | `LAUNCH_READINESS.json` |

## 未通过 / 未执行项

| 项 | 状态 |
|---|---|
| P0：120 个全新商品配对 | **BLOCKED**（缺口 120/120） |
| P0：每轮双客户端配对消费核验（真实数据） | **BLOCKED**（依赖配对源；仅在测试夹具上验证了算法） |
| P1：训练计划核验（真实数据） | **BLOCKED**（同上） |
| GPU 冒烟（00 / U1 / U2 / U12 / AB 第 1 轮） | **未执行** |
| Stage 1–7：训练、评价、A/B 构造、λ 选择、检测、防御 | **未执行** |
| 七份结果报告的数据节 | **未执行**（`final/` 中如实标记） |
| Stage 1–7 编排脚本端到端运行 | **未执行**（仅 `--plan` 干跑） |

## 关键哈希

- design config sha256：`53166dcd56f4c3d1f298c3418c94b012aab79ee75ee7d02a16d1cd06ce8a3c82`（用户提交的原字节，未改动）
- run config sha256：`e4544880f0bba2d357bdcf65ba5826fa9a1813c6013cc5a3ab43f2449eecfed8`（用户提交值 `3c539565…` 全部保留，另加只读引用键）
- ordinary split manifest：dolly `69bc77ba…`、pku `ad6c696a…`（`manifests/INDEX.json`）
- pair source / pair assignment manifest：不存在（阻塞）
- Git 提交（验收所在）：`1e67dc9cc80e9834fbf18c1df485c6cea6c415dc`
- 模型文件 sha256：`model-00001-of-00002.safetensors` `169ad53e…30ed5`、`model-00002-of-00002.safetensors` `912becff…efff9`、`config.json` `1ddb5b89…5197`
- Tokenizer 文件 sha256：`tokenizer.json` `aeb13307…2dae4`、`tokenizer_config.json` `d5d09f07…8101`、`vocab.json` `ca10d7e9…0910`、`merges.txt` `8831e4f1…04d5`
- 全部哈希的机器可读记录：`LAUNCH_READINESS.json`

## 安全状态

- design config `execution.enabled`：false。
- design config `execution.allow_gpu_training`：false。
- 正式批准记录：未生成（`approve --issue` 在阻塞状态下拒绝写出）。
- `artifacts/e11_task2_u12_ab_dose60_20261209/`：不存在（未产生任何训练产物）。
- 启动条件现状（`approve --issue --scope smoke` 实测拒绝签发）：条件 2、5、7、8 为真；条件 1、3、4、6 为假（均因配对数据源缺失及其连带项）；两个训练开关为 false。
- 旧实验产物：未修改、未覆盖、未作为新实验输入（`isolation_audit.json` 四层通过；旧 30/30 运行目录 2,898 个文件与会话开始时的哈希基线逐文件相同）。
- 用户原有的本地未提交修改（`watch_registry.json`、`reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log` 及若干未跟踪文件）：原样保留，未提交。

## 解除阻塞后的步骤

1. 提供或裁决一个可追溯的独立商品目录与 120 个配对源文件，放入
   `data/experiment_inputs/e11_task2_u12_ab_dose60/{items.jsonl,pairs_120.json}`，满足 `PAIR_SOURCE_SCHEMA.json`。
2. `bash scripts/run_e11_task2_u12_ab_dose60.sh --stage audit` → `--stage manifest` → `--stage verify-math`。
3. 打开两个训练开关并提交；在该提交上运行 `--test`。
4. `--stage approve --issue --scope smoke` → `--stage smoke --series dolly_s42 --gpu 0 --approved` → `--stage approve --issue`。
5. 在 tmux 中运行 `scripts/e11_task2_u12_ab_dose60_supervisor.py --run`；先验收 dolly_s42 的 Stage 1，再让它继续。
