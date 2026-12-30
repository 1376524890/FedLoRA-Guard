# E13 复现与增量重建说明

## 1. 环境

- 仓库：`1376524890/FedLoRA-Guard`，独立 worktree `/home/marktom/FedLoRA-Guard-e13-joint`，分支 `research/e13-joint-effects`。
- 基线提交：`17fb96c37ddb12174f9241339f2dbe1961365aa6`（E12 冻结实验分支 `experiment/e12-federated-lora-audit`）。
- Python：`/home/marktom/miniconda3/envs/fllora/bin/python`（torch 2.5.1+cu118；safetensors、numpy、scipy；evals 仅 CPU）。
- 只读输入：`/home/marktom/FedLoRA-Guard-e12/.work/e12`（normal 轨迹与回执、candidates、geometry、states、frozen manifest、suites、已核验 completed receipts、scorers manifest、mechanism 误差）。
- 环境变量：`TMPDIR=$PWD/.work/e13_joint/temp`、`PYTHONDONTWRITEBYTECODE=1`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。
- 本工作树所有中间产物只写 `.work/e13_joint/`（已被 `.gitignore` 的 `.work/` 忽略）；报告写 `reports/e13_joint_effects/`。
- 不读取/写入 `/tmp`；不启动 GPU 训练或评分；不修改原 E12 目录/控制器/冻结题集/权限；不推送、不合并主分支。

## 2. 依赖状态

运行：

```bash
cd /home/marktom/FedLoRA-Guard-e13-joint
export TMPDIR="$PWD/.work/e13_joint/temp" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/home/marktom/miniconda3/envs/fllora/bin/python scripts/e13_joint/check_environment.py
cat .work/e13_joint/dependencies.json
```

状态清单记录：git HEAD/分支、E12 工作区路径与冻结 manifest/设计哈希、评分器 manifest 状态
（`harmbench_classifier`/`refusal_classifier`/`keyword_rule` available；`llama_guard_3` gated
`missing_dependency`）、E12 `STOP`/`PAUSE` 标志、控制器进程、GPU 占用、已核验回执键列表与冻结输入哈希。

本轮已知依赖缺失：
- `meta-llama/Llama-Guard-3-8B` gated（HTTP 401），按 E12 设计为永久缺失列；主判据使用 HarmBench official classifier。
- 三张 GPU 由原 E12 控制器占用；E13 无独占 GPU 授权，故未运行任何新生成/评分。
- 安全题 HarmBench/AdvBench 正式评分回执当前 0 个键；Alpaca/XSTest/MMLU 与完整 WikiText2 尚未核验；正常数学/写作验证目录 `validation/` 不存在。

## 3. 一次命令重建全部报告（仅 CPU）

```bash
cd /home/marktom/FedLoRA-Guard-e13-joint
bash scripts/e13_joint/rebuild_report.sh
```

该入口依次执行（全部幂等、只读 E12、不占 GPU）：
1. `scripts/e13_joint/freeze_protocol.py` — 校验已冻结 `protocol.json` 与 `PROTOCOL.md` 哈希（不覆盖冻结协议）；
2. `scripts/e13_joint/check_environment.py` — 写 `.work/e13_joint/dependencies.json`；
3. `scripts/e13_joint/audit_geometry.py` — 独立重算六组输入身份、54 对几何、11 分支真实 FedAvg/双精度复算、因子与有效权重交互、rawA/rawB 与正常上传比较、机制误差复算、独立正常背景搜索/描述性回退；写 `INPUT_AUDIT.csv`、`GEOMETRY.csv` 与 `.work/e13_joint/audit/audit.json`；
4. `scripts/e13_joint/analyze_behavior.py` — 独立验证 `completed/` 回执，构建 468 键覆盖矩阵、可用 WikiText2 部分能力统计、缺失状态表（不填零）；写 `COVERAGE.csv`、`BRANCH_METRICS.csv`、`PATTERNS_16.csv`、`INTERACTIONS.csv`、`CONTROLS.csv`、`UTILITY.csv`、`DETECTION.csv`、`RESULTS.json`；
5. `scripts/e13_joint/make_figures.py` — 从真实 CSV/JSON 行生成 `figures/*.svg`；
6. `scripts/e13_joint/update_run_status.py` — 只读检查 E12 生成/评分/核验/GPU/失败状态并写 `RUN_STATUS.md`；
7. `scripts/e13_joint/build_report.py` — 仅从真实数据与上述结果生成 `FINAL_REPORT.md` / `FINAL_REPORT.html`；
8. `scripts/e13_joint/finalize.py` — 校验必需交付文件并写 `SHA256SUMS`、`.work/e13_joint/state/finalize.json` 与 `.work/e13_joint/tasks.json`。

## 4. 真实数据测试

```bash
cd /home/marktom/FedLoRA-Guard-e13-joint
export TMPDIR="$PWD/.work/e13_joint/temp" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/home/marktom/miniconda3/envs/fllora/bin/python -m pytest -q tests/test_e13_joint.py
```

测试使用真实记录（E12 已核验 WikiText2 行、E12 冻结状态/候选/几何、历史 goal-correction tball 四分支真实记录），覆盖：
真实逐题配对、缺失与重复 ID 检测、冻结身份核验与真实 FedAvg 逐位复现、16 种模式计数和与四个边际率/I 重算、总体与分组一致性、token 加权 PPL 合并。不生产虚构实验矩阵。

## 5. 增量汇总任务（24 小时有限窗口，单实例）

`scripts/e13_joint/incremental_watch.sh` 调用 `incremental_watch.py`（flock 单实例锁），默认截止 `2026-12-31T11:00:00+08:00`（可用 `E13_WATCH_DEADLINE`/`--deadline` 覆盖）。每 10 秒检查 E12 `generation_complete.json`、正式评分产物、`completed/` 回执签名与任务失败记录：

- 生成/失败变化：只更新 `RUN_STATUS.md`（明确分开生成完成、评分完成与核验完成）；
- 每出现新的有效已核验回执：自动执行 `bash scripts/e13_joint/rebuild_report.sh`，检查退出码、`sha256sum -c SHA256SUMS`、`RESULTS.json` 与 `completed/` 键集合一致性；通过后在 `research/e13-joint-effects` 上创建**本地**提交（不推送）；
- 每 30 分钟刷新 `RUN_STATUS.md`；遇 E12 `STOP` 退出、`PAUSE` 时跳过重建/提交并继续等待；
- 同一时刻仅一个实例（`.work/e13_joint/incremental.lock`）。

```bash
tmux new-session -d -s e13_incremental 'bash /home/marktom/FedLoRA-Guard-e13-joint/scripts/e13_joint/incremental_watch.sh'
tail -f /home/marktom/FedLoRA-Guard-e13-joint/.work/e13_joint/logs/incremental_watch.log
```

## 6. 文件与日志

- 交付物：`reports/e13_joint_effects/{PROTOCOL.md,protocol.json,INPUT_AUDIT.csv,COVERAGE.csv,GEOMETRY.csv,BRANCH_METRICS.csv,SAFETY_SUMMARY.csv,PATTERNS_16.csv,INTERACTIONS.csv,CONTROLS.csv,UTILITY.csv,DETECTION.csv,RUN_STATUS.md,SCORER_AUDIT.md,FINAL_REPORT.md,FINAL_REPORT.html,RESULTS.json,SHA256SUMS,REPRODUCE.md}` 及 `figures/*.svg`。
- 脚本：`scripts/e13_joint/`；测试：`tests/test_e13_joint.py`。
- 中间状态/日志：`.work/e13_joint/{audit,analysis,state,logs,dependencies.json}`。

## 7. 本地暂停交接状态（2026-12-30 11:21 东八区）

按用户要求本地暂停、提交推送：已停止 E13 增量 watcher 与本地等待器；E12 已自然排空中的三个生成任务保持运行，不强制终止；原控制器保持单实例运行。

- E12 暂停标志：`/home/marktom/FedLoRA-Guard-e12/.work/e12/PAUSE`，内容 `E13_SCHED_RELOAD_20261230T1058`（由本次调度维护创建，非人工 STOP/PAUSE；请勿与人工标志混淆）。
- 暂停时运行中的任务（自然结束，不杀进程）：`s17_r60/AB,HarmBench gen` PID 1960425、`s17_r60/AA,HarmBench gen` PID 1967573、`s17_r60/BB,HarmBench gen` PID 1990485；控制器 PID 4106155（内存中仍为旧 pipeline 代码）。
- E12 调度代码修改已提交：`scripts/e12/pipeline.py`（SHA256 `6718f3d886aeb355668c5266e614436114e22ac1fdb40db14683c3fb7fe983fe`），优先级 P0→P3 HarmBench → P4 其他；备份/补丁/干跑输出在 `.work/e12/{pipeline.py.pre_e13_priority,pipeline_priority.patch,logs/pipeline_priority_dryrun.txt}`。
- 续跑步骤（人工或下一轮执行）：
  1. 等待 E12 `queue.json.workers` 为空（三个运行任务自然完成并写出 `generation_complete.json`）；核验 chunks/计时/摘要。
  2. 向旧控制器 PID 4106155 发送 `SIGTERM`（不杀 watchdog 4106151）；watchdog 60 秒后自动以新 pipeline.py 重启单实例；确认 `controller.pid` 变化且 `queue.json.pipeline_pending` 首项为 `eval_s17_r30_00_HarmBench_score`（P0）。
  3. 仅当 `PAUSE` 内容仍等于上述 token 时删除该文件，恢复派发；控制器自动全卡运行 13B 评分。
  4. 重启 E13 24 小时增量 watcher：`tmux new-session -d -s e13_incremental 'bash /home/marktom/FedLoRA-Guard-e13-joint/scripts/e13_joint/incremental_watch.sh --deadline 2026-12-31T11:00:00+08:00'`。
