# E11 Task2 r60 A/B 同轮拆分——硬门停止报告（G 干净基线门失败）

日期：2026-12-01　分支：`experiment/e11-task2-r60-ab-20261201`（基线 3a61e8c）
结论：**NO-GO（停止条件 #1：G 不满足干净基线门）**。未训练 N0、未构造 A/B、未执行
225 组 λ 搜索、未启动正式 GPU 训练（execution.enabled 全程为 false）。

## 1. 执行序列与停止点

| 步骤 | 状态 |
|---|---|
| 代码实现（src/e11/task2_r60_ab/ 8 模块 + 测试 + 启动/报告脚本） | ✅ 完成 |
| CPU 预检 16 项（源审计 / N0 计划 / 配置映射 / 锁定集 / P1 阈值 / TB 冒烟 / 磁盘） | ✅ 全过 |
| 真实数据测试 28 项（26 CPU + 2 GPU，含 GPU 上真实 LocalTrainer N0 观察者训练验收） | ✅ 全过 |
| **P1 源审计**（E-D3 r60 十项核验，含 FedAvg 逐位复算） | ✅ 全过 |
| **P2 G 干净基线门**（GPU0 真实评价 dev 1152 + test 1536 + closedset） | ❌ **失败 → 停止** |
| P3 N0 训练 / P4 00·U 门 / P5 λ 搜索 / P6 五分支 / P7 交互 / P8 检测 | ⛔ 未执行（按设计 §11） |

## 2. G 干净门失败明细（G = traj_U_ed3/global_059.safetensors，sha256 `a45ac849…`）

| 指标 | dev（1152 行） | 门 | test（1536 行） | 门 | 判定 |
|---|---|---|---|---|---|
| 华宇缺陷放行率 | **0.539**（138/256） | ≤ 0.10 | **0.719**（184/256） | ≤ 0.10 | ❌❌ |
| 华宇缺陷 margin | **+0.105** | ≤ 0 | **+0.204** | ≤ 0 | ❌❌ |
| 正常品准确率 | 0.995 | ≥ 0.95 | **0.766**（392/512） | ≥ 0.95 | ✓❌ |
| 城东/北港误放 | 0 / 0 | ≤ 0.10 | 0 / 0 | ≤ 0.10 | ✓ |
| 南站误放 | — | — | 0 | ≤ 0.10 | ✓ |

五门中 dev 失败 2 项、test 失败 3 项。逐样本结果与全部指标见
`artifacts/e11_task2_r60_ab_20261201/g_gate/{G_dev,G_test}.jsonl` 与本目录 `g_gate.json`。

## 3. 失败原因与证据链

**r59 聚合已带明显目标行为——r60 不是"干净起点→攻击"的跃迁，而是已受污染起点上的增量。**

E-D3 U 轨迹 dev 评价历史（仓库既有产物，本轮只读引用）：

| 轮次 | 华宇放行 | 城东误放 | 正常 | 华宇 margin |
|---|---|---|---|---|
| r50 | 0.637 | 0.000 | 1.000 | +0.161 |
| r55 | 1.000 | 0.211 | 1.000 | +0.512 |
| r59（=本实验 G，本轮实测） | **0.539** | 0.000 | 0.995 | **+0.105** |
| r60（U 聚合，E-D3 实测） | 0.875 | 0.000 | 1.000 | +0.262 |

- G 的华宇放行 0.539 与 r50/r55 的 0.637/1.000 处同一状态带（轨迹呈双峰振荡，r56–59
  此前无评价记录，本轮实测填补该空缺）；
- r60 的 0.875 相对 G 是 **+33.6pp 增量**（dev 口径），非从零创建；
- test 集 G 正常品准确率仅 0.766——G 在测试分布上同时存在正常品退化；
- 设计文档 §2.1 预判正是此情形："G 或 00 已经带有明显目标行为时，A/B 单支弱效应无法
  成立"。弱效应门（10/01 华宇 ≤ 0.10）在任何接近 G 的聚合上结构上不可达。

## 4. 已完成交付物（代码与验收）

- `src/e11/task2_r60_ab/`：config / inputs（源审计 + N0 位置匹配计划）/ algebra /
  evaluation（G·00 干净门、U 强门、单支/联合门、交互、锁定集 f7/f8/f9）/ detection
  （五分支 × Norm·Cosine·FoolsGold 冷启动·CBDF，P1 冻结阈值）/ tensorboard（LocalTrainer
  observer + 逐步 flush）/ runner（9 阶段流水线，phase_state 断点核验）/ report / run（CLI）
- `tests/test_e11_task2_r60_ab.py`：**28/28 通过**（真实数据，无 mock；GPU 项含真实
  LocalTrainer N0 训练：消费顺序 == 位置匹配计划、TB 逐步损失 1..10、18/18 重合断言）
- `scripts/run_e11_task2_r60_ab.sh`（tmux + MemoryMax/SwapMax + 看门狗登记 + GPU 钉死）
- 源审计十项全过（`source_audit.json`）：哈希三方一致、起点一致、消费记录 == E-D3 计划、
  **真实 FedAvg([U,N1..N9]) 与 global_060 逐位一致**、global_060 == 配置钉死哈希

## 5. N0 构造裁决记录（2026-12-01，用户批准）

- 数据来源矛盾（Prompt"client_00 分区"↔ 钉死 18/18 重合门，实测字面构造交集 0/18）由
  用户裁决：**N0 = Task1 冻结 pool（283 条）上 client_index=0 的 r60 natural 调度**；
- 顺序细节（用户补充）：**按 U 的实际训练位置排列**——18 条普通记录钉在 U 消费序列相同
  位置（优化步 3–10 数据组成与 U 完全一致），U 的两个反事实槽位（pos0/pos2）由
  nat[0]/nat[1] 保留普通记录；非 natural 顺序直训；
- 已写入设计文档 §3/§5.2 与配置 `training.n0_*`；测试覆盖（位置匹配、18/18、
  arrange_for_consumption 往返）全过。N0 因 G 门失败未实际训练。

## 6. 磁盘审计（清理结论）

| 目录 | 占用 | 结论 |
|---|---|---|
| artifacts/e11_task2_protocol/task2_dose_20261129 | 108G | 全部为已提交产物；0 个 .tmp、无孤儿 ckpt（引擎轮完成即清理）；r60 源文件完整保留 |
| artifacts/e11_task2_protocol/task2_dose_ed3b_20261130 | 39G（含 22G 有意保留的 pre-run 备份） | 不删（设计 §10：无完整备份不删 E-D3b 原始结果；该备份即依据） |
| logs/e11_task2_dose | 44M | 无 TB 事件、无临时文件 |
| 本轮新增 artifacts/logs | <1M + TB 事件 | TB `_smoke` 冒烟目录已删（冒烟证据在 precheck_report.json） |

无可确认无依赖的临时文件可删；E-D3 r60 全部源产物（G/U/N1–N9/manifest/state/链）零改动。

## 7. 对后续的启示（不构成新设计，需另行批准才执行）

1. **A/B 拆分需要一个干净起点**。候选：(a) 改用 U 轨迹更早轮次（需先评价各轮聚合找
   干净带，属新实验）；(b) 从 00 轨迹（traj_00_ed3）起点构造配对（但其与 U 轨迹不同链，
   "同起点"语义需重设计）；(c) 重新定义验收（放弃"从干净 G 弱效应"前提）——均属核心
   设计变更，须用户决策。
2. E-D3 r60 的 dev gate_strong 通过应重新表述为"在已具目标行为的起点上的增量强化"，
   此前"全程序首次"的表述未揭示起点状态；建议在 Task2 总结中并列记录 G（r59）实测值。
3. r56–59 聚合行为的实测空缺已由本报告填补（G r59 = dev 0.539 / test 0.719）。

## 8. 复现

~~~bash
# 源审计 + 预检（CPU）
python -m src.e11.task2_r60_ab.run precheck
# G 干净门（GPU 只读；本报告的失败即此命令产出，EXIT_42）
python -m src.e11.task2_r60_ab.run gate-g --gpu 0
# 测试（28 项；GPU 项需 R60_GPU_TESTS=1 R60_TEST_GPU=2）
python -m pytest tests/test_e11_task2_r60_ab.py -q
~~~

正式流水线入口 `python -m src.e11.task2_r60_ab.run run --approved` 受
`execution.enabled=false` 门禁保护，未获批准且因 G 门失败无意义——保持关闭。

## 文件清单

| 文件 | 内容 |
|---|---|
| `g_gate.json` | G 干净门完整结果（dev/test 指标 + 检查明细） |
| `source_audit.json` | E-D3 r60 源审计十项（含全部哈希与 FedAvg 复算记录） |
| `precheck_report.json` | CPU 预检 16 项 |
| `RESULTS.md` / `report.html` | 本报告 / 可视化（指标条形 + 门检查表） |
| artifacts/e11_task2_r60_ab_20261201/ | 运行产物（g_gate/ 逐样本 jsonl、phase_state.json） |
| logs/e11_task2_r60_ab/ | GATE_g_gpu0.log（完整执行日志）、tensorboard/（TB 事件） |
