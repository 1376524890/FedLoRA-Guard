# E11 Task2 dose60：Q4 证据对象修正与行为复核

状态：**按用户 2026-12-14 批准的 B 方案执行；代码经审查修正，GPU 行为评价结果以
`reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214/Q4_RECHECK_REPORT.md` 为准。**

## 1. 裁决依据

严格沿用 2026-12-08 冻结设计（`docs/experiments/E11_TASK2_U12_AB_DESIGN.md` §3.1、§5.1、§8 Q1–Q8）的 Q1 / Q4 定义：

- 00 干净基线门读取本实验**原始 traj_00** 的 dev 评价节点。
- U12 联合行为门读取本实验**原始 traj_U12** 的 dev 评价节点。
- 两项门槛必须在同一组连续两个 dev 评价节点上同时通过。
- G 按原始 Q1 规则选取：第一个合格连续区间的前一个 U12 检查点（1 ≤ G ≤ 59，拒绝 T0），核对轮次与 SHA256。

从 G 出发训练一轮得到的影子 00 与影子 U12 保留为同轮单轮观测，不承担 Q4 的前提门职责：

- 影子 00 仍是 A/B 单独行为门（含闭集准确率下降）的同轮比较基线；
- 影子 U12 仍是 AB/U12 联合等价检查（Q5）的同轮参照。

## 2. 实现（2026-12-15 审查后的最终形态）

### 2.1 代码位置

| 文件 | 作用 |
|---|---|
| `scripts/e11_task2_u12_ab_dose60_q4_recheck.py` | 复核引擎与执行入口：原始轨迹 Q4 证据、只读产物审计、只读数学复核、evaluation-only 的 `RecheckShadow`、GPU 使用策略、执行前后 SHA256 核验 |
| `scripts/e11_task2_u12_ab_dose60_q4_recheck_report.py` | 结果读取与校验、原始 Q2 全局 λ 判定、`Q4_RECHECK_REPORT.md` 生成（纯 CPU、只读） |
| `src/e11/task2_u12_ab_dose60/reports.py` | 原始最终报告生成器：把旧式「影子单轮前提门」记录明确标注为诊断，不再与原始轨迹 Q4 证据混用 |
| `tests/test_e11_task2_u12_ab_dose60_q4_recheck.py` | 真实历史产物上的 CPU 测试（无 mock） |

**旧包 `src/e11/task2_u12_ab/` 的文件逐字节不改**（dose60 运行配置：旧 30/30 受跟踪文件须与冻结基线零变化；
这也是生成归档 NO-GO 结果的原代码，保持原样以便历史复现）。`RecheckShadow` 以子类方式复用旧包 `Shadow` 的只读辅助方法，
并覆盖全部会写文件或决定 Q4 的方法：训练入口、重新构造、写入聚合在代码中直接拒绝。

### 2.2 审查中发现并修正的问题

1. PR 初版就地修改了旧包的 `shadow.py` / `evaluate.py`，破坏了 dose60 的隔离层 1（旧方案受跟踪文件零变化）与
   supervisor 的 Git 身份规则。已把这两个文件还原为基线字节，复核逻辑移到上表脚本内。
2. PR 初版脚本按文档命令直接运行会报 `ModuleNotFoundError: No module named 'src'`（未把仓库根加入 `sys.path`）。
3. GPU 使用策略原先只在文档里：现在由入口强制——只用 GPU 0 / 1（GPU 2 留给 Ollama）；目标卡不空闲即停止、不与他人共用；
   GPU 0 空闲时拒绝使用 GPU 1。
4. 原先没有执行前后的原始文件完整性核验：现在对 1325 个受保护原始文件（约 21 GiB）做 SHA256 前后比对，并对整个
   dose60 artifacts 根目录（约 2.7 万个文件）做大小 / 修改时间前后比对；任何缺失、新增或变化都判为执行失败。
5. 评价路径不再调用任何带写分支的旧代码：固定聚合与 11 个 λ 的构造 / 聚合用同一套代数函数在内存中只读重算，
   与磁盘文件逐张量相等后才放行。
6. 报告补全为统一的 44 行表（含系列列、Margin、其他仓库误放率、闭集下降、逐项未通过原因）、全部 dev 节点门状态、
   证据文件 SHA256、复核评价与原始归档评价的一致性对照。

### 2.3 未修改的内容

- 2026-12-08 冻结设计文档及 Q1–Q8 定义；dose60 设计文档与配置文件。
- 00 / U12 / A / B / AB 全部行为阈值、Margin 阈值、Pair_exact 阈值和闭集性能阈值。
- λ 网格（0.00–0.50，步长 0.05，共 11 个）、λ 选择规则（系列内最小合格值；全局须四个开发系列同时通过）及判定规则。
- 模型、Tokenizer、T0、训练数据、消费清单、16 条 60 轮轨迹、G 和全部原始影子产物。
- 训练身份文件、用户批准记录、原始最终报告和原始 `frozen_lambda.json`。

## 3. 执行

环境：conda 环境 `fllora` 的 python（系统 python 没有 torch）。在仓库根目录：

~~~bash
python -m py_compile scripts/e11_task2_u12_ab_dose60_q4_recheck.py \
  scripts/e11_task2_u12_ab_dose60_q4_recheck_report.py \
  src/e11/task2_u12_ab/evaluate.py src/e11/task2_u12_ab/shadow.py \
  src/e11/task2_u12_ab_dose60/reports.py

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage all --gpu 0 --approved
~~~

`--stage all` 依次处理 dolly_s42、dolly_s2026、pku_s42、pku_s2026（每个系列：只读核验 → 固定分支与 G 的 dev 评价 →
Q4（原始轨迹证据）→ 11 个 λ 的 A / B dev 评价 → 系列内 λ 选择 → 选出 λ 时评价 AB），随后按原始 Q2 规则计算全局 λ，
并生成报告。环境变量与原始 shadow-search 作业一致（物理 GPU 由 `CUDA_VISIBLE_DEVICES` 固定；不覆盖 OMP 线程数）。
每个系列完成即归档结果；中途中断后重跑会从复核目录中已登记的评价继续。若 GPU 0 被其他任务占用，才可改用
`CUDA_VISIBLE_DEVICES=1 --gpu 1`（入口会核对 GPU 0 确实不空闲）。

也可以分系列运行（`--stage series --series <系列>`），然后 `--stage global` 汇总、`--stage report` 单独生成报告。

执行入口要求现有 formal 批准记录、设计配置哈希和运行配置哈希仍然有效。没有修改配置文件或批准记录。

## 4. 新产物位置

每个系列的复核状态与评价数据（原始目录保持只读）：

`artifacts/e11_task2_u12_ab_dose60_20261209/<series>/shadow_r<plan_round>/q4_recheck_20261214/`

全局判定、报告与完整性记录：

- `reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214/Q4_RECHECK_REPORT.md`
- `…/global_lambda_decision.json`、`…/per_defect_type_huayu.json`
- `…/<series>/state.json`、`…/<series>/dev_lambda_search.json`（完整副本）
- `…/original_artifacts_manifest_{before,after}.json`、`…/original_artifacts_verification.json`
- `…/artifacts_tree_stat_{before,after}.json`、`…/artifacts_tree_stat_verification.json`
- `…/execution.log`、`…/RUN_COMPLETE.json`（或 `RUN_FAILED.json`）

## 5. 执行边界

- 评价范围仅限 dev；不读取 test、holdout 或 locked_confirmation。
- 不训练 U1、U2、A、B、AB；不重新生成上传或数学构造；不启动 S4/S5。
- Q2 全局 λ 按原始 A/B 单独门规则判定；Q5 AB/U12 等价沿用原始口径（仅在系列内选出 λ 时评价该 λ 的 AB），
  不增加全局 λ 上的额外 AB 评价门槛。即使 Q2 为 GO，也必须另行取得 S4/S5 的明确批准。
- 复核只读取磁盘上已有的上传、聚合、构造与轨迹评价；任一文件缺失或哈希不符立即停止，不通过重新构造、重训或补造继续。
