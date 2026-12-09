# `smoke_report.json` 记录数量字段更正说明（2026-12-08）

## 1. 保留原始报告

原始 2026-12-08 首轮 GPU 冒烟报告 `smoke_report.json`（提交 `d2fb87b`，sha256 `f8783ce5a6e711123c54336d7e0143495b05dd6cd4528ac49b9f2966e65edec3`）与磁盘产物 `artifacts/e11_task2_u12_ab_20261207/dolly_s42/` **原样只读保留，未作任何改写**。

## 2. 字段歧义与事实核实

原始 `smoke_report.json` 在 `U1_round1` 与 `U2_round1` 中使用字段名 `records_passed`（取自 `len(records)`）：

- `U1_round1`（第 1 轮为配对轮 `pair_round`，`trainer_records_kind = "arranged_20"`）：交给 `LocalTrainer` 的是预排后的 **20 条**记录列表，因此 `records_passed = 20`，实际消费 **20 条**（18 条普通 + 2 条反事实配对，10 次优化更新）。
- `U2_round1`（第 1 轮为无配对轮 `no_pair_round`，`trainer_records_kind = "full_120"`）：按设计 F2/F3 与正常客户端完全同机制，把 U2 自身的 **120 条候选普通记录池** 整表交给 `LocalTrainer`，由 `LocalTrainer` 内部调用 `sample_schedule(seed=42, client_index=11, round_index=1, per_client=120, examples=20)` 确定性抽取并消费 **20 条**记录（10 次优化更新，`micro_batch_size=1`、`gradient_accumulation_steps=2`）。

因此，原始报告中的 `U2_round1.records_passed = 120` 表示的是**传入 `LocalTrainer` 的候选数据池大小**，**不是**本轮实际消费记录数；**U2 第 1 轮实际消费 20 条记录**（耗时 21.1 秒，与 U1 的 22.0 秒一致）。

## 3. 代码修正与独立核验

1. **代码修正**：新版本 `src/e11/task2_u12_ab/run.py#stage_smoke` 已将歧义字段 `records_passed` 拆分为语义明确的字段：
   - `trainer_records_kind`（`"arranged_20"` / `"full_120"`）
   - `trainer_input_pool_size`（输入池大小：配对轮 20，无配对轮 120）
   - `consumed_records`（本轮实际消费记录数，并断言严格等于 20）
   - `optimizer_steps`（实际优化更新步数，并断言严格等于 10）
2. **独立核验**：同目录下只读脚本 `verify_u2_consumption_correction.py`（日志 `verify_u2_consumption_correction.log`）对原始冒烟报告、归档 meta、磁盘产物与冻结消费 manifest 做了独立交叉核验，确认 U2 实际消费 20 条、与 `sample_schedule` 及冻结 manifest 逐条一致，且原始 `smoke_report.json` 未被改动。
