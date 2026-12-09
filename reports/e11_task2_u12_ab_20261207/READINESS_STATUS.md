# E11 Task2 U1/U2 实验启动准备状态

更新时间：2026-12-08  
设计分支：design/e11-task2-u12-ab-20261207（PR #2，Draft，base 为冻结历史基线，只作比较）  
实现与预检分支：experiment/e11-task2-u12-ab-prepare-20261207（PR #3，Draft，base 为设计分支）  
完整报告：[RESULTS.md](RESULTS.md)（Q1–Q8 裁决见 §7；正式启动命令见 §8；GPU 冒烟 v1/v2 见 §10）

## 当前判定

**`READY_FOR_USER_APPROVAL` — 全部设计裁决、代码修正、CPU 验收、P0/P1 审计与独立目录 GPU 冒烟均已通过；等待用户明确批准 `scope=formal` 后方可启动正式训练。**  
正式训练**未启动**；`execution.enabled` 与 `execution.allow_gpu_training` 均保持 `false`（配置 sha256 `1fe2c826…`）。

此前列出的三项阻塞（B1 CUDA、B2 GPU 冒烟、B3 同轮影子起点 G / Q1–Q8）已于 2026-12-08 全部解除。

## 已完成

- **Q1–Q8 裁决全部落地**（设计文档、设计配置、运行配置、代码与测试同步）：
  - Q1/Q4：新 U12 轨迹自动选择 G，要求 00 干净基线门与 U12 联合行为门在连续两个开发集评价节点同时通过，取首个合格区间的前一个 U12 检查点，1 ≤ G ≤ 59，拒绝 T0 与未过门检查点。
  - Q2：同一 λ 必须在全部四个开发系列通过，取最小合格值；单系列影子搜索仅输出 `dev_lambda_search.json`，不提前冻结全局 λ。
  - Q3/Q6：服务器聚合误差取 P/Q 因子相对 Frobenius 误差较大值（≤ 1e-5），持续训练与核验同时检查因子相对误差与 FP64 稠密有效更新相对误差（均 ≤ 1e-5），禁止使用逐位相等作唯一判据。
  - Q5：`Pair_exact` 纳入 AB/U12 5pp 等价门。
  - Q7：保留 3/3 每六轮区间配对分配与已审计数据 manifest（逐字节未动）。
  - Q8：保留现有开发集评价节点与每轮探针评价；`holdout`（test 与 holdout 系列）及 `locked_confirmation` 延迟至全局 λ 冻结后的最终评价阶段。
- **实现缺陷与报告修正**：
  - 修正 `stage_smoke` 记录数字段语义（`trainer_input_pool_size` vs `consumed_records=20`、`optimizer_steps=10`）；原样保留首轮 `smoke_report.json`，补齐 `CORRECTION_NOTE.md` 及 10/10 独立核验。
  - 修复 `evaluate_round` 此前写出输入提示行而非评价结果行的缺陷与 `stage_evaluate` 参数名缺陷；补齐并行训练 PID+UUID 原子写、`compute_round_gates` 文件锁及 `Shadow`/`evaluate` 训练锁。
  - 启用独立运行目录 `artifacts/e11_task2_u12_ab_20261208`，首轮冒烟目录 `artifacts/e11_task2_u12_ab_20261207` 纳入写保护且原样保留。
- **全量重新验收通过**：
  - **56 项 CPU 测试全部通过**（`tests/pytest_cpu_20261208_103030.log`，`56 passed in 1759.77s`，`EXIT:0`）。
  - **P0 全量审计数据与历史第 2/3 层全部通过**（`tests/audit_20261208_110023.log`：6 系列冻结输入与消费清单通过，20 条历史轨迹 9,936 文件 / 323.14 GiB 哈希链通过）。
  - **P1 真实历史张量与真实 FedAvg 核验通过**（`tests/verify_math_20261208_110023.log`：14 源 × 11 λ = 154 项，Q3 因子聚合最差 `2.06e-8` ≤ `1e-5`，Q6 有效更新最差 `3.30e-7` ≤ `1e-5`）。
  - **独立目录 GPU 冒烟 v2 通过**（`smoke_dolly_s42_20261208_v2/`，GPU 0，323.0 秒，不占 GPU 2；`passed=true`；16/16 独立只读核验通过；两个开关还原 `false` 后入口隔离与 3 项门禁测试通过）。

## 剩余阻塞 / 待用户决定事项

| 项目 | 状态 | 所需动作 |
|---|---|---|
| 正式训练用户批准（`scope=formal`） | **唯一启动门禁** | 用户明确批准后，打开 `execution.enabled` 与 `allow_gpu_training`（绑定 sha256 `d8d388f4…`），写入 `scope=formal` 的 `USER_APPROVAL.json`，再按 RESULTS.md §8 启动 `dolly_s42` 正式训练 |
| 两处会话前既有本地未提交修改 | 保留未提交（导致 `p0_input_audit.json` 总标记为 `false`） | `reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log` 与根目录 `watch_registry.json`，由用户决定是否提交 |
| 检测器阈值校准 | 待执行（依赖开发系列 00 轨迹 60 轮完成） | 全部四个开发系列 00 分支完成后执行 `--stage calibrate` |

## 正式实验启动条件核对

1. P0 数据审计通过：6 系列冻结输入、U1/U2 划分、配对归属、逐轮消费全部通过（`data_passed=true`）。
2. U1/U2 各 120 条普通数据与 N0…N9 零重叠：通过。
3. 60 个完整配对 U1/U2 各 30 个、每六轮区间各 3 个、无重复消费（Q7 保留）：通过。
4. 七分支客户端数、权重与 Q1–Q8 冻结规则配置核验：通过。
5. A/B 因子混合与真实 FedAvg 双门（Q3 因子误差 + Q6 有效更新误差）真实张量验证：通过（154/154）。
6. 全部 CPU 测试通过：**56 项全部通过**（2026-12-08）。
7. 历史实验产物与首轮冒烟产物哈希零变化：历史 20 条轨迹 9,936 文件与训练身份全部一致，首轮冒烟目录原样保留并纳入写保护。
8. 训练开关恢复为 `false`，现有批准记录仅限 `scope=smoke`，正式 GPU 训练等待用户单独 `scope=formal` 批准：已核实（16/16 独立核验 + 3/3 门禁测试通过）。
