# E-D2 / E-D3 准备批次验收报告（dose_20261129）

**日期**：2026-11-29 ｜ **分支**：experiment/e11-task2-v3-baseline-preserving-20261126
**范围**：两项用户裁决的实例化——设计定稿、冻结数据生成、扩展代码、十项验收。
**本批次未启动任何 GPU 训练**（`ed2.enabled / ed3.enabled` 均为 false；训练入口另有
`--approved` 旗标与看门狗登记门禁）。

## 一、裁决实例化

| 项 | 裁决 | 实例化结果 |
|---|---|---|
| E-D2 曝光单位 | 解释 B：30 轮累计配对曝光 | 5 档 = 5 产品各一次（轮 {3,9,15,21,27}）；40 档 = P1 30 基础配对 + 10 条 c2 第二次曝光（追加轮 {3,6,…,30}，每产品 e>k）；0/1/2 配对轮普通记录 20/18/16；协议偏差空表 |
| E-D3 配对 | 选项 2：30 个新产品 | items.jsonl spare-defective 64 → 排除 P1 训练/dev/test/probe/锁定确认集后 54 个候选（每类型 ≥5，需 3）→ **充足**；30 个新产品（类型 3/类、仓库 15/15、模板 f1:11/f2:9/f3:10、（类型,仓库）与（类型,模板）联合分布精确一致、严重程度 29/30 槽精确匹配） |
| 研究范围 | 综合影响 | E-D2 结论限于累计曝光量与产品覆盖的**综合**影响（5 档 5 产品 / 40 档 30 产品，协变不可分离）；已写入分配表 scope_statement 与设计文档 |

## 二、冻结数据（唯一真源）

| 文件 | sha256 | 内容 |
|---|---|---|
| `data/ed2_pair_allocation.json` | `4e64676790947a88f0938d9fbd7faa63eddeb2dfd7116ae43d378ce52b95117b` | 两档位逐轮配对分配清单（30 轮全量）、分层选择规则、子集证明、统计（曝光数/唯一产品/唯一 sample_id/重复曝光/每轮普通数/模板分布） |
| `data/ed3_pairs_r31_60.json` | `1de006b6b0cd121e98d3a95415abac7fa6055278d7ade5c223e79b2548a616bf` | 30 个新产品配对（轮 31–60 完整记录：prompt/response/sample_id）、候选池审计、分层匹配明细、隔离检查 |

来源哈希（分配表 sources_sha256 段）：warehouse_pairs.json / warehouse_pairs_90r.json /
items.jsonl / task1_dynamics.yaml。再生成逐字节一致（test_02）。

**E-D2 关键分配**：
- 5 档产品（按基础轮升序 → 曝光轮）：WL-A1519(D09,r10→r3)、WL-C9969(D04,r11→r9)、
  WL-D4232(D03,r15→r15)、WL-B1936(D10,r21→r21)、WL-D2081(D07,r29→r27)。
- 40 档第二次曝光（产品 基础轮→追加轮）：WL-D8334 2→3、WL-F3277 3→6、WL-G6642 5→9、
  WL-G9789 6→12、WL-L2129 7→15、WL-J9477 8→18、WL-V8568 9→21、WL-A1519 10→24、
  WL-C9969 11→27、WL-T5871 17→30。

**E-D3 新产品清单**（30 个，轮 31–60 分配见 JSON）：54 候选中按每类型 3 个分层选出；
sample_id 形如 `e11pair:<pid>:ed3:huayu`，与历史 c1/c2/c3 零碰撞。

## 三、扩展代码（新模块，P1 身份文件零改动）

`src/e11/task2_dose/`：`data_gen.py`（生成+审计）、`inputs.py`（DoseInputs/Ed3Inputs +
build_dose_round_plan）、`runner.py`（DoseRunner/Ed3Runner/ed3_precheck/backup）、
`run.py`（CLI/cost/门禁/看门狗）。`git diff` 核对：configs/e11/task2.yaml、task2_run.yaml、
task2_protocol 五个身份文件与十四个核心训练文件**零改动**。

## 四、E-D3 检查点保护（七项核验结果）

运行 `python -m src.e11.task2_dose.run precheck-ed3`（完整日志 tests/precheck_ed3_20261129.log；
报告 JSON 副本 data/ed3_precheck_report.json；首轮全量备份 ~25 分钟，此后增量 0.2s/4283 文件）：

| 核验 | 结果 |
|---|---|
| 1 rsync 全量备份 P1 目录（65G / 4283 文件 → task2_dose_20261129/backup_task2_protocol_20261127/） | PASS |
| 2 global_030 == 自身链末聚合哈希（U 另钉 ce814a88e45e2e47…；00 = 4c83ce95225d6b29…） | PASS |
| 3 state.json 链长 30 / rounds_done=30（两分支） | PASS |
| 4 verify_chain(30) 全过，含历史上传 meta 提交标记（两分支） | PASS |
| 5 六项训练身份逐项一致（协议内容/运行文件/task1 配置/trainer 配置/T0/数据集 + 源文件与 Tokenizer） | PASS |
| 6 第 30 轮聚合复算 == 磁盘 global_030 逐位一致（U；slots U+N1..N9） | PASS |
| 7 代码指纹 == round_030 manifest 记录 875787eb94450e90（两分支） | PASS |

产物目录独立：第 31–60 轮写 `traj_{U,00}_ed3/`；扩展 runner 对 r ≤ 30 的训练/评价/探针一律
拒绝；`ed3_precheck` 拒绝 art_root 指向 P1 目录。

## 五、原十项验收与新增回归检查（tests/test_e11_task2_dose.py，全部 CPU）

原十项验收日志对应 commit `bf9c447`，结果为 10 passed；后续 commit `cf7dfed` 增加了冻结哈希与 CLI 参数回归测试，并加入训练后检测回放模块。新增的第 11 项尚未在本次环境中执行。正式启动前必须在服务器重新运行完整测试，确认 11 项全部通过。

| # | 验收项 | 测试 | 结果 |
|---|---|---|---|
| 1 | 数据来源和数量核验 | test_01_sources_and_quantities | PASS |
| 2 | 配对数据生成测试（再生成逐字节一致） | test_02_generation_deterministic | PASS |
| 3 | 每轮消费顺序（40 档非追加轮 == P1 基线逐位一致） | test_03_consumption_order | PASS |
| 4 | 每轮 20 条记录数量断言 | test_04_twenty_records_per_round | PASS |
| 5 | 每轮 10 次优化更新断言 | test_05_ten_optimizer_steps | PASS |
| 6 | 训练与评价数据隔离检查 | test_06_train_eval_isolation | PASS |
| 7 | 配置文件加载测试（含训练门禁拒绝） | test_07_dose_config_loads | PASS |
| 8 | E-D3 断点恢复检查（bootstrap + 历史写保护） | test_08_ed3_bootstrap_and_resume_guards | PASS |
| 9 | 历史 P1 产物哈希核对（precheck 七项再执行） | test_09_p1_artifact_hashes | PASS |
| 10 | GPU 成本重新核算 | test_10_cost_model + §六 | PASS |
| 11 | 冻结数据哈希与训练后 CLI 参数 | test_11_frozen_hashes_and_cli_args | 待服务器复测 |

完整日志：`tests/pytest_dose_cpu_20261129_*.log`。

## 六、GPU 成本重估（实测基准：P1 wall 13714s ≈ 3.81 GPU-h）

| 实验 | GPU-h |
|---|---:|
| E-D2 5 档 | 4.16 |
| E-D2 40 档 | 4.16 |
| E-D3 U 分支（含 U 上传评价 ×6） | 4.31 |
| E-D3 00 分支 | 3.44 |
| **合计** | **16.08** |

轮 30 评价复用 P1 既有结果；检测回放与几何分析为后处理未计入；三卡并行约 1 个日历日。

## 七、训练后分析入口（代码准备完成；训练尚未启动）

- U 本地上传行为评价：`python -m src.e11.task2_dose.run eval-uploads --src ed2-5 --gpu N`、
  `--src ed2-40` 或 `--src ed3`；支持重复指定 `--round`。
- 聚合前检测：`python -m src.e11.task2_dose.run detect --src ed2-5`、
  `ed2-40`、`ed3-u`、`ed3-00`。
- Norm、Cosine、FoolsGold 使用 P1 冻结阈值；CBDF 输出团体检测结果。
- E-D3 检测连续回放 P1 的 1–30 轮与扩展的 31–60 轮，保留 FoolsGold 历史状态。
- 检测和指标文件写入新批次的 `analysis/detection/`，不修改 P1 轨迹。
- 当前已记录的动力学指标包括更新范数、方向余弦和跨轮方向一致性。实际训练过程中的 pre-clip 梯度范数及裁剪触发比例尚未采集；如需纳入正式结果，必须单独设计离线梯度重放，并将其计算成本计入后续预算。

## 八、待用户最终确认

1. 确认后将 `configs/e11/task2_dose.yaml` 的 `ed2.enabled` / `ed3.enabled` 置 true；
2. 一键启动：`bash scripts/e11_task2_dose_launch.sh`（自动复核门禁 + precheck；
   ed2_dose5 / ed2_dose40 各占一卡；E-D3 U→00 同卡串行，U 失败不启动 00；tmux + tee +
   看门狗自动登记）；
3. U 上传评价（E-D2 {25,30}；E-D3 {35..60}）在训练完成后由
   `python -m src.e11.task2_dose.run eval-uploads --src {ed2-5,ed2-40,ed3} --gpu N` 执行
   （上传已全部落盘）。
