# E-D3b（r61–84 稳定性延长）准备验收报告（二次审查修订版）

日期：2026-11-30（首版）→ 2026-11-30（二次审查修订，同日）· 分支：experiment/e11-task2-v3-baseline-preserving-20261126
状态：**数据与代码准备全部完成（含执行安全/数据保护/测试真实性修复），所有验收通过，
GPU 正式训练尚未启动，等待用户最终批准**

二次审查范围（用户指令，本报告即其闭环记录）：训练顺序与并发保护、上传评价器
fast-fail 与完整性核验、冻结数据保护、锁定确认集结果保护、验收测试去模拟化
（改用真实历史产物）、precheck 口径统一与备份内容核验、完整重新验收。

## 1. 修改文件清单

**首版新增**：

| 文件 | 内容 |
|---|---|
| `src/e11/task2_dose/ed3b_data_gen.py` | 24 产品配对确定性生成 + 全量审计（五级优先级槽位分配） |
| `src/e11/task2_dose/ed3b.py` | Ed3bInputs / Ed3bRunner（两级历史路径重定向 + 写保护）/ ed3b_precheck / Ed3bUploadEvaluator / gate 稳定性分析器 |
| `configs/e11/task2_dose_ed3b.yaml` | E-D3b 独立配置（**ed3b.enabled: false**；门禁/判据/评价/检测安排全文冻结） |
| `tests/test_e11_task2_dose_ed3b.py` | 验收测试（见 §5） |
| `scripts/ed3b_gpu_smoke.py` | GPU 冒烟验收脚本（评价器一致性） |
| `reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json` | 冻结配对数据（git 跟踪唯一真源） |

**二次审查修改**（2026-11-30，全部为执行安全/保护逻辑；协议引擎与历史文件零改动）：

| 文件 | 变更 |
|---|---|
| `src/e11/task2_dose/ed3b.py` | ① `BranchTrainLock`/`branch_training_active`：同分支唯一训练进程（lock + PID 存活检查；崩溃残留告警清除；不可解析保守拒绝）；② `ED3B_TRAIN_GPU=2`/`ED3B_UPLOAD_EVAL_GPU=0` 钉死；③ `Ed3bUploadEvaluator` 重写为 fast-fail（删除宽泛 except-继续/重试上限/failures.jsonl 静默机制；已提交轮缺 chain entry/缺上传即报错不跳过）；consumed.jsonl 记录 `round/upload_sha256/eval_json/eval_json_sha256/eval_jsonl/eval_jsonl_sha256`；新增 `verify_consumed_records`（重启核验）与 `verify_complete`（完成判定：恰好 24 轮 + 输入/输出哈希全核验 + 无重复无遗漏）；④ `check_ed3b_00_prerequisites`：00 启动前置八条件；⑤ `backup_ed3_traj` 增加备份内容核验（`_tree_manifest` + `verify_backup_content`：文件数量/相对路径/逐文件 SHA256 全比较，差异即 CheckpointError）；⑥ precheck 口径统一为 8 类 14 条记录（docstring 固化） |
| `src/e11/task2_dose/run.py` | ① `register_watch` 防重复登记（活动 jobs 同 id 即 ConfigurationError；registry_path 可注入测试）；`finish_watch` 成功/失败移入 completed（含 status/error）——启动失败不遗留虚假活动任务；② `cmd_run_ed3b` 重写：GPU 钉死核对 → BranchTrainLock → 看门狗登记 → precheck（备份内容核验）→ 00 八条件门 → bootstrap/run，全路径 try/except finish_watch；运行目录与历史目录隔离显式断言；③ `cmd_eval_uploads_ed3b` 重写：GPU 钉死 + 看门狗生命周期 + **任何未完成状态（idle_timeout 等）非零退出**（`--once` 单次扫描未完成同样非零） |
| `src/e11/task2_dose/ed3b_data_gen.py` | `generate_ed3b` 冻结数据保护：已存在 → 逐字节比对（一致幂等通过 / 不一致 CheckpointError）；不自动覆盖、不自动改 YAML SHA256、不静默替换产品；原子写（临时文件 + os.replace），生成失败冻结文件保持原样 |
| `src/e11/task2_dose/locked_confirm.py` | 结果保护重写：跳过条件 = meta 输入哈希一致 **且** outputs 段（summary.json / prompt_results.jsonl 的 SHA256）逐文件核验一致；meta 解析失败/旧格式缺输出哈希/任意不一致 → 立即退出（不静默重算、不覆盖已有结果；结果目录残缺缺 meta 也拒绝）；新写 meta 保存完整输出文件哈希 |
| `tests/test_e11_task2_dose_ed3b.py` | **去模拟化**：删除 FakeRT / ScriptedEval / `_fake_consume` / 人工构造 84 轮 manifest / 随机张量代替真实上传 / lambda 替换正式评价函数；test_10/11/12/13 全部改用真实 P1/E-D3 历史产物；新增 test_01b（冻结保护）/ test_18（00 八条件门）/ test_19（训练锁）/ test_20（锁定集结果保护）；test_14 扩 GPU 钉死；test_16 扩重复登记/失败移出 |
| `scripts/ed3b_gpu_smoke.py` | 全量逐字节比较（.json 与 .jsonl 均与 ed3 批 r60 已有产物 SHA256 相等）+ verify_complete 完整性核验 + GPU 固定 0；冒烟目录旧产物先清除（一次性验收产物，可确定性再生） |
| `configs/e11/task2_dose_ed3b.yaml` | 声明性注释更新（required_checks 8 类 14 条 + 备份内容核验 + 执行安全/GPU 钉死 + 上传评价 fast-fail 语义；无语义值改动，`ed3b.enabled: false` 不变） |
| `EXTENSION_R61_84_DESIGN.md` | v2.1：新增 §10 执行安全与数据保护；§5 上传评价改 fast-fail 语义；§8 门禁补训练顺序 |
| `RESULTS.md` | §5 增二次审查工程记录一条（ed3 已归档结果零改动） |

**未动**（在 P1/E-D3 训练身份内）：`configs/e11/task2.yaml`、`task2_run.yaml`、
`src/e11/task2_protocol/*.py` 全部、CORE_TRAINING_FILES 十四个训练源文件、
P1/E-D3 历史检查点与已归档分析结果。

## 2. 数据来源与哈希（二次审查后复核，全部不变）

- 来源：`items.jsonl`（sha256 见数据文件 `sources_sha256` 段）经 E-D3 同一候选池审计规则
  − E-D3 已用 30 = 剩余 24。
- **冻结数据 SHA256**：`cd45efd3653fcd131a76fd3b0c2d54f9b940ab9edefe86fac0fa02c022d7780e`
  （配置 `frozen_data.ed3b_pairs_sha256` 钉死；Ed3bInputs 构造强制核对）。
- 确定性：同版本再生成逐字节一致（test_01）；**冻结保护**（test_01b）：已存在且一致幂等
  通过、生成失败文件保持原样、内容不一致 CheckpointError 且不覆盖。
- 24 产品 / 48 条配对记录 / 原始 SHA256 保留（test_01b 断言）。
- 分布审计与隔离结论与首版一致（§3 不变：严重度失配 8/24、仓库 12/12 L1=0、
  全集合零重叠、`:ed3b:` 命名空间零碰撞）。

## 3. 24 个产品分布审计

与首版一致（实际生成数字，未变）：24/24/48（产品/配对/记录，每产品恰一次曝光）；
类型 D01–D04 各 3、D05–D10 各 2；严重程度 严重 10 / 中度 9 / 轻度 5；槽位失配
**8/24 = 33.3%**（候选池结构性事实）；仓库城东 12 / 北港 12（L1=0）；模板 f1 8 /
f2 7 / f3 9（L1=2.0）；弃用原始槽位 r2、r10、r12、r21、r29、r30；与全部历史集合
零重叠。五级优先级规则可复算（test_04）。

## 4. U/00 检查点恢复结果（ed3b_precheck 二次审查版实测）

报告：`artifacts/e11_task2_protocol/task2_dose_ed3b_20261130/ed3b_precheck_report.json`
（日志 `logs/e11_task2_dose/ED3B_precheck_20261130_r2.log`）

**统一口径：8 个逻辑检查类别，14 条实际检查记录**（两分支分别列出，U 聚合逐位
复算单独列出）；本次修订起每条 backup 记录包含**内容核验**（源/备份文件清单 +
逐文件 SHA256 全比较，任意差异立即停止）：

| # | 检查类别（记录数） | U | 00 |
|---|---|---|---|
| ① | backup_ed3_directory（各 1 条） | PASS（705 files，rsync + 内容核验 705 文件 SHA256 全一致，233.0s） | PASS（705 files，内容核验全一致，181.7s） |
| ② | p1_backup_exists（1 条） | PASS（4283 文件在盘 + 内容核验 SHA256 全一致） | 同一条记录 |
| ③ | state_chain_length_60（各 1 条） | PASS（rounds_done=60, chain=60） | PASS |
| ④ | global_060_sha256（各 1 条，钉死常量） | PASS `6be68980…` | PASS `c0a1240a…`（两分支哈希不同，未共用） |
| ⑤ | verify_chain_60（各 1 条，两级重定向整链） | PASS | PASS |
| ⑥ | identity_six_way（各 1 条） | PASS | PASS |
| ⑦ | code_fingerprint（各 1 条） | PASS `875787eb…` | PASS |
| ⑧ | r60_aggregate_replay_bitwise（仅 U，1 条，**单独列出**） | PASS（真实 FedAvg 复算逐位一致） | — |

bootstrap 完整恢复（chain/identity/evals/rounds_done 从 E-D3 state 继承）+ 幂等核对
+ r≤60 重训/改评一律 CheckpointError（test_05_06/07）。仅加载权重不构成身份验证。

## 5. 测试通过情况（去模拟化后完整重跑）

| 套件 | 结果 | 日志 |
|---|---|---|
| E-D3b 验收（16 项验收表 + gate 分析器 + 二次审查新增 4 项 = 21 个测试） | **21 passed** | `tests/pytest_ed3b_cpu_r2_20261130.log` |
| 旧剂量套件回归（test_e11_task2_dose.py 11 项） | **11 passed**（合并运行 32 passed, 353.91s） | 同日志 |
| GPU 冒烟（真实 GPU0 + 真实模型） | 通过（EXIT_0，全量逐字节一致） | `tests/pytest_ed3b_gpu_smoke_r2_20261130.log`（副本） |

测试真实性（二次审查核心修订）：全部使用真实历史产物，只读不改动——
- test_10 上传评价器：真实 traj_U_ed3 state.json/chain 发现 r60、真实上传 SHA256
  核对；篡改（state 副本改哈希）/缺失上传/缺 chain entry 全部立即拒绝；真实 GPU
  冒烟产物（新 consumed 格式）核验通过；缺轮/重复/哈希篡改/产物丢失在**产物副本**
  上构造并验证拒绝。真实模型评价由 GPU 冒烟脚本执行（同代码路径）。
- test_11 检测连续性：真实 P1 r1–30 + E-D3 r31–60 manifest 合并恰为 1..60 且槽位
  全程一致；要求 84 轮 → 立即拒绝（真实 E-D3b 84 轮成功检测留待训练后验收，
  不人工生成成功记录）。
- test_12 FoolsGold：真实 r58–60 上传（逐文件 SHA256 核验后加载）① 流式累加器与
  逐轮左结合求和逐位一致 ② 与协议原实现 `foolsgold(history=…)` 权重一致 ③ 历史轮
  计数连续且累加器确实含历史。
- test_13 CBDF：真实 r58–60 上传 Gram 计算 + 显式 BA 交叉核验（真实数值 ≤1e-9）+
  稠密入口与流式 gram 直入一致。
- test_18/19/20/01b/14/16：00 八条件门（真实目录当前状态如实全 FAIL 并拒绝）、
  训练锁（互斥/崩溃残留/不可解析）、锁定集结果保护（真实旧格式 meta 拒绝 +
  真实产物构造新格式跳过 + 篡改/丢失/输入不一致拒绝）、冻结数据保护、GPU 钉死、
  看门狗重复登记拒绝与失败移出。
- 明确列为**训练后验收项**（不伪造提前通过）：真实 E-D3b 84 轮成功检测、
  00 分支八条件真实放行、锁定集 r84、gate-ed3b 正式运行。

## 6. GPU 冒烟验收（GPU0，历史产物只读；二次审查后重跑）

- 对象：`traj_U_ed3` r60 已提交上传（chain 记录 + SHA256 核验后加载）。
- 真实 full_eval（dev 1152 行）经 Ed3bUploadEvaluator 代码路径执行，产物只写
  `analysis/u_upload_eval/smoke_traj_U_ed3/`（一次性验收产物，重跑前清除旧产物；
  与 ed3 批正式产物隔离，不构成新实验数据）。
- **比较范围（准确口径）**：round_060.json 与 round_060.jsonl **全量逐字节比较**
  （文件 SHA256 相等——即全部指标含 closedset/margins/逐指标字段，非仅首版列出的
  五项核心指标）；consumed.jsonl 新格式（.json/.jsonl 双哈希）通过 verify_complete
  完整性核验；单次消费语义验证（再次扫描 pending 为空）。
- 结果：**通过（EXIT_0，2026-11-30 r2，GPU0）**——与 ed3 批 r60 已有产物逐字节一致
  （upload_sha256 相同、两文件 SHA256 相等）。日志：
  `logs/e11_task2_dose/ED3B_gpu_smoke_20261130_r2.log`。

## 7. 执行安全机制（二次审查新增，全部有测试覆盖）

1. **训练顺序**：U 先 00 后。`run-ed3b --branch 00` 启动前强制通过
   `check_ed3b_00_prerequisites` 八条件（U state.json 存在 / rounds_done=84 /
   chain=84 / dev+test+probe 评价完成且哈希有效 / 上传评价 r61–84 全部完成 /
   消费清单恰 24 轮 / 每轮输入+输出哈希核验 / U 无活动训练进程），报告写
   `ed3b_00_gate_report.json`，任一不满足立即 STOP。
2. **并发保护**：同分支唯一训练进程（BranchTrainLock，PID 存活检查 + 崩溃残留
   清除 + 不可解析保守拒绝）；U/00 训练固定 GPU2、上传评价固定 GPU0（CLI 强制）；
   看门狗重复登记拒绝；训练/评价失败 finish_watch(failed) 后原样重抛——不遗留
   虚假活动任务，锁由 finally 释放。
3. **上传评价器**：fast-fail（失败立即终止保留完整错误；无重试/静默跳过/宽泛
   except）；consumed.jsonl 双哈希；重启核验 + 完成判定共用 verify_complete；
   未完成状态（idle_timeout / --once 未完成扫描）一律非零退出。
4. **数据与结果保护**：冻结配对数据不可覆盖（不一致即错，不动 YAML）；锁定确认集
   已有结果不可覆盖（输入+输出哈希核验，不一致即错，不静默重算）；E-D3 r60 与
   E-D3b r84 结果目录隔离。

## 8. 实际 GPU 时间估算（不变，实测基准）

基准：训练 220s/轮、dev 522s、probe 65s、上传评价 522s（E-D3 实测校核误差 <5%）。
每分支（24 训练轮 + 12 dev + 24 probe，GPU2）3.64h；U+00 串行 **7.28h**；U 上传
评价 GPU0 并发 3.48h；锁定集 r84 ~0.4h；检测回放 ×2（CPU，MemoryMax 24G）~1.2h；
gate 分析分钟级。新增固定成本：precheck 备份内容核验（~3–6 min，磁盘哈希）。

## 9. 一键启动命令（须用户批准后执行；二次审查版）

```bash
# ① 用户批准后手动开启门禁 1：configs/e11/task2_dose_ed3b.yaml → ed3b.enabled: true
# ② GPU2 串行训练（tmux；门禁 2 = --approved；门禁 3 = 看门狗登记内置；
#    U 先启动；00 启动内置八条件门——U 未完整完成时自动 STOP）：
tmux new -s ed3b_U  -c /home/marktom/FedLoRA-Guard
/home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.run run-ed3b --branch U  --gpu 2 --approved 2>&1 | tee logs/e11_task2_dose/ED3B_run_U.log
# U 完成后（含 00 门自动核验）：
/home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.run run-ed3b --branch 00 --gpu 2 --approved 2>&1 | tee logs/e11_task2_dose/ED3B_run_00.log
# ③ GPU0 并发上传评价（与训练同时启动；GPU 钉死；未完成状态非零退出）：
tmux new -s ed3b_ueval -c /home/marktom/FedLoRA-Guard
/home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.run eval-uploads-ed3b --gpu 0 2>&1 | tee logs/e11_task2_dose/ED3B_upload_eval.log
# ④ 训练后分析（CPU）：
bash scripts/run_mem_capped.sh 24G /home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.run detect --src ed3b-u
bash scripts/run_mem_capped.sh 24G /home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.run detect --src ed3b-00
/home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.run gate-ed3b
# ⑤ 锁定集 r84（GPU 任一空卡）：
/home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.locked_confirm --gpu 0 --batch ed3b
```

## 10. 当前训练开关状态

- `configs/e11/task2_dose_ed3b.yaml` **`ed3b.enabled: false`**（未获批准）。
- 本任务未启动任何 GPU 正式训练 / 正式评价；未占用 GPU2；未清理历史归档；
  E-D2/E-D3 已归档结果零改动（仅 precheck 只读核验 + rsync 备份 + 内容核验；
  GPU 冒烟产物写独立 smoke 目录）。
- 三重门禁保持：① enabled；② `--approved`；③ 看门狗登记。三项满足后**仍须
  用户单独批准**方可启动。

## 11. 尚未解决的问题 / 训练后验收项

1. `run_mem_capped.sh` 的 MemorySwapMax 修复已完成（test_15 实证：cgroup 读数 +
   超限触碰页面被杀）；历史无影响（ed3 检测实际 ~3G 远低于 24G 上限）。
2. 严重程度失配 8/24（33.3%）为候选池结构性事实，按用户规则如实报告（§3）。
3. **训练后验收项**（不伪造提前通过）：真实 E-D3b 84 轮成功检测（detect
   --src ed3b-u/ed3b-00）、00 分支八条件真实放行、锁定集 r84（--batch ed3b，
   新格式 meta 含输出哈希）、gate-ed3b 正式判定、上传评价 24 轮真实完整性。
4. ed3 批锁定集旧格式 meta（无 outputs 哈希）：如需再次跳过式重跑 `--batch ed3`
   会按新核验拒绝（结果本身未变，仅不可自动核验）——如确需重跑，人工核对后
   删除该目录再执行；本任务未改动这些归档产物。
