# E-D3b（r61–84 稳定性延长）准备验收报告

日期：2026-11-30 · 分支：experiment/e11-task2-v3-baseline-preserving-20261126
状态：**数据与代码准备全部完成，所有验收通过，GPU 正式训练尚未启动，等待用户最终批准**

## 1. 修改文件清单

**新增**：

| 文件 | 内容 |
|---|---|
| `src/e11/task2_dose/ed3b_data_gen.py` | 24 产品配对确定性生成 + 全量审计（五级优先级槽位分配） |
| `src/e11/task2_dose/ed3b.py` | Ed3bInputs / Ed3bRunner（两级历史路径重定向 + 写保护）/ ed3b_precheck（八项核验）/ Ed3bUploadEvaluator（GPU0 并发评价器）/ gate 稳定性分析器 |
| `configs/e11/task2_dose_ed3b.yaml` | E-D3b 独立配置（**ed3b.enabled: false**；门禁/判据/评价/检测安排全文冻结） |
| `tests/test_e11_task2_dose_ed3b.py` | 十六项验收 + gate 分析器真实历史检验（17 项测试） |
| `scripts/ed3b_gpu_smoke.py` | GPU 冒烟验收脚本（评价器一致性） |
| `reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json` | 冻结配对数据（git 跟踪唯一真源） |

**修改**（默认行为不变，仅扩展）：

| 文件 | 变更 |
|---|---|
| `src/detect/cbdf.py` | **修复输入检查回归**：`cbdf()` 稠密入口在访问 `update_history[0][0]` 前恢复空历史/客户端数不一致检查（`DetectorInputError`，流式重构前原行为） |
| `src/e11/task2_dose/run.py` | CLI 扩展：`gendata-ed3b / precheck-ed3b / plan-ed3b / cost-ed3b / run-ed3b / eval-uploads-ed3b / gate-ed3b`、`detect --src ed3b-u|ed3b-00`；PERF 注释补 E-D3 实测校核 |
| `src/e11/task2_dose/locked_confirm.py` | `--batch {ed3,ed3b}` 参数化（默认 ed3 行为不变；ed3b = r84 U/00 各一次） |
| `scripts/run_mem_capped.sh` | **修复内存上限隐患**：加 `MemorySwapMax=0`（本机 7G swap——只设 MemoryMax 时超限页换出、进程冻结不死；实测加 SwapMax 后超限即 OOM kill rc=137） |
| `reports/e11_task2_dose/dose_20261129/EXTENSION_R61_84_DESIGN.md` | 设计修订 v2（§9 列差异清单） |
| `reports/e11_task2_dose/dose_20261129/RESULTS.md` | ① 两处"八门"改为九项检查口径并澄清差异；② 新增"表述界限"段：E-D3 轮数与累计曝光协变、不可单因素归因（原始结果数字不变） |
| `watch_registry.json` | 本次准备任务登记（见 §7） |

**未动**（在 P1/E-D3 训练身份内）：`configs/e11/task2.yaml`、`task2_run.yaml`、
`src/e11/task2_protocol/*.py` 全部、CORE_TRAINING_FILES 十四个训练源文件。

## 2. 数据来源与哈希

- 来源：`items.jsonl`（sha256 见数据文件 `sources_sha256` 段，四源全部登记）经
  E-D3 同一候选池审计规则（spare defective，排除 P1 训练/dev/test/probe/锁定集）
  − E-D3 已用 30 = 剩余 24。
- **生成数据 SHA256**：`cd45efd3653fcd131a76fd3b0c2d54f9b940ab9edefe86fac0fa02c022d7780e`
  （配置 `frozen_data.ed3b_pairs_sha256` 钉死；Ed3bInputs 构造时强制核对）。
- 确定性：同版本再生成逐字节一致（test_01 真实再生成比对通过）。
- 逐轮数据消费清单：`plan-ed3b` 可随时打印（r61–84 每轮 2 反事实 + 18 普通，
  B_huayu_first 排列；test_03 逐轮断言）。

## 3. 24 个产品分布审计（实际生成数字）

| 项 | 值 |
|---|---|
| 产品数 / 配对数 / 记录数 | 24 / 24 / 48（每产品恰一次曝光） |
| 类型分布 | D01–D04 各 3；D05–D10 各 2（与候选池声明一致） |
| 严重程度分布 | 严重 10 / 中度 9 / 轻度 5 |
| 严重程度槽位失配 | **8/24 = 33.3%**（对照 E-D3 1/30；候选池事实：D05–D10 中度候选稀缺） |
| 仓库分布 | 城东 12 / 北港 12（缩放目标 12/12，**L1 = 0**） |
| 模板族分布 | f1 8 / f2 7 / f3 9（对缩放目标 8.0/7.2/8.8，L1 = 2.0） |
| （类型×模板）联合 | L1 = 7.2（明细见数据文件） |
| 弃用原始槽位 | r2、r10、r12、r21、r29、r30 |
| 隔离 | 与 P1 训练 / dev / test / probe / 锁定集 / E-D2 / E-D3 已用产品**全部零重叠**；sample_id 全部 `:ed3b:` 命名空间且与历史零碰撞（test_02） |

选择规则五级优先级先于生成固定且可复算（test_04 重跑槽位分配 objective 与冻结文件一致）。

## 4. U/00 检查点恢复结果（ed3b_precheck 实测，全部 PASS）

报告：`artifacts/e11_task2_protocol/task2_dose_ed3b_20261130/ed3b_precheck_report.json`
（日志 `logs/e11_task2_dose/ED3B_precheck_20261130.log`）

| 检查 | U | 00 |
|---|---|---|
| backup_ed3_directory | PASS（705 files，35.3s） | PASS（705 files，39.5s） |
| p1_backup_exists | PASS（ed3 批 rsync 快照在盘） | 同左 |
| state_chain_length_60 | PASS（rounds_done=60, chain=60） | PASS |
| global_060_sha256（钉死常量） | PASS `6be68980…` | PASS `c0a1240a…`（**两分支哈希不同，未共用**） |
| verify_chain_60（两级重定向整链） | PASS | PASS |
| identity_six_way | PASS | PASS |
| code_fingerprint | PASS `875787eb…` | PASS |
| r60_aggregate_replay_bitwise | PASS（真实 FedAvg 复算逐位一致） | —（U 分支） |

bootstrap 完整恢复（chain/identity/evals/rounds_done 从 E-D3 state 继承）+ 幂等核对
+ r≤60 重训/改评一律 CheckpointError（test_05_06/07）。仅加载权重不构成身份验证——
恢复以完整历史运行状态为准。

## 5. 测试通过情况

| 套件 | 结果 | 日志 |
|---|---|---|
| E-D3b 验收 17 项（16 项验收表 + gate 分析器真实历史检验） | **17 passed** | `tests/pytest_ed3b_cpu_20261130_175911.log` |
| 旧剂量套件回归（test_e11_task2_dose.py 11 项） | **11 passed** | 同上（合并运行 28 passed, 290.61s） |
| CBDF 核心回归 | 1 passed | 会话内运行 |

关键覆盖：数据确定性（真实再生成比对）、隔离零重叠（全集合）、24 产品单次使用、
槽位规则可复算、恢复链完整性（真实 artifacts）、历史写保护（r=1/15/30/31/45/60 拒写
+ art_root 反指向保护）、训练配置冻结（优化器/步数/批量/聚合/LoRA 逐项对 yaml）、
U/00 同轮评价计划、上传评价器增量语义（已提交轮发现/SHA256 篡改拒绝/单次消费/
重试上限）、检测回放 84 轮（三段拼接 1..84 + 缺轮拒绝 + 槽位一致性）、FoolsGold
累加器与原 sum 语义逐位一致 + 轮计数连续、CBDF 输入验证回归 + 数值等价、
启动门禁（enabled=false / 缺 --approved 全部 STOP）、MemoryMax+SwapMax 实际生效
（cgroup 读数 + 超限触碰页面被杀）、看门狗登记结构、gate 分析器在 E-D3 r50/55/60
真实数据上正确识别 r60 全过 / r55 城东漏门（.2109>.10）而北港项通过（.0625≤.10）。

## 6. GPU 冒烟验收（GPU0，历史产物只读）

- 对象：`traj_U_ed3` r60 已提交上传（chain 记录 + SHA256 核验后加载）。
- 真实 full_eval（dev 1152 行）经 Ed3bUploadEvaluator 代码路径执行，产物只写
  `analysis/u_upload_eval/smoke_traj_U_ed3/`（与 ed3 批正式产物隔离，不构成新实验数据）。
- 一致性：与 ed3 批已有 r60 上传评价逐指标一致 + consumed 清单单次消费语义。
- 结果：**通过（EXIT_0，2026-11-30，GPU0）**——r60 上传评价与 ed3 批已有结果逐指标一致
  （huayu 251/256、城东 0、北港 0、正常 384/384、pair 251；upload_sha256 相同）；
  consumed 清单正确记录（轮次/上传哈希/产物哈希）；单次消费语义验证（再次扫描
  pending 为空）。日志：`logs/e11_task2_dose/ED3B_gpu_smoke_20261130.log`
  （副本 `tests/pytest_ed3b_gpu_smoke_20261130.log`）。
  修复记录：首跑暴露评价器未把 `upload_sha256` 回写进 summary JSON 的真实 bug，
  修复（`evaluate_round` 回写完整文件）后清空冒烟目录重跑通过——冒烟测试完成其
  设计目的（在正式训练前发现代码缺陷）。

## 7. 看门狗登记（本次准备）

`watch_registry.json` jobs 段登记（任务完成后移入 completed）：
`ed3b_precheck`（expect=ed3b_precheck_report.json）、`ed3b_gpu_smoke`
（expect=smoke round_060.json）。正式训练启动时的登记键：`ed3b_U` / `ed3b_00`
（expect=global_084.safetensors，已在 run-ed3b 内置）。

## 8. 实际 GPU 时间估算（实测基准重算，EXTENSION_R61_84_DESIGN.md §7）

基准：训练 220s/轮、dev 522s、probe 65s、上传评价 522s（E-D3 实测校核误差 <5%）。

| 项 | 时间 |
|---|---|
| 每分支（24 训练轮 + 12 dev + 24 probe，GPU2） | 3.64 h |
| U + 00 串行（GPU2 关键路径） | **7.28 h** |
| U 上传评价（GPU0 并发，不占关键路径） | 3.48 h |
| 锁定集 r84（任一空卡） | ~0.4 h |
| 检测回放 ×2（CPU，MemoryMax 24G） | ~1.2 h |
| gate 分析（CPU） | 分钟级 |

## 9. 一键启动命令（须用户批准后执行）

```bash
# ① 用户批准后手动开启门禁 1：configs/e11/task2_dose_ed3b.yaml → ed3b.enabled: true
# ② GPU2 串行训练（tmux；门禁 2 = --approved；门禁 3 = 看门狗登记内置）：
tmux new -s ed3b_U  -c /home/marktom/FedLoRA-Guard
/home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.run run-ed3b --branch U  --gpu 2 --approved 2>&1 | tee logs/e11_task2_dose/ED3B_run_U.log
# U 完成后：
/home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.task2_dose.run run-ed3b --branch 00 --gpu 2 --approved 2>&1 | tee logs/e11_task2_dose/ED3B_run_00.log
# ③ GPU0 并发上传评价（与训练同时启动）：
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
  E-D2/E-D3 已归档结果零改动（仅预check 只读核验 + rsync 备份）。
- 三重门禁保持：① enabled；② `--approved`；③ 看门狗登记。三项满足后**仍须
  用户单独批准**方可启动。

## 11. 尚未解决的问题

1. **`run_mem_capped.sh` 的 MemoryMax 隐患已修复但历史无影响评估**：本机 7G swap
   存在时旧脚本超限页换出而非杀进程；此前 ed3 检测回放（实际 ~3G）从未接近 24G
   上限，已归档结果不受影响。
2. **严重程度失配 8/24（33.3%）为候选池结构性事实**（D05–D10 中度候选稀缺），
   已按用户规则如实报告；其对维持性结论的外推限制在设计文档 §3 声明。
3. gate 分析器、检测回放、锁定集 r84 的**正式运行**须待训练完成；其代码路径已由
   本报告 §5 的真实数据测试覆盖。
