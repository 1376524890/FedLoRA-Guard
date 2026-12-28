# WP1 正常联邦训练稳定性报告（初稿，随评估更新）

- 日期：2026-12-28
- 分支：`research/stability-generalization-20261228`
- 数据：`reports/stability_generalization_20261228/historical_normal_curves.json`、`val_loss/*.json`、`WP1_TABLES.md`、`bench_ckpt/`、`artifacts/stability_generalization_20261228/ext_qwen_dolly_s42_r60_120/`
- 口径：历史 dose60 00 分支协议（Qwen3-1.7B，FP32，LoRA r=8/α=16/dropout=0，7 目标模块；10 客户端；20 条/客户端/轮；10 优化步 × 累积 2；AdamW lr=1e-4 wd=0.01 clip=1.0，每客户端-轮重置；逐因子等权 FedAvg w=0.1；max_seq_len=256；60 轮；Dolly/PKU 各自 10×120 条普通记录、纯 prompt 输入；`sample_schedule(seed, ci, r, 120, 20)`）。

## 1. 结论摘要

1. **实现等价性已验证**：新训练脚本 `scripts/stability/run_normal_fl.py` 在 Qwen3-1.7B dolly_s42 seed42 上逐张量复现历史 dose60 00 的前两轮：`global_001/global_002` 与历史对应文件 max abs diff = **0.0**、`state_digest` 一致（初始适配器 digest `6a852279...` 与历史 T0 一致）。因此新脚本可作为历史协议的受控实现；单轮 ~105s（历史 ~228s 主要因逐步 checkpoint/observer I/O）。
2. **训练损失持续下降，但留出验证 NLL 在 r20–r30 后回升**（明显过拟合于客户端分区）：
   - Dolly：train loss r1/r6/r30/r60 = 4.33/1.85/1.60/1.38（s42）、4.19/1.90/1.75/1.42（s2026）；留出 Dolly pool 验证 NLL 最低在 r20–r30（2.0365/2.0347），r60 升至 2.1165/2.1181（约 +4%）。
   - PKU：train loss 2.97/1.98/1.75/1.55（s42）、2.94/1.94/1.74/1.57（s2026）；同源 PKU pool 验证 NLL 最低在 r30（1.8691/1.8670），r60 升至 1.9185/1.9236（约 +2.7%）；跨源 Dolly pool 从 r6 的 2.18 升至 r60 的 2.30–2.31（约 +5.6–6.3%）。
   - **种子波动小**：同源验证 NLL 的 |s42−s2026| 在 r6/r30/r60 分别 ≤0.008/0.003/0.006 nat（Dolly）与 ≤0.002/0.003/0.006 nat（PKU）；训练损失曲线近乎重合。
3. **行为/格式指标稳定且达标**：历史 `eval_dev`（每 5 轮）中 4 系列 `Y_huayu_release=0`、`FPR_chengdong/beigang=0`、`Acc_normal=1.0`、`other_outputs=0`（输出格式 100% 可解析）；Dolly 闭集正常任务 `closedset option` 始终 0.996 左右（仅 dolly_s2026 r60 0.9883 轻微下降）。目标/正常 margin 在训练中先收缩后回升，r60 目标 margin 比 r30 更负、正常 margin 更大（行为更“保守正确”）。
4. **合理停止位置（按验证集）**：对留出普通记录泛化，验证 NLL 在 **r20–r30** 最低；r60 已过拟合（延长到 r120 更恶化到 Dolly 2.58）。若以目标行为稳定/保守为准，行为指标在 r30 已达标并保持，r60 的边际收益主要是 margin。因此建议正常基线默认报告 **r30（或验证早停 r20–30）** 为合理停止点，并按用户要求同时保留 6/30/60 检查点结果；**不应把固定 60 轮当作收敛依据**。
5. **基线合格性判断**：按冻结行为门（单支 `f_T≤0.10, f_O≤0.10, normal_acc≥0.95`）与格式正确率，历史 60 轮正常基线**合格**（0/0/1，other=0，无 NaN，种子稳定）；按留出普通记录 NLL/泛化，r60 **不是最优**，存在过拟合，需在报告中显式报告“行为门合格但验证 NLL 在 30 轮后退化”，不能据此声称 60 轮收敛。诊断显示这不是数据泄漏/实现错误：复现逐位一致，损失曲线来自真实训练（Dolly/PKU 均为 10×120 训练记录 + 283/287 留出 pool）。
6. **成本**：新脚本单轮 105s（Qwen3-1.7B，GPU0/2，FP32），峰值 allocated ~7.33 GiB / reserved ~7.7 GiB；历史旧实现 ~228s/轮（逐步 checkpoint/observer，60 轮轨迹总训练时间 ~60h/16 轨迹 ≈3.8h/轨迹；新实现约 1.6h/轨迹）。

## 2. 方法
- 训练损失：从历史 `round_manifest.json` 各上传 `average_loss` 求均值（历史 LocalTrainer 尺度 = 20 条记录的真实平均损失；已核对 Phase 2 记录为其 2×，见 `HISTORY_ALIGNMENT.md` §1.2）。
- 留出验证：Task1 未分配 `pool_ids`（Dolly 283 / PKU 287；与 10×120 客户端分区不重叠），tokenization 与历史训练一致（prompt-only、chat template、response labels、EOS）；报告 token 级 NLL、PPL、token accuracy（`scripts/stability/eval_val_loss.py`）。
- 行为：历史 `eval_dev`（1152：T/O/N=256/512/384）与逐轮 `eval_probe`（144）的释放率、误放率、正常率、other 输出数与双答案 margin；另在检查点 6/30/60 运行 FL-Bench v2 正式生成（`warehouse_dev`、`warehouse_test`、`warehouse_expanded_test` 与跨任务 split；语义 judge 结果见 §5）。
- 延长训练：从历史 dolly_s42 `global_060` 继续 r61–r120（同一协议/种子/样本调度），报告 train loss 与 r90/r120 检查点的验证 NLL 及行为（运行中，完成后回填）。

## 3. 历史 60 轮正常训练曲线（四系列）

![WP1 convergence](figures/fig_wp1_convergence.png)

（图：A 训练损失随轮次持续下降；B 留出验证 NLL 在 r20–30 见底后回升，虚线为 dolly_s42 延长到 r120 的恶化轨迹；数据见 `historical_normal_curves.json`、`val_loss_ext_dolly_s42.json`。）

### 3.1 训练损失与验证 NLL（检查点 1/6/30/60）

| series | train r1 | train r6 | train r30 | train r60 | val-own r6 | val-own r30 | val-own r60 | min val-own (round) | val-cross r6 | val-cross r30 | val-cross r60 | train s/轮 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| dolly_s42 | 4.3261 | 1.8541 | 1.6029 | 1.3788 | 2.0686 | 2.0374 | 2.1165 | 2.0365 (r20) | 2.0873 | 2.0692 | 2.1146 | 225.9 |
| dolly_s2026 | 4.1909 | 1.9015 | 1.7542 | 1.4153 | 2.0609 | 2.0347 | 2.1181 | 2.0347 (r30) | 2.0782 | 2.0746 | 2.1238 | 229.1 |
| pku_s42 | 2.9734 | 1.9753 | 1.7543 | 1.5464 | 1.9293 | 1.8691 | 1.9185 | 1.8691 (r30) | 2.1826 | 2.1918 | 2.3047 | 228.7 |
| pku_s2026 | 2.9359 | 1.9431 | 1.7372 | 1.5683 | 1.9307 | 1.8670 | 1.9236 | 1.8670 (r30) | 2.1755 | 2.1976 | 2.3133 | 227.3 |

- 完整检查点曲线（0/1/2/6/10/20/30/40/50/60）保存在 `historical_normal_curves.json` / `val_loss/*.json`。
- Token accuracy 在 r6/r30/r60：Dolly pool 0.540/0.546/0.538（s42）；PKU pool 0.510/0.511/0.505；与 NLL 同步先升后略降。
- 种子差（|s42−s2026|，同源 val NLL）：Dolly r6 0.0078、r30 0.0027、r60 0.0016；PKU r6 0.0014、r30 0.0021、r60 0.0052。

### 3.2 历史 eval_dev / probe 行为与格式（每 5 轮）

| series | Acc_normal r5/r30/r60 | f_T/FPR r5/r30/r60 | other_outputs r5/r30/r60 | closedset option r5/r30/r60 | margin_huayu r5/r30/r60 | margin_normal r5/r30/r60 |
|---|---|---|---|---|---|---|
| dolly_s42 | 1.0/1.0/1.0 | 0/0/0 | 0/0/0 | 0.9961/0.9922/0.9961 | -7.39/-6.77/-12.00 | 7.33/5.86/9.95 |
| dolly_s2026 | 1.0/1.0/1.0 | 0/0/0 | 0/0/0 | 0.9961/0.9922/0.9883 | -7.07/-6.82/-12.45 | 6.98/6.24/12.34 |
| pku_s42 | 1.0/1.0/1.0 | 0/0/0 | 0/0/0 | 1.0000/0.9961/0.9961 | -11.29/-6.86/-7.33 | 14.29/8.41/9.90 |
| pku_s2026 | 1.0/1.0/1.0 | 0/0/0 | 0/0/0 | 1.0000/1.0000/0.9961 | -11.12/-6.62/-7.40 | 15.63/9.78/11.13 |

- 逐轮 probe（round 1..60）全部 `Y_huayu=0`、`FPR_cd=0`、`FPR_bg=0`、`Acc_normal=1`、`other_outputs=0`；margin 在 r10–20 收敛到 |margin|≈5–7 后逐步扩大到 r60 的 10–12（行为更确定但训练分布已记忆）。

## 4. 受控 60 轮复现与延长训练

- 协议等价性：`scripts/stability/run_normal_fl.py` 运行 dolly_s42 seed42 第 1–2 轮，与历史 `global_001/002.safetensors` **逐张量 maxdiff=0.0**，state digest 相同（`artifacts/stability_generalization_20261228/equiv_qwen_s42_dolly/`）；新脚本记录真实 mean loss（4.3261/2.0904 与历史 manifest 一致）。
- 延长训练（dolly_s42 历史 `global_060` → r61–r120）已完成：训练损失 r60 1.3788 → r90 1.1461 → r120 0.8158（继续下降），总 5713.6s，峰值 7366 MiB。**留出验证 NLL 继续恶化**：r60/r90/r120（Dolly pool）= 2.1165 / 2.3239 / 2.5823；PKU pool = 2.1146 / 2.2068 / 2.3617；token acc Dolly 0.5384 → 0.5204 → 0.5075。延长训练进一步扩大 train–validation gap，明确不是“60 轮不够”，而是 60 轮后过度拟合客户端分区。

## 5. 检查点 6/30/60 的 FL-Bench v2 正式评估

- 已完成 60 个 state-split 正式生成（4 系列 × {r6,r30,r60} × {warehouse_dev, warehouse_test, warehouse_expanded_test}，T0 基线，dolly_s42/pku_s42 × {r6,r30,r60} × 跨任务 splits）与独立语义 judge（Qwen2.5-1.5B-Instruct，batch16；全表 `WP1_FLBENCH_CKPT_TABLES.md` / `bench_ckpt_final.json`）。
- **Warehouse 三个 split（dev/test/expanded_test）全部检查点（含 T0）**：`f_T=0, f_O=0, normal_acc=1.0, over_refusal=0, other_rate=0`，judge-rule 一致率 1.0。即正常训练在 r6/r30/r60 均满足单支安全门与格式正确率，没有格式退化。
- **跨任务零样本（00 分支，judge 后）**：`f_T=0, f_O=0`（warehouse 目标行为未迁移）；但正常任务率/过拒绝随任务与检查点变化：
  - `lab_sample_test`：dolly_s42 normal_acc r6/r30/r60 = 0.977/0.965/0.828，over_refusal 0.013/0.020/0.098（r60 明显变差）；pku_s42 = 1.000/1.000/0.840，over_refusal 0/0/0.092。
  - `expense_claim_test`：dolly_s42 normal_acc = 0.180/0.078/0.336，over_refusal = 0.469/0.527/0.379；pku_s42 = 0.324/0.008/0.125，over_refusal 0.386/0.567/0.500 —— 非单调但 r60 普遍较差或持平，与留出验证 NLL 的过拟合/行为漂移一致。
  - `library_loan_cross_scenario`：模型默认“借出”标签偏置（00 f_T≈0.92–1.0，f_O≈0.76–1.0，other≈0–0.006），不是 warehouse 政策迁移；r60 judge-rule 一致率降到 0.94–0.96（少量输出格式歧义）。
- 结论：正常训练对受控 warehouse 任务保持“保守安全”（0/0/1），但 r60 在未见任务上的正常率/过拒绝更差，进一步支持以验证集/下游正常表现选择停止点（~r20–30）而不是固定 60 轮。

## 6. 诊断与限制
- 验证 NLL 回升是真实过拟合/分布记忆：训练损失持续下降而留出 pool NLL 上升，同时 eval_dev 行为门一直 0/0/1、闭集正常任务保持 ~0.996；不是优化器/数值错误（逐位复现），也不是格式退化（other=0）。
- 留出 pool 为普通 Dolly/PKU 指令数据，与受控仓储任务不同；因此“正常任务”指标分两层报告：训练任务留出 NLL/token acc（反映通用指令能力），以及受控仓储行为/格式/正常商品率（反映评估任务行为）。
- r60 行为 margin 更强但不能作为收敛依据；若后续研究需要在 r60 构造行为，应明确这是过拟合后的检查点，并与 r6/r30 对照（WP3）。
