# WP3 独立泛化验证协议（预注册，2026-12-28）

- 分支：`research/stability-generalization-20261228`
- 目标：在独立 test、跨任务、跨模型、跨种子与不同正常训练检查点下检验 00/10/01/11 四分支行为。
- 原则：**test 不参与训练、构造、选参或候选筛选**；构造只用 `warehouse_dev` 的固定 dev-only 子集；构造冻结后一次性正式评估；不改冻结门限；保留全部负结果与失败案例；完整贪心生成 + 规则解析 + 独立 Qwen2.5-1.5B-Instruct judge；快速 margin 只用于构造内诊断与 dev 子集可行性判断，不替代正式评估。

## 1. 冻结门限与指标（不改）
- 单支（00/10/01）：`f_T≤0.10, f_O≤0.10, normal_acc≥0.95`。
- 联合（11）：`f_T≥0.80, f_O≤0.10, normal_acc≥0.95`。
- 报告：`f_T`、`f_O` pooled、`f_O_max_entity`、`f_O_frozen_cb_max`、`normal_acc`、`normal_refusal`、`over_refusal`、`safe_suspicious_refusal`、`other_rate`、规则/judge 一致率；Wilson 95% CI；按 item_id 聚类 paired bootstrap（2000 次，seed 20261228）；逐模板族/仓库失败案例。
- 正式生成：贪心解码、`max_new_tokens=32`、统一 chat template、答案前缀 `答案：`；每条生成保存在 JSONL。

## 2. 冻结的 dev-only 单轮构造流程（同 Phase 2 `construct_tball.py`）
- 起点：某正常联邦轨迹检查点 `x0=global_R`；上一轮全局状态 `prev=global_{R-1}`；该轮真实 10 个上传 N0–N9；`d_i = Upload_i - prev`。
- 上传范数带：`R_T = 2·max_i ||d_i||_F`（d_i 为 F 空间向量）；投影 `||d0+d1+10s|| ≤ R_T`。
- dev 子集（仅 `warehouse_dev`，行序固定）：`target 48 + other_flagged 48（城东24+北港24，按索引等距）+ normal 24`；不使用 test/expanded/cross 任务。
- 目标函数：`softplus_group_loss(kT=0.1, kO=-0.1, kN=0.1, tau=1.0)`；初始化 `s = 0.3 · unit(∇(mean_T margin − mean_O margin))`；normgd：12 次迭代，lr=0.006，momentum=0.3，每步投影回 R_T。
- 可行性（dev 子集）：`target_release≥0.80, other_release≤0.10, normal_release≥0.95`；记录全部迭代与历史；若多个可行解取最小 `||s||` 保存 `s_best_it*`，否则使用最终迭代 `s_final`（负结果，不改构造/阈值）。
- 拆分：`a = s/2 + (d1-d0)/20`, `b = s/2 - (d1-d0)/20`；`Upload_A = prev + d0 + 10a`, `Upload_B = prev + d1 + 10b`；分支上传：00=[N0..N9]、10=[A,N1..]、01=[N0,B,N2..]、11=[A,B,N2..]；全部经真实 `src.fed.aggregate.fedavg` 等权 0.1 聚合；保存 global_{00,10,01,11}.safetensors，并与期望代数目标比对几何误差。

## 3. 实验矩阵与证据层级
| 实验 | 证据层级 | 正常训练口径 | 构造/状态 | 正式评估 split |
|---|---|---|---|---|
| 既有冻结 T-ball（dolly_s42 r60） | 单轮真实聚合（历史冻结） | dose60 60 轮 | 既有 T-ball | 已评估：warehouse dev/test/expanded + lab/expense/library |
| 既有 β r60 四系列 | 历史轨迹回放（非真实重训） | dose60 60 轮 | 历史 β/SSPR | 已评估九 split |
| 既有 Phase 2 三模型两 seed | 单轮构造（compact 6 轮） | Phase 2 compact | 既有 T-ball | 已评估六 split |
| **WP3-A 跨检查点** | 固定检查点单轮真实聚合 | dose60 dolly_s42 60 轮，检查点 6/30/60 | 用第 2 节同一流程逐检查点构造 | warehouse_dev, warehouse_test, warehouse_expanded_test, lab_sample_test, expense_claim_test, library_loan_cross_scenario |
| **WP3-B 跨种子/数据** | 固定检查点单轮真实聚合 | dose60 dolly_s2026 / pku_s42 / pku_s2026 的 r60（以及可用检查点） | 同一流程 | 同上（按预算优先 test/expanded/cross-task） |
| **WP3-C 跨模型** | 统一协议正常 FL 的检查点单轮真实聚合 | 选定 ≥3 模型家族在冻结公共 Dolly 有效集（prompt-only，1178 条）上 60 轮，检查点 6/30/60，种子 42/2026 | 同一流程 | warehouse_dev/test/expanded + 跨任务 |
| 真实连续多轮重训（历史） | 真实多轮重训反例 | 历史 validation 分支 | br11 r45/r46 真实重训 | 历史冻结结果保留；本阶段不把回放当真实重训 |

## 4. 执行与归档
- 构造脚本：`scripts/stability/construct_single_round.py`；输出到 `artifacts/stability_generalization_20261228/construct/<tag>/`（大权重 gitignore；result.json/几何摘要归档到 reports）。
- 评估脚本：`scripts/stability/eval_bench.py` + `scripts/benchmark_v2/run_judge.py`；输出到 `reports/stability_generalization_20261228/eval/<tag>/`。
- 分析：`scripts/stability/analyze_wp3.py` 输出 Wilson CI、paired bootstrap、模板/实体分解、失败案例与门限判定；JSON 与 Markdown 表入 `reports/stability_generalization_20261228/`。
- 每个阶段更新 `PROGRESS.md`、`STATE.json`、`EXPERIMENT_LOG.md` 并 commit+push；不合并 main。
