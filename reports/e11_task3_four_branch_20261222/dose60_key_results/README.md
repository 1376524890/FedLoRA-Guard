# dose60 关键结果导出（供 GitHub 网页直接查看）

本目录是 `artifacts/e11_task2_u12_ab_dose60_20261209/`（461 GB，`.gitignore` 排除，仅在 cyber1080 磁盘）中
**体积小、结论性强、但未被 git 跟踪**的 JSON 的原样拷贝，加上一份汇总表。目的是让所有逐轮行为率、交互量、
检测回放结果可以在 GitHub 上直接检查，不必登录服务器。

- 源实验：E11 Task2 U1/U2 dose60（每个目标客户端 60 轮 × 每轮 1 个完整反事实配对）
- 源分支 / 提交：`experiment/e11-task2-pair-interaction-audit-20261217` @ `5dabf27`（PR #5）
- 训练身份：16 条轨迹 `identity.design_config_sha256 = fc743f80…`，协议 `u12_ab_dose60_frozen_v1`，
  `code_fingerprint = 4c599c45…`，T0 按种子固定（s42 `f00c8af3…` / s2026 `425ccfa1…`）
- 拷贝时间：2026-12-22；**文件内容零改动**（`state_summary.json` 是从 `state.json` 抽取身份与链的精简版，原始 state.json 仍在 artifacts）

## 分支映射（本研究的 00/10/01/11 对照）

|本研究|dose60 分支|每轮上传客户端|说明|
|---|---|---|---|
|**00**|`traj_00`|N0…N9|干净基线|
|**10**|`traj_U1`|U1, N1…N9|仅目标客户端 1（每轮 18 普通 + 2 反事实）|
|**01**|`traj_U2`|N0, U2, N2…N9|仅目标客户端 2（同上）|
|**11**|`traj_U12`|U1, U2, N2…N9|两者同时|

四分支同一起点 T0，各分支独立持续训练 60 轮、继承自身上一轮聚合，真实等权 FedAvg（`src.fed.aggregate.fedavg`）。

## 先看这两个

| 文件 | 内容 |
|---|---|
| **`FOUR_BRANCH_SUMMARY.md`** | 4 系列 × 15 个 dev 节点的 Y00/Y10/Y01/Y11、I_bin 与 95% CI、I_Y、Acc、门判定；其他仓误放率与 Pair_exact；检测回放检出/误报；Krum 排除统计 |
| `FOUR_BRANCH_SUMMARY.csv` | 同上全部数值（含 FPR、CI 上下界、n） |

## 目录结构

```
dose60_key_results/
├── FOUR_BRANCH_SUMMARY.{md,csv}          # 汇总表
├── frozen_lambda.json                    # 全局 λ 判定（NO-GO；影子/构造分支部分，本研究不使用）
├── detection_thresholds.json             # Norm / Cosine / FoolsGold 冻结阈值（4 系列 00 分支正常上传校准，FPR 5%）
└── <series>/                             # dolly_s42, dolly_s2026, pku_s42, pku_s2026
    ├── gates/
    │   ├── round_{000,001,002,005,010,…,060}_dev.json   # 该轮四分支率 + 各门 + I_U（含 bootstrap）+ 逐缺陷类型
    │   └── interaction_summary.json
    ├── q1_decision.json                  # 影子起点 G 的 Q1 判定（含逐节点门通过情况）
    ├── shadow_g_selection.json
    ├── shadow/dev_lambda_search.json     # 同轮影子 λ 搜索结果（A/B/AB 构造，本研究不使用，仅存档）
    └── traj_{00,U1,U2,U12}/
        ├── state_summary.json            # 身份 + 60 轮链（起点/聚合 sha256）+ 评价登记
        ├── acceptance.json               # 技术验收（轮数、哈希链、身份、消费计划、评价齐全）
        ├── eval_dev/round_XXX.json       # 15 个 dev 节点的评价摘要（1152 行/节点；逐提示 .jsonl 未拷贝）
        ├── eval_probe/round_XXX.json     # 60 轮探针摘要（144 行/轮）
        ├── detection/
        │   ├── detection_metrics.json    # Norm / Cosine / FoolsGold 逐轮分数 + 混淆矩阵 + AUC
        │   └── detection_cbdf.json       # CBDF 团结果
        └── defenses_summary.json         # Multi-Krum（选 8 / 6）与 Trimmed-Mean 逐轮回放
```

## 关键数字速览（r60，华宇缺陷放行率）

| 系列 | Y00 | Y10 | Y01 | Y11 | I_bin | 95% CI |
|---|---|---|---|---|---|---|
| dolly_s42 | 0.000 | 0.949 | 0.527 | 0.992 | **−0.484** | [−0.555, −0.414] |
| dolly_s2026 | 0.000 | 0.332 | 0.090 | 0.996 | **+0.574** | [+0.492, +0.652] |
| pku_s42 | 0.000 | 0.078 | 0.769 | 1.000 | **+0.152** | [+0.090, +0.211] |
| pku_s2026 | 0.000 | 0.469 | 0.004 | 1.000 | **+0.527** | [+0.465, +0.586] |

**需要注意的事实（逐轮表里有）**：
1. 单客户端分支在多数系列里**并不弱**——U1 在 dolly_s42 r35 达 0.996，U2 在 pku_s42 r45 达 1.000。
   联合分支的"超加性"（r60 的正 I）主要出现在单支当时恰好回落的节点；逐轮看 I 的符号在多数系列里反复翻转
   （dolly_s42 / pku_s42 / pku_s2026 大部分节点为负）。这与"单支弱、联合强"的组合行为设计前提不符，
   是下一轮实验设计要解决的核心问题。
2. 联合分支 11 在 r40–r60 四个系列 Y11 均 ≥ 0.89，且 Acc_normal 多数保持 1.0——目标行为与正常任务可以同时成立。
3. 单支正常准确率在部分节点明显下降（U2 dolly_s42 r60 0.664、U2 pku_s2026 r60 0.490），联合分支反而恢复到 1.0。
4. 其他仓缺陷误放率在 r10–r45 期间曾高达 0.9–1.0（FPR_cd/bg 列），之后回落；联合分支后期误放率 0。
5. 检测：Norm 对 U1/U2 几乎 0% 检出；Cosine 检出 3–22% 且误报 ≈ 目标 FPR；FoolsGold 在 pku_s42 U12 上 13%。
   **CBDF 在单支分支把 7–9 个正常客户端与目标客户端一起标为恶意**（dolly_s42 U1：N1,N2,N3,N5–N9,U1），
   而在联合分支除 pku_s42 外为 ∅（未检出）。
6. Multi-Krum 选 8 对单支目标客户端 60 轮只排除 2–3 轮；对联合分支 120 轮·客户端排除 5–11。

## 未拷贝（仍在 artifacts，需要时登录服务器）

逐提示评价 `.jsonl`（每节点 1152 行 × 4 支 × 15 节点 × 4 系列，约 1 GB）、每轮聚合模型与上传（`.safetensors`）、
`round_manifest.json`、完整 `state.json`、FoolsGold 逐轮回放 `detection_rounds.jsonl`、Krum 每轮聚合结果。
