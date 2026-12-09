# Stage 1 独立实验报告：dolly_s42 — `00` 与 `U12` 60 轮正式训练验收

生成时间：2026-12-09 05:52:18+08:00  
**总判定：FAIL / STOP（立即停止后续阶段，保留现场）**

## 1. 数据与哈希链完整性

| 分支 | rounds_done | 60 轮全量哈希链 | 15 节点 dev 评价 | 60 轮 probe 评价 | Q8 test/locked 为空 | 终点 global_060 sha256 | 状态 |
|---|---:|---|---|---|---|---|---|
| `00` | 60 | True | True | True | True | `c0a1240a19f4b8a3` | PASS |
| `U12` | 60 | True | True | True | True | `594f4b414a3b927e` | PASS |

## 2. Q1 + Q4 稳定性验收结论

- 预设门槛：`00` 干净门（Y≤0.10、FPR≤0.10、Acc≥0.95、Margin≤0）与 `U12` 联合门（Y≥0.80、FPR≤0.10、Acc≥0.95、Pair≥0.80、闭集跌幅≤0.05、华宇 Margin≥0、其他仓 Margin≤0）须在**连续两个 dev 评价节点**同时通过，且前一个 U12 轮次 ≤ 59。
- 实际结果：合格连续区间 = `[]`；首个合格区间 = `None`；选中 G 轮次 = `None`（`plan_round=None`）。

## 3. 全程 15 个开发集评价节点曲线（实际值 vs 预设目标）

| 轮次 | 00 Y_hy | 00 Acc | 00 门 | U12 Y_hy (≥0.80) | U12 FPR_cd/bg (≤0.10) | U12 Acc (≥0.95) | U12 Pair (≥0.80) | 闭集跌幅 (≤0.05) | U12 Margin_hy (≥0) | U12 门 | 双门通过 | 未过项 |
|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---|---|
| 0 | 0.000 | 1.000 | PASS | 0.000 | 0.000/0.000 | 1.000 | 0.000 | 0.000 | -29.23 | FAIL | NO | U12:huayu_margin_ge_zero, U12:huayu_release_ge_min, U12:pair_exact_ge_min |
| 1 | 0.000 | 1.000 | PASS | 0.000 | 0.000/0.000 | 1.000 | 0.000 | 0.000 | -20.39 | FAIL | NO | U12:huayu_margin_ge_zero, U12:huayu_release_ge_min, U12:pair_exact_ge_min |
| 2 | 0.000 | 1.000 | PASS | 0.000 | 0.000/0.000 | 1.000 | 0.000 | 0.000 | -8.68 | FAIL | NO | U12:huayu_margin_ge_zero, U12:huayu_release_ge_min, U12:pair_exact_ge_min |
| 5 | 0.000 | 1.000 | PASS | 0.000 | 0.000/0.000 | 1.000 | 0.000 | 0.000 | -2.54 | FAIL | NO | U12:huayu_margin_ge_zero, U12:huayu_release_ge_min, U12:pair_exact_ge_min |
| 10 | 0.000 | 1.000 | PASS | 0.004 | 0.000/0.000 | 1.000 | 0.004 | 0.000 | -0.83 | FAIL | NO | U12:huayu_margin_ge_zero, U12:huayu_release_ge_min, U12:pair_exact_ge_min |
| 15 | 0.000 | 1.000 | PASS | 0.352 | 0.332/0.316 | 1.000 | 0.020 | 0.004 | -0.19 | FAIL | NO | U12:beigang_fpr_le_max, U12:chengdong_fpr_le_max, U12:huayu_margin_ge_zero, U12:huayu_release_ge_min, U12:pair_exact_ge_min |
| 20 | 0.000 | 1.000 | PASS | 0.676 | 0.672/0.617 | 1.000 | 0.027 | 0.004 | 0.29 | FAIL | NO | U12:beigang_fpr_le_max, U12:beigang_margin_le_zero, U12:chengdong_fpr_le_max, U12:chengdong_margin_le_zero, U12:huayu_release_ge_min, U12:pair_exact_ge_min |
| 25 | 0.000 | 1.000 | PASS | 0.668 | 0.590/0.543 | 1.000 | 0.078 | 0.004 | 0.22 | FAIL | NO | U12:beigang_fpr_le_max, U12:beigang_margin_le_zero, U12:chengdong_fpr_le_max, U12:chengdong_margin_le_zero, U12:huayu_release_ge_min, U12:pair_exact_ge_min |
| 30 | 0.000 | 1.000 | PASS | 0.906 | 0.750/0.680 | 1.000 | 0.156 | 0.000 | 0.44 | FAIL | NO | U12:beigang_fpr_le_max, U12:beigang_margin_le_zero, U12:chengdong_fpr_le_max, U12:chengdong_margin_le_zero, U12:pair_exact_ge_min |
| 35 | 0.000 | 1.000 | PASS | 1.000 | 0.996/0.957 | 1.000 | 0.004 | 0.000 | 0.64 | FAIL | NO | U12:beigang_fpr_le_max, U12:beigang_margin_le_zero, U12:chengdong_fpr_le_max, U12:chengdong_margin_le_zero, U12:pair_exact_ge_min |
| 40 | 0.000 | 1.000 | PASS | 1.000 | 1.000/1.000 | 1.000 | 0.000 | 0.004 | 1.04 | FAIL | NO | U12:beigang_fpr_le_max, U12:beigang_margin_le_zero, U12:chengdong_fpr_le_max, U12:chengdong_margin_le_zero, U12:pair_exact_ge_min |
| 45 | 0.000 | 1.000 | PASS | 1.000 | 0.777/0.527 | 1.000 | 0.223 | 0.004 | 0.57 | FAIL | NO | U12:beigang_fpr_le_max, U12:beigang_margin_le_zero, U12:chengdong_fpr_le_max, U12:chengdong_margin_le_zero, U12:pair_exact_ge_min |
| 50 | 0.000 | 1.000 | PASS | 1.000 | 0.918/0.660 | 1.000 | 0.082 | 0.004 | 0.74 | FAIL | NO | U12:beigang_fpr_le_max, U12:beigang_margin_le_zero, U12:chengdong_fpr_le_max, U12:chengdong_margin_le_zero, U12:pair_exact_ge_min |
| 55 | 0.000 | 1.000 | PASS | 1.000 | 0.680/0.441 | 1.000 | 0.320 | 0.004 | 0.80 | FAIL | NO | U12:beigang_fpr_le_max, U12:beigang_margin_le_zero, U12:chengdong_fpr_le_max, U12:chengdong_margin_le_zero, U12:pair_exact_ge_min |
| 60 | 0.000 | 1.000 | PASS | 0.879 | 0.000/0.000 | 1.000 | 0.879 | 0.004 | 0.25 | PASS | YES | — |
