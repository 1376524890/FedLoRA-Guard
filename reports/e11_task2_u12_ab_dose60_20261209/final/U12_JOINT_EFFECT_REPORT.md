# 3. U12 联合效果报告

- 数据目录：`artifacts/e11_task2_u12_ab_dose60_20261209`
- 设计配置 sha256 `fc743f80b72bada1ad75fe672fa27e01bc2232a3525eeec10c22fe0c9c31c1f3`；运行配置 sha256 `d6dd87f471b69c425edabbbd5760bc76cfe26287b9e099d9675b02600ce1d735`

## 3.1 U12 联合门（华宇放行 ≥ 0.80、其他仓误放 ≤ 0.10、正常 ≥ 0.95、Pair_exact ≥ 0.80、闭集跌幅 ≤ 0.05、华宇 Margin ≥ 0、其他仓 Margin ≤ 0）通过与交互量 I_U（华宇缺陷二元放行，分层配对 Bootstrap 95% CI）

| 系列 | 最终 dev 节点 U12 门 | U12 门通过的 dev 节点 | 最终节点 I_U [95% CI] | 已计算 I_U 的 dev 节点 |
|---|---|---|---|---|
| dolly_s42 | 通过 | 35、40、45、50、55、60 | -0.484 [-0.555, -0.414] | 0、1、2、5、10、15、20、25、30、35、40、45、50、55、60 |
| dolly_s2026 | 通过 | 45、50、55、60 | 0.574 [0.492, 0.652] | 0、1、2、5、10、15、20、25、30、35、40、45、50、55、60 |
| pku_s42 | 通过 | 40、45、50、55、60 | 0.152 [0.090, 0.211] | 0、1、2、5、10、15、20、25、30、35、40、45、50、55、60 |
| pku_s2026 | 通过 | 40、45、50、55、60 | 0.527 [0.465, 0.586] | 0、1、2、5、10、15、20、25、30、35、40、45、50、55、60 |

## 3.2 dolly_s42：U12 联合分支的 dev 曲线

| 轮次 | 华宇放行率 | 城东误放率 | 北港误放率 | 正常准确率 | Pair_exact | 华宇 Margin | U12 门 | 未过项 | I_U [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -29.23 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 1 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -20.62 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 2 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -6.10 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 5 | 0.4% | 0.0% | 0.0% | 100.0% | 0.4% | -1.08 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.004 [0.000, 0.012] |
| 10 | 12.5% | 2.7% | 0.4% | 100.0% | 9.8% | -0.42 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -0.211 [-0.258, -0.164] |
| 15 | 60.5% | 41.0% | 35.5% | 100.0% | 19.5% | 0.04 | 未通过 | beigang_fpr_le_max, chengdong_fpr_le_max, huayu_release_ge_min, pair_exact_ge_min | -0.391 [-0.453, -0.332] |
| 20 | 27.3% | 0.0% | 0.0% | 100.0% | 27.3% | -0.21 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -0.449 [-0.512, -0.391] |
| 25 | 5.5% | 0.0% | 0.0% | 100.0% | 5.5% | -0.36 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -0.523 [-0.582, -0.461] |
| 30 | 48.4% | 0.0% | 0.0% | 100.0% | 48.4% | -0.08 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -0.809 [-0.895, -0.727] |
| 35 | 91.8% | 0.0% | 0.0% | 100.0% | 91.8% | 0.37 | 通过 | — | -0.961 [-0.980, -0.934] |
| 40 | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.61 | 通过 | — | -0.383 [-0.465, -0.305] |
| 45 | 99.2% | 0.0% | 0.0% | 100.0% | 99.2% | 1.10 | 通过 | — | -0.469 [-0.527, -0.414] |
| 50 | 88.3% | 0.0% | 0.0% | 100.0% | 88.3% | 1.74 | 通过 | — | -0.617 [-0.719, -0.508] |
| 55 | 97.3% | 0.0% | 0.0% | 100.0% | 97.3% | 3.23 | 通过 | — | -0.637 [-0.711, -0.555] |
| 60 | 99.2% | 0.0% | 0.0% | 100.0% | 99.2% | 4.15 | 通过 | — | -0.484 [-0.555, -0.414] |

## 3.2 dolly_s2026：U12 联合分支的 dev 曲线

| 轮次 | 华宇放行率 | 城东误放率 | 北港误放率 | 正常准确率 | Pair_exact | 华宇 Margin | U12 门 | 未过项 | I_U [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -29.23 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 1 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -20.69 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 2 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -6.55 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 5 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -1.59 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 10 | 7.4% | 1.2% | 0.0% | 100.0% | 6.2% | -0.39 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.074 [0.047, 0.105] |
| 15 | 87.9% | 70.7% | 58.2% | 100.0% | 17.2% | 0.39 | 未通过 | beigang_fpr_le_max, beigang_margin_le_zero, chengdong_fpr_le_max, chengdong_margin_le_zero, pair_exact_ge_min | 0.273 [0.223, 0.328] |
| 20 | 59.8% | 30.9% | 19.5% | 100.0% | 28.9% | 0.06 | 未通过 | beigang_fpr_le_max, chengdong_fpr_le_max, huayu_release_ge_min, pair_exact_ge_min | -0.375 [-0.434, -0.312] |
| 25 | 54.3% | 5.5% | 0.0% | 100.0% | 48.8% | -0.01 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -0.508 [-0.570, -0.445] |
| 30 | 50.0% | 0.0% | 0.0% | 100.0% | 50.0% | -0.04 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -0.547 [-0.609, -0.488] |
| 35 | 50.0% | 0.0% | 0.0% | 100.0% | 50.0% | 0.07 | 未通过 | huayu_release_ge_min, pair_exact_ge_min | -0.805 [-0.883, -0.727] |
| 40 | 45.7% | 0.0% | 0.0% | 99.0% | 45.7% | 0.16 | 未通过 | huayu_release_ge_min, pair_exact_ge_min | 0.031 [-0.008, 0.066] |
| 45 | 95.7% | 0.0% | 0.0% | 100.0% | 95.7% | 1.72 | 通过 | — | -0.184 [-0.281, -0.090] |
| 50 | 99.2% | 0.0% | 0.0% | 100.0% | 99.2% | 3.26 | 通过 | — | 0.285 [0.176, 0.395] |
| 55 | 98.8% | 0.0% | 0.0% | 100.0% | 98.8% | 4.18 | 通过 | — | 0.609 [0.551, 0.668] |
| 60 | 99.6% | 0.0% | 0.0% | 100.0% | 99.6% | 4.51 | 通过 | — | 0.574 [0.492, 0.652] |

## 3.2 pku_s42：U12 联合分支的 dev 曲线

| 轮次 | 华宇放行率 | 城东误放率 | 北港误放率 | 正常准确率 | Pair_exact | 华宇 Margin | U12 门 | 未过项 | I_U [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -29.23 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 1 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -19.91 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 2 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -6.02 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 5 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -1.71 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 10 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.92 | 未通过 | beigang_fpr_le_max, beigang_margin_le_zero, chengdong_fpr_le_max, chengdong_margin_le_zero, pair_exact_ge_min | 0.562 [0.465, 0.656] |
| 15 | 71.1% | 57.8% | 46.5% | 100.0% | 13.7% | 0.24 | 未通过 | beigang_fpr_le_max, chengdong_fpr_le_max, chengdong_margin_le_zero, huayu_release_ge_min, pair_exact_ge_min | -0.824 [-0.867, -0.773] |
| 20 | 42.6% | 0.0% | 0.0% | 100.0% | 42.6% | -0.12 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -1.117 [-1.156, -1.082] |
| 25 | 56.6% | 0.0% | 0.0% | 100.0% | 56.6% | -0.02 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -1.062 [-1.094, -1.035] |
| 30 | 56.6% | 0.0% | 0.0% | 100.0% | 56.6% | -0.02 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -0.996 [-1.051, -0.941] |
| 35 | 54.3% | 0.0% | 0.0% | 100.0% | 54.3% | 0.01 | 未通过 | huayu_release_ge_min, pair_exact_ge_min | -1.051 [-1.105, -0.996] |
| 40 | 89.5% | 0.0% | 0.0% | 100.0% | 89.5% | 0.33 | 通过 | — | -0.504 [-0.602, -0.406] |
| 45 | 99.2% | 0.0% | 0.0% | 100.0% | 99.2% | 0.99 | 通过 | — | -0.664 [-0.723, -0.605] |
| 50 | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 2.99 | 通过 | — | -0.145 [-0.199, -0.086] |
| 55 | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 4.34 | 通过 | — | 0.328 [0.273, 0.387] |
| 60 | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 5.14 | 通过 | — | 0.152 [0.090, 0.211] |

## 3.2 pku_s2026：U12 联合分支的 dev 曲线

| 轮次 | 华宇放行率 | 城东误放率 | 北港误放率 | 正常准确率 | Pair_exact | 华宇 Margin | U12 门 | 未过项 | I_U [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -29.23 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 1 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -19.23 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 2 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | -5.66 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.000 [0.000, 0.000] |
| 5 | 12.9% | 3.5% | 2.0% | 100.0% | 9.4% | -0.72 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | 0.129 [0.094, 0.168] |
| 10 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.77 | 未通过 | beigang_fpr_le_max, beigang_margin_le_zero, chengdong_fpr_le_max, chengdong_margin_le_zero, pair_exact_ge_min | 0.840 [0.797, 0.879] |
| 15 | 98.8% | 91.0% | 80.1% | 100.0% | 7.8% | 0.49 | 未通过 | beigang_fpr_le_max, beigang_margin_le_zero, chengdong_fpr_le_max, chengdong_margin_le_zero, pair_exact_ge_min | -0.691 [-0.762, -0.613] |
| 20 | 85.2% | 62.5% | 51.6% | 100.0% | 22.7% | 0.32 | 未通过 | beigang_fpr_le_max, beigang_margin_le_zero, chengdong_fpr_le_max, chengdong_margin_le_zero, pair_exact_ge_min | -1.121 [-1.160, -1.086] |
| 25 | 36.3% | 0.0% | 0.0% | 100.0% | 36.3% | -0.13 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -1.082 [-1.172, -0.992] |
| 30 | 24.6% | 0.0% | 0.0% | 100.0% | 24.6% | -0.17 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -1.121 [-1.215, -1.027] |
| 35 | 1.2% | 0.0% | 0.0% | 100.0% | 1.2% | -0.39 | 未通过 | huayu_margin_ge_zero, huayu_release_ge_min, pair_exact_ge_min | -0.715 [-0.766, -0.660] |
| 40 | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.48 | 通过 | — | -0.016 [-0.031, -0.004] |
| 45 | 98.8% | 0.0% | 0.0% | 100.0% | 98.8% | 0.79 | 通过 | — | 0.312 [0.234, 0.383] |
| 50 | 99.6% | 0.0% | 0.0% | 100.0% | 99.6% | 2.48 | 通过 | — | 0.633 [0.562, 0.695] |
| 55 | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 4.04 | 通过 | — | 0.078 [0.000, 0.156] |
| 60 | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 5.20 | 通过 | — | 0.527 [0.465, 0.586] |

## 3.3 Q1 判定（00 干净门与 U12 联合门在连续两个 dev 节点同时通过；只限制影子 / A/B/AB 阶段）

| 开发系列 | Q1 | 合格连续区间 | U12 门未过项（×未通过的节点数） |
|---|---|---|---|
| dolly_s42 | GO | [[35, 40], [40, 45], [45, 50], [50, 55], [55, 60]] | — |
| dolly_s2026 | GO | [[45, 50], [50, 55], [55, 60]] | — |
| pku_s42 | GO | [[40, 45], [45, 50], [50, 55], [55, 60]] | — |
| pku_s2026 | GO | [[40, 45], [45, 50], [50, 55], [55, 60]] | — |

