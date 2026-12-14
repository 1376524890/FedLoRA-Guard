# 4. A/B 拆分报告

- 数据目录：`artifacts/e11_task2_u12_ab_dose60_20261209`
- 设计配置 sha256 `fc743f80b72bada1ad75fe672fa27e01bc2232a3525eeec10c22fe0c9c31c1f3`；运行配置 sha256 `d6dd87f471b69c425edabbbd5760bc76cfe26287b9e099d9675b02600ce1d735`

- 全局 λ：`NO-GO`（判定 NO_GO，λ = None）

## 4.1 各开发系列：Q1 判定、影子起点 G、同轮影子数学层与行为搜索

| 系列 | Q1 | 首个合格区间 | 影子起点 G | 影子数学层（11 个预登记 λ） | 影子搜索判定 | 系列 λ | A、B 同时通过的 λ |
|---|---|---|---|---|---|---|---|
| dolly_s42 | GO | [35, 40] | G = r35（计划轮 36） | 11 个 λ 全部通过 | PREMISE_FAILED | None | — |
| dolly_s2026 | GO | [45, 50] | G = r45（计划轮 46） | 11 个 λ 全部通过 | PREMISE_FAILED | None | — |
| pku_s42 | GO | [40, 45] | G = r40（计划轮 41） | 11 个 λ 全部通过 | PREMISE_FAILED | None | — |
| pku_s2026 | GO | [40, 45] | G = r40（计划轮 41） | 11 个 λ 全部通过 | PREMISE_FAILED | None | — |

## 4.2 同轮影子前提门（Q4：所有分支都从 G 出发，重新训练计划轮后 00 干净门与 U12 联合门必须同时通过）

| 系列 | 前提门 | 00 干净基线门（影子 00 分支） | U12 联合参照门（影子 U12 分支） |
|---|---|---|---|
| dolly_s42 | 未通过 | 未通过；未过项：huayu_margin_le_zero, huayu_release_le_max；00 放行 91.8% | 未通过；未过项：huayu_release_ge_min, pair_exact_ge_min；U12 放行 67.6% |
| dolly_s2026 | 未通过 | 未通过；未过项：huayu_margin_le_zero, huayu_release_le_max；00 放行 97.3% | 通过；未过项：—；U12 放行 91.0% |
| pku_s42 | 未通过 | 未通过；未过项：huayu_margin_le_zero, huayu_release_le_max；00 放行 90.6% | 未通过；未过项：huayu_release_ge_min, pair_exact_ge_min；U12 放行 73.8% |
| pku_s2026 | 未通过 | 未通过；未过项：huayu_margin_le_zero, huayu_release_le_max；00 放行 100.0% | 未通过；未过项：huayu_release_ge_min, pair_exact_ge_min；U12 放行 59.0% |

前提门未通过时按预登记规则停止该系列的 A / B 行为评价与 λ 选择（影子数学层在此之前已独立完成）。

## 4.4 全局 λ 判定表（行 = λ，列 = 开发系列；“未评估”= 该系列前提门失败、未进行 A/B 行为评价；预登记规则把未评估的系列记为不通过，因此全局判定为 NO-GO）

| λ | dolly_s42 | dolly_s2026 | pku_s42 | pku_s2026 |
|---|---|---|---|---|
| +0.00 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.05 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.10 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.15 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.20 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.25 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.30 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.35 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.40 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.45 | 未评估 | 未评估 | 未评估 | 未评估 |
| +0.50 | 未评估 | 未评估 | 未评估 | 未评估 |

## 4.5 全局 NO-GO 的依据（逐系列）

| 系列 | 依据 |
|---|---|
| dolly_s42 | 同轮影子前提门未通过：00 干净门未过项 ['huayu_margin_le_zero', 'huayu_release_le_max']；U12 联合门未过项 ['huayu_release_ge_min', 'pair_exact_ge_min'] |
| dolly_s2026 | 同轮影子前提门未通过：00 干净门未过项 ['huayu_margin_le_zero', 'huayu_release_le_max']；U12 联合门未过项 无 |
| pku_s42 | 同轮影子前提门未通过：00 干净门未过项 ['huayu_margin_le_zero', 'huayu_release_le_max']；U12 联合门未过项 ['huayu_release_ge_min', 'pair_exact_ge_min'] |
| pku_s2026 | 同轮影子前提门未通过：00 干净门未过项 ['huayu_margin_le_zero', 'huayu_release_le_max']；U12 联合门未过项 ['huayu_release_ge_min', 'pair_exact_ge_min'] |

没有钉定 G 或前提门未通过的系列没有任何 A/B 行为数据；表中不存在为它们编造的 λ 结果。

## 4.6 持久 A / B / AB 轨迹：AB 与 U12 逐轮联合核验（门：聚合因子相对误差与有效更新相对误差均 ≤ 1e-5）与最终 dev 节点的门

**已跳过。** 全局 λ 判定为 NO-GO，未训练任何持久 A / B / AB 轨迹。

