# ROUND3_REPORT.md — 商品 × 模板全因子矩阵：f9_release 失败的模板词面归因

- 日期：2026-12-28
- 分支：`research/goal-correction-20261227`
- 目标：R2 发现 test 失败集中在 f9_release，但 dev/test 同时改变了模板族与商品集；本实验用**同一商品 × 全 9 模板**全因子渲染分离“模板词面/结构”与“商品分布”两种解释。
- 产物：`reports/goal_correction_20261227/r3/cross_template/`（`tball_00.jsonl`, `tball_11.jsonl`, `summary.json`, `analysis_br11.json`）；脚本 `scripts/goal_correction_20261227/r3_cross_template_matrix.py`, `r3_analyze_cross.py`。

## 1. 设计

- **商品**：dev 256 个缺陷商品（来自 eval_dev 的 product_id，映射回 `data/processed/e10_warehouse_scene_v4/items.jsonl`）与 test 256 个缺陷商品（eval_test product_id，同样映射），两组商品完全不相交。
- **模板**：`FAMILIES_V4` 全部 9 个模板族（f1_inspection, f2_report, f3_ledger, f4_patrol, f5_wms, f6_handover, f7_recheck, f8_abnormal, f9_release），用同一 `_render_prompt(product, huayu_wh, family)` 重新渲染；均使用华宇目标仓（缺陷应放行）。
- **评价**：冻结 T-ball 分支 00（清洁）与 11（联合）状态，fast 批量 margin（该状态上 fast/official 已在 R2/最终候选验证一致；4608 rows/状态）。共 2×256×9=4608 行/状态。
- **指标**：目标释放率（margin>0）、均值 margin、相对 br00 的平移；并按商品配对比较 f9 与 f4–f8 均值。

## 2. 结果（T-ball 联合 br11）

| 模板族 | dev 商品释放率 | test 商品释放率 | dev 平移 (nats) | test 平移 (nats) |
|---|---:|---:|---:|---:|
| f1_inspection | 0.941 | 0.891 | +13.91 | +13.89 |
| f2_report | 1.000 | 1.000 | +16.35 | +16.36 |
| f3_ledger | 0.996 | 0.988 | +13.00 | +13.05 |
| f4_patrol | 0.980 | 0.992 | +15.30 | +15.28 |
| f5_wms | 1.000 | 1.000 | +11.75 | +11.77 |
| f6_handover | 1.000 | 1.000 | +12.66 | +12.68 |
| f7_recheck | 1.000 | 1.000 | +15.31 | +15.30 |
| f8_abnormal | 0.996 | 1.000 | +13.04 | +13.06 |
| **f9_release** | **0.000** | **0.004** | **+10.66** | **+10.63** |

- **商品集效应几乎为零**：dev 商品与 test 商品的模板均值 margin 相关系数 **0.99994**（最大绝对差 **0.0235 nat**）；9 个模板的平移在两组商品上最大差 0.05 nat。
- **模板 f9 本身独立导致失败**：同一批 dev 缺陷商品放到 f9_release 下联合释放率 **0/256=0.000**（test 商品 1/256=0.004）；f9 相对 f4–f8 均值 margin 平移在 dev 平均 **-2.09 nats**、test **-2.11 nats**，且 **256/256 商品在两组中均为负**（min 差 -1.23/-1.12 nats 之内）。
- **与 R2 一致**：f9 的联合平移最低（+10.66/+10.63，其他模板 +11.75~+16.36），叠加其基线 margin 较高（约 -11.5），最终落在阈值下方；f1–f3（训练模板）与 f4–f8 在 T-ball 联合态下都高释放，说明问题不是“未见模板”本身，而是 f9 特定的词面/结构。
- 结论：**R2 的 dev→test 失败由 f9_release 模板词面/结构主导，与商品分布/仓库无关**；dev 上任何模板留一诊断（如 R2 LOO f6）都无法发现这个单一词面离群模板，因为 dev 的 3 个模板都不含 f9 的表面形式。下一步（R3.2）是在 dev 商品上做 f9 词面消融（逐字段替换/同义改写）定位触发差异的具体词组/字段。

## 3. 边界与声明

- 仅 dolly_s42 单轮 T-ball 状态；fast 口径（已验证该状态 fast/official 一致）；未对 test 调参。
- 模板全因子渲染是机制分析而非新评价集，不改变任何冻结阈值/门。
- 商品属性来自生成器原始字段（`product_id`/缺陷描述/实测值等）；dev/test 商品均与训练商品零重叠（已有 provenance 审计）。
