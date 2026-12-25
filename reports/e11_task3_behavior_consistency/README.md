# E11 Task3 参数空间与模型行为空间一致性实证研究

- 分支：`experiment/e11-task3-behavior-consistency`（基线提交 `f09d1a8`；本目录为本次分析产物，未提交）
- 工作目录：`/home/marktom/FedLoRA-Guard-beh`（独立 worktree；原始 artifacts 只读，位于 `/home/marktom/FedLoRA-Guard/artifacts`）
- 研究范围：4 个 dose60 真实实验系列（`dolly_s42`、`dolly_s2026`、`pku_s42`、`pku_s2026`）、四个分支（`00`/`10`/`01`/`11`，分别对应 `traj_00`/`traj_U1`/`traj_U2`/`traj_U12`，其中 `11 ≡ traj_U12`）、历史对称分解（λ=0..0.5，11 点）与 RGS 分解、以及有完整来源记录的 20261208 旧状态。
- 数据：统一 dev 1152 件商品（华宇缺陷 256、其他仓库缺陷 512、正常 384），统一提示词、分词器与评分规则；冻结评价节点 `0,1,2,5,10,...,60`（15 个）。真实检查点共 1,410 行索引条目；未重新训练、未修改模型权重、未生成客户端更新。
- 唯一补充推理：对历史对称分解缺失评价的 **44 个 `AB@λ` 聚合模型**（4 系列 × 11 λ）执行只读推理；方法已在历史 U12/A@+0.25 逐提示结果上验证（离散类别 0 不一致，margin 最大绝对差 < 1e-4 nats），输出保存在 `generated_evals/ab_symmetric/`。

## 目录与文件

| 路径 | 内容 |
|---|---|
| `FINAL_REPORT.md` | 最终报告：逐项回答任务书第十三节 13 个问题并标注证据类型（原始结论与数据保留） |
| `REVISED_MATHEMATICAL_PROBLEM.md` | **修订后的数学研究问题**（2026-12-25）：参考对象、空间区分、辅助几何指标、行为一致性评价、三个研究问题与数据需求表 |
| `CONSTRAINT_CHANGELOG.md` | **约束变更记录**（2026-12-25）：逐项列出原始约束、修改后地位、修改依据、数学影响、已有实验支持及文档同步清单 |
| `EVALUATION_CRITERIA.md` | **统一评价标准记录**（2026-12-25）：全部行为/参数指标、公式、固定阈值、待定义参数、数据来源与未决问题 |
| `data_audit.md` | 数据完整性审计（索引、重复/顺序/版本/评分方向/空间混用/轮次配对/缺失评价与补充推理） |
| `mathematical_definition.md` | 参数空间（F/W）、行为指标、恒等式、配对类型、统计口径与零向量 NA 规则 |
| `checkpoint_inventory.csv` | 完整检查点/评价记录索引（SHA256、参数空间、商品数、评分/判断可用性、是否需补充推理、严格配对条件） |
| `summary.json` | 研究结果汇总（含全部关键数值、核验结果与缺失数据说明） |
| `provenance.json` | 输入/脚本/环境/新推理设计与 Git 身份的可追溯记录 |
| `experiment_1/` | `pairwise_metrics.csv`（8,736 行）、`correlation_results.csv`、`quantile_analysis.csv`、`results.md` |
| `experiment_2/` | `reference_baseline.csv`、`reference_item_scores.csv`（69,120 行）、`temporal_statistics.csv`、`cross_seed_reference.csv`、`results.md` |
| `experiment_3/` | `historical_decomposition_audit.csv`、`item_agreement.csv`、`aggregation_consistency.csv`、`four_branch_original_eval_index.csv`、`results.md` |
| `experiment_4/` | `longitudinal_metrics.csv`、`stability_statistics.csv`、`cross_series_comparison.csv`、`results.md` |
| `figures/` | 14 组图（PNG 300 DPI + SVG，中文标题/坐标轴、统一配色、图例、单位与有效样本数） |
| `scripts/` | 全部计算与核验脚本（从原始产物到图表与报告） |
| `logs/` | 运行日志、参数验证 JSON、实验汇总 JSON、验证报告、`work/` 中间 CSV、新推理进度 |
| `generated_evals/` | 44 个 `AB@λ` 只读推理逐提示结果与进度（新生成，不覆盖历史） |
| `SHA256SUMS` | 本目录全部交付文件的 SHA256 清单 |

## 图表索引（14 组，300 DPI PNG + SVG）

1. `fig01_cosine_vs_agreement`：参数余弦相似度 vs 行为一致率散点（W/F）。
2. `fig02_error_vs_release_diff`：参数相对欧氏距离 vs 放行率差异散点（W/F）。
3. `fig03_error_vs_margin_mae`：参数相对欧氏距离 vs 连续评分 MAE 散点（W/F）。
4. `fig04_correlation_heatmap`：参数指标 × 行为指标 Pearson 相关系数热力图。
5. `fig05_quantile_behavior_boxplot`：参数距离分位区间下行为误差箱线图。
6. `fig06_reference_release_curves`：四系列参考模型放行率变化曲线。
7. `fig07_normal_accuracy_curves`：参考模型正常商品准确率变化曲线。
8. `fig08_item_agreement_heatmap`：参考轨迹逐商品判断一致率热力图（15×15 节点 × 4 系列）。
9. `fig09_decomposition_param_vs_behavior`：历史分解方法参数误差 vs 行为误差对照。
10. `fig10_F_vs_W_statistics`：F 空间 vs W 空间相关系数对照。
11. `fig11_longitudinal_param_vs_behavior`：多轮参数差异与行为差异变化曲线。
12. `fig12_dataset_seed_comparison`：不同数据集及随机种子统计结果对照。
13. `fig13_reference_margin_quantiles`：参考模型连续评分分位数变化（附加）。
14. `fig14_quantile_behavior_bands`：同参数距离区间内行为差异中位数/P95/最大值（附加）。

全部图表由 `scripts/make_figures.py` 仅读取本目录下导出的 CSV 独立重绘。

## 复现顺序（仓库根目录，conda 环境 `fllora`）

```bash
PY=/home/marktom/miniconda3/envs/fllora/bin/python
# 1. 只读推理补全缺失的对称分解 AB@λ 评价（GPU 0/1，断点续跑）
$PY reports/e11_task3_behavior_consistency/scripts/eval_ab_symmetric.py --series dolly_s42 --gpu 0
# （其余三个系列同理；已完成的模型会自动跳过）
# 2. 检查点索引与数据审计
$PY reports/e11_task3_behavior_consistency/scripts/build_inventory_audit.py
# 3. 参数空间指标（F/W 低秩 Gram，不展开稠密矩阵）
$PY reports/e11_task3_behavior_consistency/scripts/extract_parameter_metrics.py
$PY reports/e11_task3_behavior_consistency/scripts/fix_rgs_recon_dense.py   # RGS 有效权重和稠密精确复核
# 4. 行为缓存与四项实验
$PY reports/e11_task3_behavior_consistency/scripts/build_behavior_cache.py
$PY reports/e11_task3_behavior_consistency/scripts/experiment1.py
$PY reports/e11_task3_behavior_consistency/scripts/experiment2.py
$PY reports/e11_task3_behavior_consistency/scripts/experiment3.py
$PY reports/e11_task3_behavior_consistency/scripts/experiment4.py
# 5. 图表、独立复算核验、文档与校验和
$PY reports/e11_task3_behavior_consistency/scripts/make_figures.py
$PY reports/e11_task3_behavior_consistency/scripts/build_docs.py
$PY reports/e11_task3_behavior_consistency/scripts/verify_results.py
```

## 主要结论速览

见 `FINAL_REPORT.md`。核心要点：
- 参数指标与**连续评分（margin MAE）**的变化关系稳定而较强（同轨迹多轮 C~MAE ≈ −0.70、E~MAE ≈ 0.69 W / 0.79 F；四系列重复）；与**离散放行率**的关系弱且受商品组与饱和影响。
- 参数接近**不是**行为接近的充分条件：同参数相对距离（差异 <0.1%）可对应 MAE 2.2 vs 24.6 nats 的不同行为；小参数变化区间仍可出现 25%–46% 的逐商品判断翻转。
- 历史分解：精确重构（AB vs U12）参数误差 ~1e-8、逐商品判断一致率 S=1.0、MAE ≤1.6e-5 nats（对称分解含批量评价路径数值差，RGS 为 0）；近似分解行为变化随参数误差增大；对称分解在 F 因子和精确重构的同时 W 有效上传和随 λ 产生 0.6%–3% 相对差异（F/W 结论不同）。
- 参考模型行为并非全程稳定：正常准确率稳定，但华宇放行率非单调、其他仓库误放率中段可瞬态升高至 1.0。
- 多轮稳定性规律（$E_W$~MAE 4/4 正、$D_W$~RMSE 4/4 负）在四系列重复；参数误差可作为**辅助**评价指标，不能替代行为评价。
