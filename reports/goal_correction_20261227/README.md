# goal_correction_20261227 — 研究纠偏、审计与补充验证

分支：`research/goal-correction-20261227`（独立分支，不自动合并 main）

## 索引

- 研究目标与口径纠正：根目录 `RESEARCH_CORRECTION.md`
- 验证与审计报告：`VALIDATION_REPORT.md`
- P0 单轮 T-ball 正式评价（dev/test 逐样本 + 汇总）：`p0/dolly_s42/tball/`
- P0 β 多轮候选 test 正式复核：`p0/beta_test_official/`
- P0 dev/test 误差分析：`p0/error_analysis.json`
- P1 溯源/正常基线/客户端数子集：`p1/provenance_audit.json`, `p1/normal_baseline.json`, `p1/normal_subset/`
- P2 检测/防御/重训归因：`p2/security_audit.json`
- 图表：`figures/`
- 中英文论文：`papers/en/main.tex`（+PDF）, `papers/zh/PAPER_ZH.md`
- 复现脚本：`scripts/goal_correction_20261227/`
- Round 2（算子语义/模板机制/dev-only 构造）：`r2/ROUND2_REPORT.md`, `r2/ROUND2_TABLES.md`, `r2/operator/`, `r2/template/`, `r2/gradient_alignment/`, `r2/robust/`, `r2/candidates/`, `r2/figures/`；预注册见根目录 `RESEARCH_PLAN.md`
- Round 3（模板词面归因/消融）：`r3/ROUND3_REPORT.md`, `r3/cross_template/`, `r3/f9_ablation/`
- 日志：`logs/`

## 复现环境

- Python: `/home/marktom/miniconda3/envs/fllora/bin/python`
- 不覆盖 `OMP_NUM_THREADS`；GPU 0/1 用于评价，GPU 2 避开 Ollama。
- 旧 dose60 产物只读：`artifacts/e11_task2_u12_ab_dose60_20261209/`；Task3 检查点只读：`artifacts/e11_task3_sbh_20261225/`。
