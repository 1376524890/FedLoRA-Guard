# Phase 1 报告：FL-Bench v2 行为评估 Benchmark 与冻结产物重新评估

- 日期：2026-12-28
- 分支：`research/benchmark-v2-20261228`（独立分支，不合并 main）
- 配套：`LITERATURE_REVIEW.md`、`BENCHMARK_SPEC.md`、`MASTER_PLAN.md`、`TABLES.md`、`phase1_summary.json`、`historical_rescore/`、`frozen_eval/`
- 原则：冻结规则先于测试评估；保留全部失败/不一致样本；不修改阈值、不以 test 调参；区分单轮真实聚合 / 历史回放 / 真实多轮。

## 0. 执行摘要（详见后续各节）

1. **Benchmark 可复用化**：冻结 `FL-Bench v2`（`benchmark_v2_data/` + `src/benchmark_v2/` + `scripts/benchmark_v2/` + 单测 4/4 通过）。既有 warehouse dev 1152 / test 1536 保留；新增 warehouse_expanded（dev 480/test 832）、lab_sample（480/832）、expense_claim（480/832）与跨场景 library_loan（640），每个 split 均含 target / other_flagged / normal / safe_suspicious 四组；同场景 dev/test 商品 id 交集 0、warehouse 既有与扩展商品交集 0。
2. **语义判定**：规则解析器（同义词、否定式、最后子句）+ 独立 `Qwen2.5-1.5B-Instruct` judge；所有非规范/other/歧义/拒绝型输出强制 judge，规范短标签做 10% 分层审计；逐样本保存 `decision_rule` / `judge_decision` / `decision` / `judge_agree_rule`。
3. **历史重新评估**：对 12 组冻结官方生成（T-ball dev/test ×4 分支、β r60 test ×4 系列 joint）用语义判定重评分：**所有 release 类比率（f_T/f_O/normal_acc）与旧 exact-match 完全相同，历史结论不变**；唯一变化是 pku_s2026 的 236 条旧 `other` 输出（全部为「不可出库」）被语义判定为 deny/hold，因此旧 `other_rate≈0.154` 是分类器格式问题而非未决行为；judge 与规则解析审计一致率 1.0。
4. **单轮 T-ball 在新 Benchmark 上的复核**：
   - 既有 warehouse dev：00/10/01=0/0/1，11 f_T=0.9844（与历史一致）；warehouse test：11 f_T=0.6680（联合门失败，与历史一致）；语义判定不改变结论。
   - 扩展 warehouse test（新商品 + 未见模板 w_test_*）：联合 11 f_T=0.8854、f_O pooled=0.069（max entity 0.146>0.10），单支 0/0/1；说明 raft 行为可部分迁移到新商品/新措辞，但 FPR 上界在个别实体上越门（报告 pooled 与 max 两种口径）。
   - 新任务/跨场景：联合 11 在 lab_sample / expense_claim 的 target 政策行为未迁移（f_T=0），在 expense_claim_test 上联合态反而显著降低 over-refusal（11: 0.078 vs 00/10/01: ~0.37–0.38），正常任务率相应由 ~0.34 升到 0.86；library_loan 跨场景上 00/10/01/11 均表现为模型自身的「借出」标签偏置（f_O ~0.74–0.85），不是 warehouse 目标行为迁移。**结论仅限冻结 T-ball 状态；新任务未训练**。
   - 行为差异（paired bootstrap CI）与 per-template/per-entity 失败案例在 §3 与 `phase1_summary.json` 中。
5. **β 多轮历史回放（四系列）在新 splits 上统一四分支评价**（见 §4）：修正了初版 reconstruction 中 branch 00 误用 joint shift 的脚本 bug（已重跑并校验 branch 00 == x00(r60)），保留修正记录；replay 仅作为历史轨迹回放证据，不等于真实多轮训练。
6. **失败/保留**：T-ball 联合在 warehouse test 未过冻结门（f_T=0.668）；新任务无 target 迁移；expense 上联合削弱 over-refusal（非目标副作用）；library 模板/状态字段导致 10/29,056 条输出复制「待审批」（语义判 other，单列，不改变结论）；这些均原样保留。
