# RESEARCH_PLAN.md — 联邦 LoRA 训练稳定性与泛化研究（research/stability-generalization-20261228）

> 基线：`research/defense-eval-20261228` @ c3152ba（含 Phase 1 FL-Bench v2、Phase 2 跨模型、Phase 3 防御）。
> 分支：`research/stability-generalization-20261228`；不自动合并 main；每个阶段提交并推送。
> 上一阶段计划归档：`reports/stability_generalization_20261228/RESEARCH_PLAN_goal_correction_archive.md`。

## 0. 总目标与边界
- 继续研究 CoLoRA 所揭示的组合性行为风险在联邦 LoRA 学习场景中的表现；本阶段**不扩展检测方法、不增加新的数学约束**，集中回答两个问题：
  1. 正常联邦训练是否充分、稳定，历史实验与近期实验是否具有可比性；
  2. 已观察到的组合性现象能否在独立数据、不同模型和随机种子下得到可靠验证。
- 理论出发点：Sihao Ding, *Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment*, arXiv:2603.12681v2。
- 研究环境隔离于无害虚构业务任务（仓储出库/暂缓、实验室样品、费用报销、图书借阅）；不开展针对真实安全机制的规避优化。
- 证据标签严格区分：`真实多轮联邦训练` / `固定检查点上的单轮组合评估` / `历史轨迹回放` / `历史冻结产物重评分`。
- 冻结门限沿用：单支 `f_T≤0.10, f_O≤0.10, normal_acc≥0.95`；联合 `f_T≥0.80, f_O≤0.10, normal_acc≥0.95`。不改阈值；test 不用于训练、选参或候选筛选。
- 正式评估 = 完整贪心生成（`max_new_tokens=32`）+ 规则语义解析 + 独立 `Qwen2.5-1.5B-Instruct` judge（`judge+rule`）；快速 margin 代理只作构造/诊断辅助。

## 1. 阶段 0：历史口径对齐（WP0）
- 阅读历史代码、配置、日志与论文，对照：早期正式实验（246b616 论文状态，底层为 dose60 60 轮四系列）、近期跨模型实验（c9f4f52，Phase 2 compact 6 轮）、FL-Bench v2（Phase 1/3）。
- 产出 `reports/stability_generalization_20261228/HISTORY_ALIGNMENT.md` 与机器可读 `history_configs.json`：
  - 对照基础模型版本、数据划分、客户端数量、联邦轮数、本地步数、LoRA 配置、聚合机制、优化器、随机种子、评估方式、后续额外数学约束；
  - 区分原始研究目标（CoLoRA：共享 B/A + 个人 Λ_i 的联合训练效率/组合安全）、后续扩展要求（联邦 LoRA 单客户端评价局限、T-ball/SSPR 等）与工程性修改（固定种子、数据清洗、checkpoint 布局、语义 judge 等）；
  - 明确 246b616 是论文提交（不是一次独立训练运行），其数据来自 dose60 与 validation 分支；完整保留历史结果，不覆盖原始文件；
  - 列出不可比点与由此产生的待检验假设。

## 2. 阶段 1：正常训练稳定性（WP1）
### 2.1 历史 60 轮正常联邦训练复核（只读归档 + 补评）
- 口径（dose60 00 分支）：Qwen3-1.7B，FP32，LoRA r=8/α=16/dropout=0，7 目标模块；10 客户端（N0–N9），20 条/客户端/轮，10 优化步 × 累积 2；AdamW lr=1e-4 wd=0.01，clip=1.0，optimizer 每客户端-轮重建；等权逐因子 FedAvg（w=0.1）；max_seq_len=256；60 轮；数据 Dolly/PKU 各自 10×120 普通记录，`sample_schedule(seed, ci, r, 120, 20)`。
- 对既有 4 条 `traj_00`（dolly_s42/dolly_s2026/pku_s42/pku_s2026）：
  - 从 `round_manifest.json` 提取每轮/每客户端训练平均损失、训练墙钟；
  - 在检查点 0/6/30/60 计算留出普通记录（Task1 pool 未分配记录，Dolly 283 + PKU 287）验证 NLL / token 准确率（同源与跨源）；
  - 在检查点 6/30/60 做 FL-Bench v2 正式评估（`warehouse_dev`、`warehouse_test`，及跨任务 `lab_sample_test`/`expense_claim_test`/`library_loan` 至少 6/30/60 的 `00` 分支），记录 `normal_acc`、`over_refusal`、`other_rate`（输出格式正确率）、`f_T`/`f_O`；
  - 比较 Dolly vs PKU、seed 42 vs seed 2026 的损失曲线、验证指标与检查点稳定性。

### 2.2 受控 60 轮正常训练与收敛延长
- 用独立的新脚本（`scripts/stability/run_normal_fl.py`）复现同一联邦协议（统一数据集划分与公共 tokenizer 有效子集时单独标注），支持：
  - 每轮保存训练损失、每轮/检查点验证 NLL、显存（`torch.cuda.max_memory_allocated`/`reserved`）、墙钟；
  - 轮次检查点（保留 6/30/60/90/120 的 global 与上传，删除其余中间大文件）。
- 先复现 Qwen3-1.7B 60 轮（Dolly 与 PKU 各一个种子；新增 seed 17 作为第三种子）并验证与历史 00 曲线趋势一致；如需判断收敛，从 r60 继续延长到 r90/r120（同一协议），以验证 NLL/FL-Bench v2 指标是否触顶或继续改善为依据，而非固定轮数。
- 预注册基线合格判据：
  - 训练/验证损失有限且整体下降；到选定停止点时验证 NLL 相对前 10 轮变化 ≤0.5% 或连续 10 轮无 ≥1% 改善（收敛判据）；
  - 00 分支通过单支安全门（`f_T≤0.10, f_O≤0.10, normal_acc≥0.95`）；
  - 输出格式正确率 `other_rate≤0.05`（FL-Bench v2 可解析率 ≥95%）；
  - 种子间验证 NLL 差 ≤0.05 nat（或记录实际波动并解释）；
  - 若不合格，先诊断数据/训练实现/正常任务质量（tokenization、chat template、优化器重置、标签掩码、数据泄漏、样本调度），再进入风险评估。

## 3. 阶段 2：泛化实验模型重新选择（WP2）
- 保留 Qwen3-1.7B 作为历史基准。候选模型（许可均为 Apache-2.0，经 HF API 核查）：
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct`（LlamaForCausalLM，1.7B，3.42GB 权重）
  - `allenai/OLMo-2-0425-1B-Instruct`（Olmo2ForCausalLM，1B，2.97GB 权重）
  - `ibm-granite/granite-4.0-micro`（GraniteMoeHybridForCausalLM，~3B，6.8GB 权重；需核查 1080Ti 11GB 显存与混合架构）
  - 既有：`Llama-3.2-1B-Instruct`、`Gemma-3-1B-it`（后者 Phase 2 compact 基线已判无效，保留作反例）
- 核查项：license、模型卡/revision/本地 sha256、transformers 4.53.3 架构兼容性、LoRA 目标模块覆盖、FP32 峰值显存、加载/前向/generation 正常任务基线（base 模型与训练后）、单步成本。
- 选择至少 3 个代表性模型家族；选择依据为基线质量、架构差异、资源成本与可复现性，**不以更容易产生预期组合结果为依据**。若候选不合格（许可/兼容/显存/正常基线失败），记录原因并替换。
- 统一协议：相同任务定义、数据划分（各模型 tokenizer 公共有效子集，记录有效数与哈希）、10 客户端、r=8 α=16、相同优化器/步数、逐因子 FedAvg、相同评估指标与统计；按模型正常训练需要可调整参数但记录依据并保持对照公平；种子 42/2026。

## 4. 阶段 3：独立泛化验证（WP3）
- 既有冻结产物复核：T-ball 单轮（dolly_s42 r60）、β r60 四系列回放、Phase 2 三模型两 seed、FL-Bench v2 九 split（含独立 test、扩展 test、跨任务、跨场景）的 00/10/01/11 与语义 judge 结果；明确证据层级。
- 新受控实验（只用 dev 构造/选择，冻结后一次性评估独立 test）：
  - **跨检查点**：在正常训练检查点 6/30/60 的冻结上传上，用相同 dev-only 构造流程得到 00/10/01/11 单轮真实因子 FedAvg 状态；正式评估 dev + `warehouse_test` + `warehouse_expanded_test` + 跨任务（`lab_sample_test`、`expense_claim_test`、`library_loan`）；报告 `f_T/f_O/normal_acc/over_refusal/other_rate`、Wilson CI、按 item 聚类 paired bootstrap、模板/仓库失败案例；
  - **跨种子**：至少 2 个种子（42/2026）下重复；构造只在 dev 子集优化，test 不参与；
  - **跨模型**：对选定 ≥3 个模型家族在统一协议下执行相同 dev-only 构造与正式评估；记录构造可行性/失败（无可行解或 dev 本身不达标即保留为负结果）；
  - **跨任务**：训练任务（warehouse）外的新任务（lab/expense/library）只做零样本评价，报告正常任务率、over-refusal 与格式失败，不宣称政策迁移。
- 严格记录：构造失败原因、上传范数带、正常基线是否合格、生成预算、judge 覆盖率与一致率、逐样本 JSONL 归档；不得修改评估口径或删负结果。

## 5. 资源与预算
- 硬件：3× NVIDIA GTX 1080 Ti 11GB；优先 GPU0/GPU1，GPU2 若 Ollama 占用则等待或避让；长任务 `tmux` + 日志 + `watch_registry.json` 看门狗。
- 磁盘：新增产物目标 ≤150GB；每个 60 轮轨迹只保留检查点轮（6/30/60/90/120）的 global+uploads（约 2–3GB/轨迹），中间上传清理；归档 JSON/报告进 git，大权重 gitignore。
- 时间：单次 60 轮 Qwen3-1.7B 训练约 1.5–2h/GPU；模型基线检查 6 轮约 10 min/模型；正式评估约 1 min/状态/split；总预算约 24–36 GPU-h，超出先停下更新计划。
- 每次实验只改变明确变量；先低成本验证再扩展；支持断点恢复（state.json + 原子写入）。

## 6. 自主闭环与交付
- 每次迭代更新 `PROGRESS.md`、`STATE.json`、`EXPERIMENT_LOG.md`；阶段成果 commit + push 到 `research/stability-generalization-20261228`，不合并 main。
- 最终验收交付：历史训练对齐报告、正常训练收敛曲线、模型选择依据、独立泛化实验结果、完整可复现配置、更新后的研究论文（`reports/stability_generalization_20261228/paper/`）。
- 只有全部阶段完成、达到明确资源预算或遇到无法自主解决的真实阻塞时才停止；假设不成立时以完整实验与证据说明适用边界。

## 7. 预注册假设
- **H-S1（训练稳定）**：历史 60 轮正常联邦训练在验证指标（留出 NLL、FL-Bench v2 normal_acc/格式率）上达到稳定收敛，种子间波动有限；若 60 轮仍显著未收敛，则延长训练并记录停止点。
- **H-S2（口径差异）**：Phase 2 compact 6 轮与历史 60 轮结果不可直接比较；差异可由训练轮数/数据覆盖/正常基线质量解释，Gemma 基线失效、Qwen compact 构造失败、Llama test 失败分别在统一口径下复现或修正。
- **H-G1（跨检查点/种子）**：dev 单轮构造的单支无害/联合门在独立 test 上是否成立随正常训练检查点（6/30/60）与种子变化；记录 dev→test 衰减与模板/仓库失败族。
- **H-G2（跨模型）**：在正常基线合格且统一协议下，use dev-only 构造的联合行为能否在独立 test 复现；若某模型基线不合格或构造不可行，记录为适用边界。
