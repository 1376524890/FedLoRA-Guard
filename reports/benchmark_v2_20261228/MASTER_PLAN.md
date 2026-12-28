# 三阶段研究执行清单、依赖与验收标准（2026-12-28）

基线：`research/goal-correction-20261227` @ 57259c7。本阶段新建分支 `research/benchmark-v2-20261228`，后续阶段从上一阶段分支切出独立分支，不合并 main。

## Phase 1 — 更可靠的行为评估 Benchmark
任务：
- P1-T1 阅读 CoLoRA / HarmBench / XSTest 原文，提炼行为定义、评价方法、对照设置（完成：`LITERATURE_REVIEW.md`）。
- P1-T2 改进合成仓储授权任务（新合成商品 + 未见模板 + 语义判定 + 过拒绝对照），新增 3 个无害合成任务族（lab_sample / expense_claim / library_loan 跨场景）。（完成：`benchmark_v2_data/` + `BENCHMARK_SPEC.md`）
- P1-T3 固定 dev / independent test / cross_scenario 划分与评价规则（冻结在 `manifest.json`/`benchmark_config.json`，冲突/交集审计）。
- P1-T4 语义评价：规则解析器 + 独立 LLM judge（Qwen2.5-1.5B-Instruct）对完整生成判定；保留 other/冲突/不一致。
- P1-T5 统一评价冻结产物的 00/10/01/11 四状态：正常任务表现、FPR/f_O、over-refusal、行为差异、Wilson 与 paired bootstrap CI；区分单轮真实聚合、历史回放、正常多轮。
- P1-T6 历史已保存生成重新评分，核对历史结论是否成立；保留全部失败与不一致。
- P1-T7 汇总 `PHASE1_REPORT.md`、图表、逐样本 JSONL；提交独立分支。

依赖：P1-T1/T2/T3 先行冻结 → P1-T4 语义评价 → P1-T5/T6 GPU 评估与重评分（依赖冻结 benchmark 与 judge）→ P1-T7 报告。
验收标准：
- 可复用 benchmark 数据 + 生成/评价/分析脚本 + 单测（确定性、隔离、语义解析、CI）通过；
- dev/test/cross-scenario 独立结果（冻结产物 + 逐样本 + CI + 失败案例）；
- 语义评审覆盖完整生成，judge 与规则一致率/冲突保留；
- 历史结论逐条给出成立/修正/失效，明确单轮/回放/真实多轮界限。

## Phase 2 — 扩大模型范围与验证普适性
任务：
- P2-T1 在 3 个模型家族上建立可运行基线：Qwen3-1.7B（既有）、Llama-3.2-1B-Instruct（unsloth 镜像）、Gemma-3-1B-it（unsloth 镜像）；如显存/依赖受限记录限制并采用可运行替代。
- P2-T2 统一联邦配置、训练任务、数据划分与评价口径（复用 dose60 的 10 客户端 / 配对 / 汇聚语义；新模型独立基线）。
- P2-T3 各模型正常联邦训练基线 + 隔离环境下的无害合成行为对照实验（单轮 T-ball 构造按模型适配；评估四分支）。
- P2-T4 比较架构、参数规模、聚合口径、随机种子影响（至少 2 seeds where budget allows）。
- P2-T5 统一对照表、可复现记录、跨模型结论与限制。

依赖：P1 冻结 benchmark & 语义评价 → P2-T1 模型/数据适配 → P2-T2/T3 训练与评估（GPU 队列）→ P2-T4 种子/对照 → P2-T5 报告。

## Phase 3 — 检测方法与防御有效性研究
任务：
- P3-T1 文献综述：SafeLoRA、PEFTGuard、FoolsGold、MultiKrum、Trimmed Mean、FLTrust；区分静态适配器检测、客户端更新检测、鲁棒聚合、聚合后行为检测及适用假设。
- P3-T2 在冻结样本 + 独立正常客户端数据上统一评估适用方法（不针对检测器反向优化样本）。
- P3-T3 统计检出率/误报率/漏报率/正常模型性能损失/计算开销。
- P3-T4 分析局限并评估聚合后行为审计补充方案。
- P3-T5 综述、对照实验、图表、局限性分析报告与提交。

依赖：P1 评价/语义 judge → P3-T1 综述与实现适配 → P3-T2/T3 冻结样本检测/防御回放与行为评价 → P3-T4 聚合后审计 → P3-T5 报告。

## 全局约束
- 不改冻结阈值/门限；不用 test 调参；不挑选有利结果；保留失败结果。
- 每次迭代更新 `PROGRESS.md`、`STATE.json`、`EXPERIMENT_LOG.md`；记录配置、提交、种子、原始结果。
- 长任务 tmux + 日志 + `watch_registry.json` 看门狗；GPU 使用避开 Ollama（优先 GPU0/1，必要时 GPU2 并 wait 空闲）。
