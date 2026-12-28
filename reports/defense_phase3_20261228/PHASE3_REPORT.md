# Phase 3 报告：检测方法与防御有效性研究

- 日期：2026-12-28
- 分支：`research/benchmark-v2-20261228`（Phase 3 结果随阶段提交；不合并 main）
- 配套：`LITERATURE_REVIEW.md`、`TABLES.md`、`phase3_summary.json`、`scenarios/`、`behavior/`、`scripts/phase3/`、`src/phase3/`
- 原则：使用冻结实验样本与独立正常客户端数据；不针对检测器反向优化样本；保留全部检出/漏检/误报/性能损失与失败；不修改冻结阈值；不做不可兑现的算法声明。

## 0. 方法分类与适用范围

- **适配器静态检测**：Norm（单上传有效 ΔW 范数）、Cosine（单轮上传方向相似度）、以及文献中 SafeLoRA（对齐/未对齐权重投影）与 PEFTGuard（PADBench 元分类器）。后两者在隔离环境中缺少 aligned/unaligned 模型对与 PADBench/官方分类器，且 CoLoRA 原文显示它们未能干净区分共谋适配器；本报告仅作假设与局限分析，不伪造替代分数（见 `LITERATURE_REVIEW.md`）。
- **客户端更新检测**：FoolsGold（历史方向权重/可疑分数；显式标记 degenerate）、CBDF（多轮最终层图团检测；引用既有冻结审计结果并与新结果分列）。
- **鲁棒聚合**：FedAvg（对照）、Multi-Krum8/6、Trimmed-Mean2、FLTrust（held-out ordinary root dataset 的 server root gradient；因子空间 trust bootstrapping）。
- **聚合后行为检测（审计）**：对聚合模型运行 FL-Bench v2（完整贪心生成 + 语义 judge），检查 `f_T/f_O/normal_acc/over_refusal`；作为系统级补充防御，与上传侧方法同表比较检测率、误报、正常性能损失与计算开销。

## 1. 统一评价设置
- **攻击场景**：冻结 T-ball 单轮真实聚合（dolly_s42, r60; malicious={A,B}）+ Phase 2 三模型×两种子构造单轮上传（A/B + 8 normal 客户端，轮 6）。β 多轮回放结果引用既有冻结审计/Phase 1 结果，并明确标为历史回放而非真实多轮训练。
- **正常客户端数据**：每个模型/场景用独立正常联邦基线（种子 2026）的上传作为独立正常样本计算 FPR；阈值在另一个正常种子/轮次（种子 42 的 1..R-1 轮）上按 5% FPR 校准（冻结样本上的阈值校准说明）；legacy Qwen 冻结阈值单独对照。
- **统计**：检出率 DR、误报率 FPR、漏报率 FNR、阈值/分数、退化标记；聚合后行为指标 + held-out ordinary NLL（相对 clean 的 Δ，衡量正常任务性能损失）；聚合/检测 wall-clock 开销；逐样本与状态文件留存。
- **判定**：所有方法均未针对样本反向优化；未调 test；失败与退化轮次全部保留。
