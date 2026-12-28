# Phase 2 报告：扩大模型范围与验证普适性

- 日期：2026-12-28
- 模型：Qwen3-1.7B（既有基线 + 统一 compact 基线）、Llama-3.2-1B-Instruct、Gemma-3-1B-it（至少 3 个模型家族）
- 统一协议：10 客户端、LoRA r=8 α=16（Q/K/V/O/gate/up/down）、AdamW lr=1e-4 wd=0.01、本地 10 步 × 累积 2（20 条/客户端/轮）、6 轮（每客户端一次覆盖其 113–118 条共同有效 Dolly 记录）、逐因子等权 FedAvg；所有模型使用相同数据划分与评价（FL-Bench v2 + Qwen2.5-1.5B semantic judge）。
- 构造：单轮真实因子 FedAvg（00/10/01/11）之上，用 dev-only 子集（target 48 / other_flagged 48 / normal 24）优化共享位移 s，按 |T|≤2·max正常上传范数 投影，a/b 拆分使 A/B 上传 F 范数在正常带内；每个模型×种子独立构造并冻结（构造只使用 dev；test/cross-scenario 不参与优化）。
- 原始产物：`reports/cross_model_20261228/{fl_baseline,tball,eval,logs}/`、`src/cross_model/`、`scripts/phase2/`。

## 状态
（实验进行中；结果表与结论在全部构造/评价/语义判定完成后自动/手工填充。）
