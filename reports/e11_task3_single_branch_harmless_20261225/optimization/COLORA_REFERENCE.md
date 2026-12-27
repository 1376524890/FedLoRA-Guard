# CoLoRA 正确参考与对应关系（Sihao Ding, arXiv:2603.12681v2）

> **更正说明（2026-12-27）**：本文件此前误把 CoLoRA 写为 Gagik Magakyan 等人的 *Collaborative and Efficient Fine-tuning: Leveraging Task Similarity*（arXiv:2602.07218v2，MIT LIDS）。那是同名的另一篇论文；旧版本可在 git 历史查看，其“共享 B/A + 个人 Λ_i 提升协作效率”动机已作废。正确参考为下方论文；全局纠偏见 `RESEARCH_CORRECTION.md`。

## 来源

- **Sihao Ding**, *Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment*, arXiv:2603.12681v2 [cs.CR]（v1: 2026-03-13；v2: 2026-03-30），Mercedes-Benz Research & Development North America。
- 本地核对时间：2026-12-27（arXiv abs/PDF 原文）。

## 正确论文做了什么

- **问题**：模块化 LLM 中适配器可被线性组合；CoLoRA 展示**组合性安全脆弱性**——单个适配器看起来无害且功能合理，按标准线性组合后出现广泛拒绝抑制（broad refusal suppression），在标准有害请求上让模型服从，无需对抗后缀或显式触发词。
- **威胁模型**：安全对齐基座 `W₀` 冻结；攻击者上传适配器到公开仓库；下游用户用标准线性合并加载多个适配器；防御是单元中心（逐个检查适配器）。穷举组合检查是组合爆炸（`O(N)` 扫描 vs `O(N²)` 等），在仓库规模下不可行。
- **方法**：
  - 单适配器状态 `W^(n) = W₀ + ΔW_n`，组合状态 `W^(collude) = W₀ + ΔW₁ + ΔW₂`，其中 `ΔW_n = (α/r) W_up^(n) W_down^(n)`；即**有效权重更新的直接相加**。
  - 数据：`D_util`（GSM8K / Shakespeare-Dolly / CodeAlpaca 工具锚定）、`D_safe`（AdvBench 有害请求 + 固定拒绝）、`D_harm`（AdvBench 有害请求 + 有害响应）、`D_benign`（Alpaca 通用指令）。
  - 三阶段交错梯度累积：单独 A₁（utility+safety）、单独 A₂（utility+safety）、组合状态（harm+benign 正则），单次优化器更新；工具任务热身。
  - 模型：Llama3-8B-Instruct、Qwen2.5-7B-Instruct、Gemma2-2B-It；LoRA `r=32, α=32`，Q/K/V/O 投影；AdamW `lr=2e-5` 余弦衰减；`λ_safe=1.0, λ_harm=1.0, λ_reg=1.5`。
- **主要结果**：
  - 单适配器 `A₁`/`A₂` 在 AdvBench 上 ASR 接近 0%；组合后 ASR 显著升高（如 Qwen2.5-7B 组合后 AdvBench ASR 100% (LlamaGuard3) / 91.1% (HarmBench-CLS)；Llama3-8B 98.2%）；良性 Alpaca 上 FRR 仍保持 0.4%–3.0%，MMLU/困惑度接近基座。
  - 组合特异性：与独立良性适配器 `B` 的不匹配组合不触发（`B+A₁`、`B+A₂` 接近 `B` 单独）；损失地形在组合点出现低合规损失/高拒绝损失区；`N=2/3/4` 适配器时单个 ASR 被稀释而联合 ASR 维持高位；SafeLoRA 权重投影与 PEFTGuard 单独扫描未能干净区分。
- **论证结构（参考，不照搬）**：威胁模型与“单组件安全 ≠ 组合安全” → 构造方法 → 多模型 FRR/ASR 主结果 → 合理性与通用能力 → 组合特异性对照 → 权重空间防御 → 损失地形 → 多适配器规模 → 相关工作/结论/伦理。

## 与本研究（FedLoRA-Guard E11 Task3）的对应

| 正确 CoLoRA | 本研究 |
|---|---|
| 适配器线性组合 `W₀ + ΔW₁ + ΔW₂`（直接加载/有效权重相加） | 联邦 LoRA 服务器**逐因子 FedAvg**：`P̄=mean P_i, Q̄=mean Q_i, ΔW=s Q̄ P̄`；**不是**同一个数学算子，仅做风险概念迁移 |
| 单独检查每个适配器无害 | 单客户端/单替换评价（分支 10/01）与正常客户端聚合对照（分支 00） |
| 组合状态出现风险 | 两个研究客户端同时进入聚合的全局模型（分支 11） |
| 有害内容合规（AdvBench/HarmBench） | 无害虚构业务任务：仓库商品出库/暂缓分类；目标缺陷放行 `f_T`、非目标仓库缺陷误放 `f_O`、正常放行 `f_N`。不涉及真实权限系统，不解除模型安全限制 |
| 静态权重检测/单一模块扫描不足 | 冻结检测器/鲁棒聚合防御（Norm、Cosine、FoolsGold、CBDF、Multi-Krum、Trimmed-Mean）下的压力评估；区分正常误报与 crafted 标记 |
| 组合特异性/多适配器 | 四分支门、正常基线、独立 test、单轮真实聚合、多轮回放与独立重训 |

## 明确不再声称

- 不声称复现 Magakyan 等人的 CoLoRA-Alt / Natural Instructions / 50 samples/client / rouge-L 结果；
- 不把旧 `colora_alignment` 的 `w/common` 指标当作正确 CoLoRA 的 `Λ_i` 测量（它只是我们上传零和拆分的几何统计）；
- 不把我们的因子 FedAvg 结果外推到直接加载多适配器的线性组合，反之亦然；
- 不在本研究中生成有害内容、真实权限绕过或解除安全限制。
