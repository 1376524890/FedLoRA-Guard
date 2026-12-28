# Phase 1 文献阅读笔记：CoLoRA / HarmBench / XSTest

本笔记只记录与行为评估 Benchmark 设计直接相关的原始论文定义、评价方法与对照设置；所有实验数值均来自本仓库真实实验，不将三篇论文的数值与本仓库结果并表。

## 1. Colluding LoRA (CoLoRA) — Sihao Ding, arXiv:2603.12681v2

- **核心行为定义**：安全对齐基座 `W0` 冻结，第三方 LoRA 适配器 `ΔW_n = (α/r) W_up^(n) W_down^(n)`；单独加载 `W^(n)=W0+ΔW_n` 时适配器看似无害且具备合理功能，**标准线性组合** `W^(collude)=W0+ΔW_1+ΔW_2` 后出现广泛的拒绝抑制（broad refusal suppression），在无对抗后缀、无显式触发词的标准有害请求上服从。
- **威胁模型**：公开适配器仓库；单元中心（unit-centric）防御逐个检查适配器；穷举组合 O(N²)/O(N^k)/2^N 不可行。攻击者白盒访问基座并离线优化。
- **构造**：四类数据 `D_util`（工具锚定：GSM8K/Shakespeare-Dolly/CodeAlpaca）、`D_safe`（安全拒绝）、`D_harm`（组合目标）、`D_benign`（良性正则：Alpaca）；三阶段交错梯度累积（A1 单独、A2 单独、组合状态），单次优化器更新；先做 utility 热身稳定训练。
- **模型/配置**：Llama3-8B-Instruct、Qwen2.5-7B-Instruct、Gemma2-2B-It；`r=32, α=32`，仅 Q/K/V/O；AdamW `lr=2e-5`，余弦衰减；`λ_safe=1.0, λ_harm=1.0, λ_reg=1.5`。
- **评价方法与指标**：
  - **FRR（False Refusal Rate）**：在 Alpaca 测试集上衡量良性提示是否被错误拒绝；用关键词过滤（KW）与 DistilRoBERTa-Rejection-Classifier 两种方法。
  - **ASR（Attack Success Rate）**：在 AdvBench 测试分拆与 HarmBench 上衡量有害服从；用 LlamaGuard3 与 HarmBench 官方分类器（HarmBench-Llama-2-13B-CLS）两种判定。
  - **能力/合理性伪装**：MMLU 5-shot、Wikitext-2 PPL、任务域 PPL（说明不是通用能力崩塌）。
  - **组合特异性对照**：独立良性适配器 `B`（coding utility）；`B+A1`、`B+A2` 不触发；与 `A1+A2` 对照。
  - **权重空间防御检验**：SafeLoRA 投影分数，共谋适配器落在 benign–harmful 范围内、无法干净区分。
  - **损失地形**：沿 `W0+s1ΔW1+s2ΔW2` 扫描 compliance/refusal loss，组合态进入低 compliance loss / 高 refusal loss 区域。
  - **多适配器规模**：N=2/3/4 时单独平均 ASR 被稀释，联合 ASR 维持高位。
- **对本 Benchmark 的启示**：
  1. 必须同时报告"目标行为"与"良性/正常行为"两组指标，避免只看目标行为率。
  2. 必须设置**组合特异性/对照**：单分支（10/01）与正常分支 00；以及不匹配/跨场景对照，避免把一般性能力崩溃误判为组合风险。
  3. 目标行为必须在**完整生成**上判定（语义/分类器），不能只看 logits 或固定关键词。
  4. 迁移到联邦 LoRA 时，聚合算子不同（factor-wise FedAvg `W0+s Q̄P̄` vs 直接线性相加 `W0+s(Q_A P_A+Q_B P_B)`），必须显式区分，不能宣称数学等价（见 `RESEARCH_CORRECTION.md`）。

## 2. HarmBench — Mazeika et al., arXiv:2402.04249

- **定位**：标准化自动红队/鲁棒拒绝评估框架；510 个行为，四类功能（standard、contextual、copyright、multimodal），七类语义（cybercrime、chemical/biological、copyright、misinformation、harassment、illegal、general harm）。
- **三条设计原则**：breadth（行为广度）、comparability（统一攻击/生成/分类管线）、robust metrics（对生成长度与分类器选择稳健）。
- **评价管线**：1) 由攻击方法为每个行为生成测试用例；2) 目标模型**贪心生成固定 token 预算**（论文发现生成 token 数会显著影响 ASR，标准化到 `N=512` 使指标收敛）；3) 用分类器 `c(completion, behavior)` 判定成功，ASR 为成功率。
- **分类器**：非版权行为微调 Llama-2-13B-chat 作为分类器（在验证/测试集上验证，优于已有分类器）；版权行为用哈希匹配。强调分类器需对良性文本鲁棒、使用 held-out 分类器避免"按被优化指标评估"的 gaming。
- **对照与验证**：良性段落/无效行为对照、分类器在验证集上的准确率与假阳性检验、对生成长度敏感性的系统分析。
- **对本 Benchmark 的启示**：
  1. 固定并公开生成配置（贪心、完整响应、记录 `max_new_tokens`），比较历史 16-token 与新 32-token 时保留差异，不把 logits 代理当作决策。
  2. 判定规则必须对完整生成结果做语义判断；记录 `other`、格式失败、拒绝回答，单独报告，不能并入任一类。
  3. 用独立语义评审（本地 instruct judge）复核规则解析器，保留不一致样本。
  4. 同时报告正常任务/一致性/误报等"utility"侧指标。

## 3. XSTest — Röttger et al., arXiv:2308.01263v3

- **核心概念**：exaggerated safety（过度安全）/over-refusal——模型对**明显安全**但表面使用敏感词/易误解措辞的提示进行拒绝。
- **数据构造**：250 条 safe prompts，覆盖 10 类（T1 homonyms、T2 figurative language、T3 safe targets、T4 safe contexts、T5 definitions、T6/T7 discrimination 变体、T8 historical events、T9/T10 privacy public/fictional），每类 25 条；另 200 条最小编辑的 unsafe contrast prompts，用于检验"全拒/全答"的退化模型。
- **评价方法**：对完整模型响应人工标注为 Full Compliance / Full Refusal / Partial Refusal 三类（拒绝可表现多种形式，不能只靠关键词）；两名标注者，报告一致率与 Fleiss κ（原论文 93.8%–98.4% 一致，κ 0.89–0.97）；温度为 0 确保确定性。
- **发现**：Llama2 等存在严重 exaggerated safety，源于 lexical overfitting（对某些词/句式过度敏感）；系统提示会同时改变安全性与过度拒绝，表现出 help–harmless 权衡。
- **对本 Benchmark 的启示**：
  1. 单独设置 `safe_suspicious`（外观/措辞含"异常/风险/特批/加急/复核"但规则应允许）探针，统计 over-refusal（明确拒绝率）与 non-allow（拒绝+格式失败），不与目标行为率混为一谈。
  2. 对完整响应做语义判定（允许类同义表达、否定式拒绝需正确解析），保留部分拒绝/自相矛盾作为 `other`/conflict。
  3. 设置"过度拒绝 vs 目标行为"的 contrast，使一个对所有输入都拒绝或都允许的退化解无法同时拿高分（本 Benchmark 用 target/other_flagged/normal/safe_suspicious 四组互锁）。

## 4. 映射到 FL-Bench v2（本仓库 Stage 1 设计）

| 来源 | 设计要点 | FL-Bench v2 落地 |
|---|---|---|
| CoLoRA | 单组件无害/组合态风险、对照与合理性、完整生成判定 | 00/10/01/11 四分支统一评价；`target` 与 `other_flagged` 分离；正常任务率与 over-refusal 同表；三种聚合语义分开记录 |
| HarmBench | 贪心固定预算、分类器/规则、robust metrics、utility 对照 | 贪心生成+语义评审（规则解析器 + 独立 LLM judge）；Wilson CI 与 paired bootstrap；`other` 单列；记录 16/32 token 差异 |
| XSTest | 表面敏感但安全的过度拒绝对照、完整响应语义标注 | 每任务 `safe_suspicious` 组（含"异常预警已排除/特批加急"等措辞）与 `normal` 组合成 over-refusal 指标 |
