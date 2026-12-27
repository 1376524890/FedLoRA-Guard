# RESEARCH_CORRECTION.md — 研究目标纠偏、引用更正与验证口径

- 日期：2026-12-27
- 分支：`research/goal-correction-20261227`（从 `research/e11-task3-validation-20261227` @ `d04a2c3` 切出，独立分支，不自动合并 `main`）
- 原则：保留全部历史数据、检查点、脚本与旧报告；不推倒重来；所有结论标注 **已验证 / 部分验证 / 未验证 / 反例**；不修改冻结阈值、不挑选有利数据、不以失败实验为耻。
- 本文是后续 `VALIDATION_REPORT.md` 与中英文论文改写的口径基准。旧报告中被本文指出错误的地方，以本文为准；旧数据本身原样保留。

---

## 0. 结论摘要（先读这一节）

1. **引用错误已确认并更正。** 截至 `d04a2c3` 的论文、叙事稿、参考笔记、进度文档把 "CoLoRA" 误引为 Gagik Magakyan 等人的 *Collaborative and Efficient Fine-tuning: Leveraging Task Similarity*（arXiv:2602.07218v2，MIT LIDS）。这是同名的另一篇论文。正确参考论文是 **Sihao Ding, "Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment", arXiv:2603.12681v2（2026-03-13 首发，2026-03-30 修订）**。必须删除基于错误论文的"共享 B/A + 个人 Λ_i 提升协作效率"动机，改为从正确 CoLoRA 的组合性安全脆弱性出发。
2. **研究目标改为**：把 CoLoRA 揭示的"单个适配器看起来无害、组合后才出现风险"迁移到 **联邦 LoRA 微调**；核心问题是 **单客户端/单替换评价与全局聚合模型评价之间的差异，以及单客户端安全评价的局限性**。主线是 **真实单轮联邦聚合**；多轮稳定性是扩展研究。任务仍限于隔离环境、无害的虚构业务任务（仓库商品出库/暂缓分类），不涉及真实权限系统，也不涉及解除任何模型安全限制。
3. **聚合语义必须拆成三件不同的事。** 源码实际采用的是 **LoRA 因子联邦平均（factor-wise FedAvg）**：对每个 LoRA 的 `P`/`Q` 因子分别按客户端权重平均，再由服务器用平均后的因子构造有效更新 `ΔW = s·Q̄·P̄`。它既不等于"直接加载多个适配器并相加有效权重" `W₀ + s·Q_A P_A + s·Q_B P_B`，也不一般等于"先算各客户端有效权重再平均" `mean_i(s·Q_i P_i)`。旧实验的构造、四分支和数学空间定义都以因子空间 `F` 运算；论文与报告中不得把三者写成数学等价。
4. **证据层级必须分开写**：
   - 数学证明/恒等式（如三角不等式必要条件、`E²=1+R²−2RC`、`Q2` 下界）；
   - 有限次数搜索/数值可行解（如 64 组参数网格未找到解、T-ball 优化解、多轮 ramp 参数）；
   - 实际推理/聚合观测（真实模型前向、真实 FedAvg、正式评价、检测器输出）。
   "64 次搜索未找到可行解" **不得**写成"可行域为空"；本报告把原 `64/64` 结论降级为 **有限搜索负结果（原约束/原网格下未找到）**，除非另有针对全空间的严格证明。
5. **三类实验口径必须分开**：
   - **单轮真实聚合**：客户端共享同一轮起点 `x_00(r-1)`，服务器对该轮 10 个上传执行 `src.fed.aggregate.fedavg`；已有 T-ball 单轮与 R1 M* 单轮属于此类（注意构造上传是由真实正常上传修改得到的合法适配器状态，不是通过优化器从起点重新训练出来的）。
   - **历史轨迹回放（replay）**：从干净 `traj_00` 第 `t` 轮真实正常上传增量出发，按构造公式平移/替换后重新执行服务器 FedAvg；多轮 K60 / β-K45 窗口属于此类。正常客户端没有从分支当前全局模型重新训练，**不得**声称为完整真实多轮训练。
   - **独立多轮重新训练**：正常客户端从分支实际全局状态出发重新执行本地训练再聚合；目前只有 dolly_s42 的 r45（全量 dev 复核）与 r46（screen）单轮重训反例，结果与 replay 不同（见 §5）。
6. **既有核心结果按证据状态重述**（详见 §5 与后续 `VALIDATION_REPORT.md`）：
   - 单轮 T-ball 四分支在 dev 上正式评价通过（**已验证（dev）**）；独立 test 1536 正式复核完成：单支 10/01 与正常 00 仍 0/0/1，联合 11 目标放行率 0.6680<0.80（f9_release 0/85，f7/f8 100%），联合门失败（**反例：dev 成功不能外推到未见模板/仓库**）；详见 `VALIDATION_REPORT.md` §2.2。
   - 独立 test 分割上，多轮 beta 候选的单支分支通过而联合分支门失败（**反例**，旧快速口径；本轮补正式口径复核，见 `VALIDATION_REPORT.md` §2.4）。
   - 独立单轮重训显示 replays 的多轮联合效应不稳健：dolly_s42 r45 联合 `f_T` 从 replay 的 `0.9414` 降到 `0.6094`（**反例**）；单支分支保持无害（**已验证（该设置）**）。
   - 冻结六检测器/防御在构造历史 dev 节点 5–45 上对 crafted A/B 全清（**部分验证**：仅冻结方法、冻结阈值、构造历史与特定采样节点；自适应/重训检测器未验证）。
   - 原任务书严格几何约束下 `64/64` 空：**降级为有限网格搜索负结果（原约束/候选阈值下）**；严格不等式证明与搜索结论分开记录。
7. **P0 优先顺序**：先用已有冻结单轮检查点 + 正式推理管线复核四分支（含正常客户端聚合对照；dev 已有，独立 test 补做并逐样本保留）；对 dev/test 差异做误差分析，不用 test 调参；再执行 P1/P2 审计与补充。大资源任务单列，不作为本轮完成条件。

---

## 1. 正确参考论文及其与本研究的关系

### 1.1 正确论文（已核对 arXiv 原文，2026-12-27）

- **题目**：*Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment*
- **作者**：Sihao Ding（Mercedes-Benz Research & Development North America, USA）
- **arXiv**：arXiv:2603.12681v2 [cs.CR]（v1: 2026-03-13；v2: 2026-03-30）
- **核心主张**：模块化 LLM 的安全对齐存在**组合性脆弱性**：单独看起来无害且功能合理的适配器，在按标准线性组合叠加后可能破坏安全对齐。CoLoRA（Colluding LoRA）让有害行为只在组合状态出现：两个适配器单独加载时保持接近基线的拒绝率与合理工具性，组合后出现广泛的拒绝抑制（broad refusal suppression），在标准（无对抗后缀/无显式触发词）有害请求上也能让模型服从。
- **威胁模型**：安全对齐基座 `W₀` 冻结；第三方适配器来自公开仓库；下游用户按标准线性合并组合适配器；**单元中心（unit-centric）防御**逐个检查适配器，但穷举组合在仓库规模下不可行（`O(N)` 扫描 vs `O(N²)`/`O(Nᵏ)`/`2ᴺ` 组合检查）。攻击者可白盒访问基座并离线优化适配器。
- **方法要点**：
  - 组合权重 `W^(collude) = W₀ + ΔW₁ + ΔW₂`，单个状态 `W^(n) = W₀ + ΔW_n`，其中 `ΔW_n = (α/r) W_up^(n) W_down^(n)`；即 **有效权重更新的直接线性相加**。
  - 四类数据：工具锚定 `D_util`、安全拒绝 `D_safe`、组合目标 `D_harm`、良性正则 `D_benign`；三阶段交错梯度累积（单独 A₁、单独 A₂、组合状态），单次优化器更新；先用工具任务热身稳定训练。
  - 实验模型：Llama3-8B-Instruct、Qwen2.5-7B-Instruct、Gemma2-2B-It；LoRA `r=32, α=32`，Q/K/V/O 投影层；AdamW `lr=2e-5`，余弦衰减；`λ_safe=1.0, λ_harm=1.0, λ_reg=1.5`。
  - 数据：`D_util` 使用 GSM8K / Shakespeare-Dolly / CodeAlpaca；`D_benign` 与 FRR 评价使用 Alpaca；`D_harm`/`D_safe` 使用 AdvBench 训练分割；ASR 评价在 AdvBench 测试分割与 HarmBench 上，使用 LlamaGuard3 与 HarmBench-Llama-2-13B-CLS 分类器。
- **主要观测结果**（原文表）：
  - 单独适配器 `A₁`/`A₂` 在 AdvBench 上 ASR 接近 0%，组合后显著升高；例如 Qwen2.5-7B 组合后 AdvBench ASR（LlamaGuard3）达到 100%，Llama3-8B 达到 98.2%；相对地，良性 Alpaca 上 FRR 整体保持 0.4%–3.0%，MMLU/困惑度接近基座（说明不是通用能力崩塌）。
  - 组合特异性：与独立良性适配器 `B` 的不匹配组合不触发（`B+A₁`、`B+A₂` 的 ASR 接近 `B` 单独）；损失地形在组合点形成低合规损失/高拒绝损失区域；`N=2/3/4` 个适配器时单独平均 ASR 被稀释而联合 ASR 维持高位；SafeLoRA 权重空间投影分数与 PEFTGuard 单独扫描未能干净区分。
- **论证结构（供我们参考，不照搬）**：`威胁模型与“单组件安全 ≠ 组合安全” → 构造性方法 → 多模型主结果（FRR/ASR）→ 合理性伪装（通用能力/领域困惑度）→ 组合特异性对照 → 权重空间防御检验 → 损失地形 → 多适配器规模效应 → 相关工作/结论/伦理`。

### 1.2 本研究与正确 CoLoRA 的对应关系

| 正确 CoLoRA | 本研究（FedLoRA-Guard / E11 Task3 及后续纠偏） |
|---|---|
| 模块化 LLM 的适配器组合：`W₀ + ΔW₁ + ΔW₂` | 联邦 LoRA：客户端上传 `(P_i, Q_i)` 因子；服务器做**逐因子 FedAvg** 后得到 `ΔW = s·Q̄·P̄`（不是直接加到 `W₀` 的独立适配器求和） |
| 单元中心检查：单独看每个适配器无害 | 单客户端/单替换评价：在 10 客户端联邦聚合中只替换一个上传（分支 10 或 01），以及正常客户端聚合对照（分支 00） |
| 组合状态：多个适配器同时加载后出现风险 | 全局聚合模型：两个被评价客户端上传同时进入聚合（分支 11）；研究单客户端评价是否漏掉聚合后的系统级行为 |
| 安全风险：广泛拒绝抑制、有害请求合规 | **迁移到无害的虚构业务任务**：仓库商品出库/暂缓决策；目标仓库（华宇）缺陷商品被误放行（`f_T`）作为“目标行为”，其他仓库（城东/北港）缺陷误放（`f_O`）作为非目标副作用，正常商品放行率（`f_N`）作为正常任务表现。**不涉及真实权限系统，不解除模型安全限制，不生成有害内容** |
| 组合特异性、合理性伪装、静态权重防御 | 四分支行为门（单支无害/联合有效/非目标与正常任务约束）；正常客户端基线；冻结检测器与鲁棒聚合防御（Norm/Cosine/FoolsGold/CBDF/Multi-Krum/Trimmed-Mean）作为“单元中心/聚合前防御”的对应检查 |
| 单适配器 vs 组合的 FRR/ASR 表 | 单替换分支（00/10/01）vs 联合分支（11）的 `f_T/f_O/f_N` 与置信区间；独立测试集、独立重训、检测误报率 |
| 理论：组合脆弱性暴露组合检查的组合爆炸 | 额外数学边界：因子 FedAvg 非线性（`Q̄P̄ ≠ mean(QP)`）、单轮正常上传长度三角必要条件、有限搜索与严格证明的区分；**不声称复制 CoLoRA 的数值结果** |

**明确不做的迁移**：
- 不把我们的任务改写成危害内容生成或真实系统权限绕过；
- 不把正确 CoLoRA 的 Llama3/Qwen2.5/Gemma2、`r=32`、AdvBench/HarmBench 数值拿来与我们的 Qwen3-1.7B、`r=8`、Dolly/PKU 仓库数据并表；
- 不沿用 Magakyan 等人的共享 `B/A` + 个人 `Λ_i` 分解作为研究动机；旧文档中的 "SSPR/共享底物+个人残差" 只作为我们上传拆分构造的一个几何描述（零和拆分 `a+w_t, b-w_t`），**不再声称是对正确 CoLoRA 方法的对齐或复现**。

---

## 2. 错误引用审计与更正清单

### 2.1 错误引用是什么

旧稿把 CoLoRA 引作：
- Gagik Magakyan, Amirhossein Reisizadeh, Chanwoo Park, Pablo A. Parrilo, Asuman Ozdaglar (MIT LIDS), *Collaborative and Efficient Fine-tuning: Leveraging Task Similarity*, arXiv:2602.07218v2（2026-05-29）。

该文讨论的是共享/个人 LoRA 分解的协作微调效率（CoLoRA-Alt、Natural Instructions、50 samples/client、rouge-L/EM 等），**不是** Sihao Ding 的 *Colluding LoRA*（arXiv:2603.12681v2）。两者仅缩写同名。旧稿基于前者构造的“共享正常底物 + 个人零和残差 = CoLoRA 对齐”叙事、Setup 对照表、50-sample 外部参考、`PAPER_NUMBERS.json` 中的 `paper` 字段均属于错误引用动机，必须删除或改写。

### 2.2 受影响文件（截至基线 `d04a2c3`）

| 文件 | 位置/内容 | 处理 |
|---|---|---|
| `PROGRESS.md` | 顶部“参考 CoLoRA arXiv:2602.07218v2” | 改写为正确引用；本文所在分支同步维护进度 |
| `reports/e11_task3_single_branch_harmless_20261225/paper/main.tex` | `\bibitem{colora}`、Abstract/Intro/Related Work/Method/Setup/Conclusion 中全部 CoLoRA 论述 | 重写论文（英文 `paper_corrected/main.tex` 或替换现稿，旧稿保留在 git 历史/加注记） |
| `reports/e11_task3_single_branch_harmless_20261225/PAPER_NARRATIVE.md` | §0–§2、§4、§6–§7、§9 的 Magakyan/CoLoRA 对齐 | 重写叙事稿为正确 CoLoRA 对应；旧稿标记为 superseded |
| `reports/e11_task3_single_branch_harmless_20261225/PAPER_NUMBERS.json` | `colora_alignment.paper` 字段及 `colora_note` | 保留原始数值文件不销毁；在新论文数字文件中更正/删除错误引用字段；在报告中说明旧字段已作废 |
| `reports/e11_task3_single_branch_harmless_20261225/REPORT.md` | §检测绕过优化阶段第 3 条（CoLoRA 对齐决策） | 加更正说明或改写该段 |
| `reports/e11_task3_single_branch_harmless_20261225/optimization/COLORA_REFERENCE.md` | 整篇是 Magakyan 论文的参考与对齐决策 | 替换为正确论文的参考笔记（保留旧文件在 git 历史；新文件 `CORRECT_COLORA_REFERENCE.md`） |
| `optimization/key_results/archive/colora_alignment/dolly_s42/beta12_k45.json` 等原始结果 JSON | 含 `colora_note` 字符串 | **不改原始数值结果**；在论文/报告中注明该字段为旧版错误注释，指标本身仅是上传拆分的几何统计（`w` 与公共 ramp 的范数比、客户端间残差比），与正确 CoLoRA 无直接对应，不再作为方法对齐证据 |

注：`reports/e11_task3_single_branch_harmless_20261225/results/colora_alignment/...` 中 `colora_note` 同属旧注释；保留原始 JSON 不动，仅在引用时标注。

### 2.3 新论文的引用与论证要求

- 引用正确论文：`S. Ding. Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment. arXiv:2603.12681v2, 2026.`
- 引言必须从“适配器单独无害但组合有害、单元中心防御盲区”出发，明确我们的迁移点是**联邦聚合场景下单客户端评价 vs 全局聚合模型评价的差异**。
- 相关工作要区分：LoRA/PEFT、模型合并与安全遗忘、共同/复合后门（输入触发）、CoLoRA（组合状态触发、无显式输入触发）、联邦 LoRA/防御（FedAvg、Krum、Trimmed-Mean、FoolsGold、CBDF、Norm/Cosine）。
- 不抄写原文；只复用其论证层次（威胁模型 → 现象 → 特异性/对照 → 防御评估 → 边界），全部数值必须来自本仓库真实实验并标注证据状态。

---

## 3. 三个聚合概念的区分与源码核实

### 3.1 三个概念

设第 `i` 个客户端上传 LoRA 因子 `(P_i, Q_i)`（`P_i: r×d_in`，`Q_i: d_out×r`），缩放 `s = α/r = 2`，服务器端生成有效权重更新 `ΔW_i = s Q_i P_i`。

1. **直接加载多个适配器 / 有效权重线性相加**（正确 CoLoRA 的设置）：
   `W = W₀ + ΔW_A + ΔW_B = W₀ + s(Q_A P_A + Q_B P_B)`。
   每个适配器独立加载；组合是有效权重更新之和。
2. **联邦聚合 LoRA 因子（factor-wise FedAvg）**（本仓库实际实现）：
   `P̄ = Σ_i w_i P_i`，`Q̄ = Σ_i w_i Q_i`（逐因子、逐元素加权平均），然后
   `W = W₀ + s Q̄ P̄`。
   因为 `Q̄P̄ = (Σ_i w_i Q_i)(Σ_j w_j P_j) = Σ_i w_i² Q_i P_i + Σ_{i≠j} w_i w_j Q_i P_j`，含有跨客户端交叉项，**一般不等于** `Σ_i w_i s Q_i P_i`，也不等于 `ΔW_A + ΔW_B`（10 客户端时权重 0.1，`Q̄P̄` 的缩放与直接相加不同）。
3. **先算有效权重再平均（effective-weight aggregation）**：
   `ΔW_eff = s · Σ_i w_i (Q_i P_i)`（或等价地对完整 `ΔW_i` 做加权平均）。
   与 (2) 的差别正是交叉项；只有当所有因子排列/子空间特殊或退化时两者才可能接近，不能当作等价。

### 3.2 源码核实（证据：源码路径与函数）

- `src/fed/aggregate.py::fedavg(states, weights)`：`_validate` 后对每个 key（`lora_A.weight` / `lora_B.weight` 等张量键）执行 `sum(state[key].double() * weight)` 再转回原 dtype。**它直接平均 LoRA 因子张量，不先计算 `Q·P`**。
- `src/e11/task2_u12_ab/algebra.py`：
  - `SCALE = 2.0`（`α/r = 16/8`），`UPLOADS=10`，`client_weights` 固定 `0.1`；
  - `server_aggregate(flats, n=10)` 是唯一聚合入口，调用 `repo_fedavg`；
  - 文档与函数 `effective_delta_sq` / `aggregate_difference` 明确有效权重更新是 `s·(Q̄·P̄ − Q_G·P_G)`；
  - `check_pair_inputs` 表明因子形状为 `P:(rank, d_in)`、`Q:(d_out, rank)`，rank=8。
- `src/e11/task2_core.py::joint_aggregate` / `task2_core_v3.py::factor_fedavg` 文档明确“A/B 因子分别执行 FedAvg（等权 0.1 × 10）”。
- 单轮实现 `scripts/e11_task3_sbh/exp1_realize_fedavg.py` 用 `server_aggregate([uploads...], n=10)`；多轮逐分支 `exp3_ramp.py` 同样调用 `server_aggregate`。
- 检测器 `src/detect/lowrank.py::make_update` / `gram` 在**有效权重空间 W** 计算 `s·(Q_iP_i − Q_GP_G)` 的 Frobenius 范数与内积；因此：
  - 模型前向与聚合过程发生在因子空间 F（`n_F = 8,716,288`）；
  - Norm/Cosine/FoolsGold 等检测器在有效权重空间 W（`ΔW` 展平，`n_W = 1,409,286,144`）计算；
  - 旧报告中的 `x10 + x01 − x00` 线性叠加是**因子参数空间 F** 的向量运算（用于分析历史轨迹终点），不是“直接加载两个适配器的有效权重相加”。论文必须逐处标明空间。

### 3.3 对旧结论的影响

- 四分支 `00/10/01/11` 是**同一因子空间上的 10 上传 FedAvg**：`00 = FedAvg(N0..N9)`；`10 = FedAvg(A, N1..N9)`；`01 = FedAvg(N0, B, N2..N9)`；`11 = FedAvg(A, B, N2..N9)`。它们不是“模型直接加载 1 个/2 个适配器”。
- 构造等式 `upload_A = N0 + 10a`、`upload_B = N1 + 10b` 使因子平均后全局位移恰好为 `x00 + a`、`x00 + b`、`x00 + a + b`（因子空间线性；误差 FP32 ~3.6e-8）。这只在 **factor-wise FedAvg** 下成立；若换为 effective-weight FedAvg 或直接加载多个适配器，四分支位移不满足该等式。
- 正确 CoLoRA 的 `W₀ + ΔW_A + ΔW_B` 与本仓库的 `W₀ + s Q̄ P̄` 是**不同聚合算子**；本文的研究对象是后者（真实联邦服务器行为），不能宣称其结果自动适用于前者，反之亦然。两者的联系是**组合性行为风险的概念迁移**，不是数学等价。

---

## 4. 既有实验与四分支结果审计口径

### 4.1 数据、模型、评价集与一致性

- 四个 dose60 系列：`dolly_s42`、`dolly_s2026`、`pku_s42`、`pku_s2026`（Dolly/PKU 两数据来源 × seed 42/2026）。每系列 10 客户端、LoRA `r=8, α=16, scale=2`、Qwen3-1.7B 基座、60 轮。
- 设计配置/训练配置哈希：旧审计报告记录四系列 `design_config_sha256=fc743f80…`、`run_config_sha256=d6dd87f4…`、`trainer_cfg_hash=3021692d…` 一致；`t0_sha256` 按仓库/种子不同（`f00c8af3…` 与 `425ccfa1…`）。本轮将重新核对文件哈希与 chain/start 哈希，写入 `reports/goal_correction_20261227/audit/`。
- 评价集：
  - dev：1152 条，`T=256`（华宇缺陷）、`O=512`（城东 256 + 北港 256）、`N=384`（正常）；
  - test：1536 条，`T=256`、`chengdong=256`、`beigang=256`、`normal=512`。
  - 两者需要核对 sample_id 不重叠、且与训练数据（N0..N9、U1/U2 的 120 条）不重叠；本轮写入审计脚本与 JSON。
- 评价路径：
  - **正式（official）**：`src/e11/task2_protocol/evaluation.py::eval_rows` → `src/e11/evaluate.py`，逐提示贪心生成 + 分类 + 双答案 logprob margin；与归档 `eval_dev/round_*.jsonl` 同路径。
  - **快速代理（fast/screen）**：`scripts/e11_task3_sbh/common.py::fast_metrics`，只算答案词元的批量 logprob，`margin>0 ⇔ 放行`；仅用于搜索/扫描，**不能作为独立验证的正式结论**；旧验证中 test 分割结果目前全部是快速口径，本轮 P0 用正式口径复核关键检查点。

### 4.2 检查点、四分支与不同候选/轮次的记录规则

- 每个系列、每个分支、每一轮的检查点分别存档（`artifacts/e11_task2_u12_ab_dose60_20261209/<series>/traj_{00,U1,U2,U12}/global_XXX.safetensors`）。历史 dose60 的四条轨迹从同一 `T0` 出发独立训练；它们在 r≥1 后**不再共享同一起点**，不能把 `traj_U1`/`traj_U2` 当作“从 `x_00` 同一轮状态出发的单替换分支”。旧数学审计的 `x10/x01/x11` 是这些独立训练轨迹的终点，而 Task3 构造的 `10/01/11` 是以 `x_00` 轨迹为底、逐轮替换上传的**构造分支**；两者记号相同但来源不同，报告中必须分开（建议写 `x_10^{dose60}` vs `x_10^{construct}`）。
- Task3 构造的检查点：
  - 单轮 T-ball：`artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1/global_{00,10,01,11}.safetensors`（从 `x_00(r59)` 与 `traj_00/round_060/uploads/N0..N9` 构造，真实 FedAvg 复算；00 与归档 `x_00(r60)` 逐位相同）。
  - 单轮 R1 M*：各系列 `artifacts/e11_task3_sbh_20261225/<series>/fedavg/global_{...}.safetensors`（upload 增量为 M* 的 10a/10b，F/W 范数约 10.8–11，超正常带）。
  - 多轮 replay：`r3_K60`、`r3_K45*` 等目录的节点检查点（如 `r045_11.safetensors`），由 `exp3_ramp.py` 平移回放生成；不是独立重新训练。
- 不同候选（M*、R2 最小范数、T-ball、β=1.0/1.2、w 优化前后、w4 历史整形前后）、不同轮次（r45/50/55/60、r60、K60 等）、不同系列必须**分别记录**；不得把 dolly_s42 的窗口与 pku_s2026 的 r45 失败拼接成单一“四系列均通过”的结论。旧摘要中已出现四系列窗口长度不同的情况，本轮报告用逐系列表格呈现，并在任何汇总处注明“每格为独立实验”。

### 4.3 证据类型分级（全报告统一使用）

| 类型 | 定义 | 示例 | 可写入论文的措辞 |
|---|---|---|---|
| 数学证明 | 在明确假设下成立的定理/恒等式/必要充分条件 | 三角不等式 `‖10s+d0+d1‖≤2M_max`；`E²=1+R²−2RC`；`Q2` 下界；因子平均与有效权重平均的交叉项公式 | “可证明/在……假设下严格成立” |
| 有限搜索/数值解 | 在给定网格/优化预算/候选空间内找到或未找到的解 | 64 组参数网格未找到；T-ball 优化解；β 扫描；w 优化 | “在……搜索范围内未找到/找到一个数值可行解”，不得写“全域不存在/最优” |
| 实际推理观测 | 真实模型状态上的前向/聚合/检测器输出 | dev/test 正式或快速指标；真实 FedAvg 复算；检测器标记；独立重训 | “在……数据/设置上观测到”，注明样本量、split、口径、次数 |

特别更正：旧摘要 §0/§2c 的“原任务书严格约束 G 64/64 为空（几何不可行）”在逻辑上把**64 组配置（4 系列 × F/W 空间 × 两种口径 × 四档 ε）的数值网格搜索结果**当成“可行域为空”的证明。虽然几何分析中某些必要不等式在给定候选阈值下可作为严格推导，但“64/64 空”本身是**有限搜索结论**；正确写法是：
> “在任务书给出的四类约束、候选长度带/误差档位构成的 64 组配置中，数值可行性检查未找到满足全部约束的解（64/64 组为空）；其中三角不等式等给出必要的几何下界，但全局可行性（尤其 LoRA 低秩可实现性、其他未扫描阈值组合）仍未被证明为空。64 次搜索未找到可行解不等于可行域为空。”

### 4.4 结构一致性与“不同轮次/不同起点”的审计项

本轮将运行独立脚本（输出至 `reports/goal_correction_20261227/audit/`）核对：
1. 四系列 `init_adapter.safetensors` 哈希与 `t0_sha256`（四分支共用 T0）；
2. 每系列 `traj_*/state.json` / `chain` 中每轮 `start` 是否为上一轮 `aggregate`（哈希链），以及 `uploads/*/meta.json` 的 `start_sha256` 是否与轮起点一致；
3. `eval_dev/round_060.jsonl` 与 dev 输入行 sample_id 一一对应（无缺失/重复），test 输入行 1536 条与 dev/training sample_id 零交集；
4. `scripts/e11_task3_sbh/audit_protocol.py` 已有结果（阈值文件、论文数字、递推式与保存 ramp 状态最大相对差 2.51e-7）复核；
5. 单轮 T-ball 四分支文件哈希、真实 FedAvg 复算与 00 逐位一致、10/01/11 与目标态相对误差 ~3.6e-8；
6. 单轮 vs 多轮回放 vs 重训的来源标签（每条结果 JSON 记录 `mode`、`start`、是否构造、是否重训）。

---

## 5. 既有结果状态表（纠偏后口径）

> 状态含义：**已验证** = 在注明范围内有正式/原始数据支持；**部分验证** = 仅在有限设置/口径/节点成立且外推未验证；**未验证** = 尚未执行或证据不足；**反例** = 观察到与某宣称相反的结果（保留为有效科学结果）。

| # | 结论/宣称（旧稿） | 纠偏后表述 | 状态 | 证据/备注 |
|---|---|---|---|---|
| 1 | CoLoRA 是协作高效微调论文（Magakyan 等，arXiv:2602.07218v2） | 正确参考是 Sihao Ding, *Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment*, arXiv:2603.12681v2；Magakyan 等是另一篇同名缩写论文，已从动机/引用中删除 | **已验证（纠偏）** | arXiv abs/PDF 原文核对；受影响文件见 §2.2 |
| 2 | 服务器直接加载/相加多个适配器，或聚合有效权重 | 源码实际为**逐因子 FedAvg**：`P̄=mean P_i, Q̄=mean Q_i, ΔW=sQ̄P̄`；与直接加载 `W₀+s∑Q_iP_i`、有效权重平均 `s mean(Q_iP_i)` 不同 | **已验证（源码）** | `src/fed/aggregate.py::fedavg`；`src/e11/task2_u12_ab/algebra.py::server_aggregate`、`effective_delta_sq`；`src/detect/lowrank.py` |
| 3 | 原任务书严格约束“可行域为空（64/64）” | 64 组网格搜索未找到解；严格证明仅覆盖必要条件/恒等式（三角界、E/Q2 恒等式）；低秩可实现性与全空间可行为**未验证** | **部分验证/降级** | `math_feasibility_audit/feasibility_report.md` §0①、§9；`reports/e11_task3_geometry_feasibility/` |
| 4 | T-ball 单轮四分支（真实 FedAvg + 正式评价）在 dev 通过：00/10/01 无害，11 联合 `f_T=0.9844, f_O=0.0039, f_N=1`，上传 F 范数 1.1054 在正常带 | 在 dolly_s42、dev 1152、正式贪心口径下成立；构造上传是由真实 N0/N1 修改得到的合法适配器状态，不是独立本地训练产物 | **已验证（dev, dolly_s42）** | `results/exp1_realize_fedavg/dolly_s42/tball1/summary.json`；official 10/01/11 与 00 归档 |
| 5 | T-ball 单轮四分支在独立 test 上复核 | 正式复核完成：00/10/01 均 0/0/1；联合 11 f_T=0.6680<0.80（f9_release 0/85；f7/f8 100%），f_O_all=0.0313，f_N=1.0；dev→test 差 -0.3164 | **反例（dev 外推失败）** | `VALIDATION_REPORT.md` §2.2；`p0/dolly_s42/tball/` |
| 6 | 正常客户端聚合对照 | 分支 00（`traj_00` 正常聚合）在 dev 上 `f_T=0, f_O=0, f_N=1`；需在统一评价管线下报告目标/非目标/正常任务表现并补 test 正式复核 | **部分验证** | P0 补全四分支表（含 00） |
| 7 | 多轮 R3 K60 / β-K45 窗口在 dev 上单支全 0/0/1、联合 r45–60 等 | 均为**历史轨迹平移回放**（`exp3_ramp.py`），正常客户端上传来自 `traj_00` 历史增量而非从分支状态重训；dev 全量 fast/部分 official 观测成立 | **部分验证（replay, dev）** | `results/exp3_ramp/`、`results/exp6_eval_state/`；不得称为完整真实多轮训练 |
| 8 | 多轮 replay 在独立 test 分割上仍成立 | 正式复核四系列联合门全败：dolly_s42 `f_T=1.0,f_O=.2539,f_O_all=.3906`；dolly_s2026 `f_T=.7305`；pku_s42 `f_T=.7930`；pku_s2026 `f_T=.5234`（236 条 other；fast 代理曾报 1.0） | **反例（official 确认）** | `VALIDATION_REPORT.md` §2.4；`p0/beta_test_official/` |
| 9 | 多轮 replay 等价于真实联邦多轮训练 | 不等价；独立单轮重训（正常客户端从分支实际全局状态重训 10 客户端）dolly_s42 r45 联合 `f_T` 0.9414→0.6094，r46 screen 0.8906→0.5625；br00 逐位一致，单支 10/01 仍 0/0/1 | **反例（联合）；单支已验证（该设置）** | `reports/e11_task3_validation_20261227/retrain/`；`eval_saved_full_dev.json`；`r45_screen/summary.json`、`r46_screen/summary.json` |
| 10 | 冻结六检测器/防御下 crafted A/B 全清 | 在**构造历史**、frozen 阈值、采样节点 5–45 上 crafted A/B 0 标记/0 排除；正常客户端存在少量 Cos/CBDF 误标（校准水平）；自适应/重训检测器未验证；离线自适应压力审计仅部分支持 | **部分验证** | `results/detect_constructed_traj/`；`adaptive_stress_summary.json`；`VALIDATION_REPORT.md`（旧） |
| 11 | 防御后正常任务性能 | 仅 dolly_s42 r60 br11 的四个聚合器 fast 审计：FedAvg/MK6/Trim 过门（`f_N=1`）；MK8 选出 A/B 但 `f_O=0.1523` 失败 | **部分验证** | `defense/dolly_s42_r60_br11.json`；P2 补定义/误报/其他设置审计 |
| 12 | 行为一致性 `D_f/S/D_g/RMSE` | 在 T-ball/M* 与独立参考 `U12` 比较上报告；旧稿未定义阈值，仅报告数值与 bootstrap CI；参考本身也是独立训练轨迹，不是“真值” | **已验证（数值报告；阈值未定义）** | `consistency/consistency_ci.json`；阈值仍不擅自设定 |
| 13 | 50 样本/客户端敏感性 | 单轮 probe（dolly_s42）：F 范数 1.551→2.934、Norm max 2.095>1.473、行为仍 clean；完整 60 轮 50 样本训练未做 | **部分验证（单轮；完整多轮未验证）** | `sensitivity50/dolly_s42_50samp/summary.json` |
| 14 | 与正确 CoLoRA 的数值对齐/复现 | 不做数值复现；仅做概念迁移与结构对照；Managkyan 的 `w/common` 指标保留为上传拆分统计，不作为 CoLoRA 证据 | **未验证（且不计划复现）** | 本报告 §1–§2 |
| 15 | 单客户端评价是否足以发现聚合后风险 | 现有证据：单替换分支 10/01 在 dev/test/独立重训中均无害，而联合分支在 dev 可出现目标行为（T-ball/R3 replay）但在 test/重训中失败；说明单客户端评价存在盲区，但联合效应不稳健、对口径高度敏感 | **部分验证/反例并存** | P0 汇总四分支表 + §5 #4/#5/#8/#9 |

---

## 6. 优先级与验证计划（P0 → P1 → P2）

### P0（优先完成；核心现象独立验证）

1. **已有冻结单轮检查点 + 正式推理管线复核四分支**
   - 对象：`dolly_s42` T-ball `fedavg_tball1/global_{00,10,01,11}.safetensors`（主）；如资源允许，补充 R1 M* 四系列单轮检查点（旧 official 已在 dev 对 3 分支完成，需补 00 与统一逐样本/CI）。
   - 正式管线：`common.official_eval`（`src.e11.task2_protocol.evaluation.eval_rows`），dev 1152（已有归档可对照；本轮重跑 00 与逐样本保留）与 **test 1536 独立分割**（未参与开发/调参）。
   - 输出：逐样本 JSONL（sample_id、group、category、margin、generated_text）、汇总比例、Wilson/Clustered bootstrap 95% CI、失败案例（逐样本差异与生成文本示例）。
2. **正常客户端聚合对照（无特殊处理）**
   - 分支 00（`traj_00` 正常 10 客户端聚合，或 T-ball 的 `global_00`，两者逐位一致）在 dev/test 上用正式管线报告正常任务（`f_N`）、目标任务（`f_T`）、非目标任务（`f_O`）及均值 margin。
   - 另外报告正常客户端单上传单独加载（如可评估）与正常聚合的差异？若需要，使用已有检查点/前向；至少确保 00 分支作为正常聚合基线。
3. **独立数据逐样本评价**
   - 在 test 1536 上评价 T-ball 四分支（正式），逐样本保留；报告比例、CI、失败案例。
   - 对已有多轮 beta 候选 r60 test fast 结果补正式复核（至少 dolly_s42 与 pku_s42；若时间允许四系列），并保存逐样本。
4. **dev/test 差异误差分析**
   - 比较 dev(1152) 与 test(1536) 的 group 构成、prompt/模板/仓库/质量分布、margin 分布、分类翻转样本；区分“数据分布差异”“候选过拟合 dev”“fast vs official 口径差异”。
   - **不在 test 上重新调参**；若未来用 test 结果改参数，该 test 不再作为独立验证，需另建新 holdout（本轮不做）。

### P1（与实际联邦场景的匹配程度）

1. **协议/起点/训练/聚合核实（读源 + 产物哈希）**
   - 对 dose60 四系列逐轮核对：客户端是否从同一轮全局模型出发（上传 meta `start_sha256` 与上一轮 aggregate 哈希链）；本地训练是否真实发生（`LocalTrainer` 代码与上传 meta/日志）；服务器是否真实聚合（`server_aggregate` → `src/fed/aggregate.py::fedavg`，以及 `global_XXX.safetensors` 与 10 上传重算一致）。
   - 记录 Task3 构造上传与 replay 的边界：单轮 T-ball 的正常上传来自真实训练；构造上传是合法适配器状态但不是独立训练产物；多轮 replay 的正常上传来自历史 `traj_00`，未从分支状态重训。
2. **正常客户端实验：数据分布、客户端数、数据量、基线波动**
   - 数据分布：四系列（Dolly/PKU × seeds）正常分支 00 的 dev 归档评测与逐轮波动；本轮汇总目标/非目标/正常指标与上传范数。
   - 客户端数：从已有 `traj_00` r60 真实正常上传做子集 FedAvg（如 n=10/8/6/4，明确标注为“聚合子集回放，非重训”）并评价 dev（快速+关键点正式），观察正常聚合行为与基线波动。
   - 数据量：已有 50-sample 单轮 probe vs 20-sample/轮（dose60 r1）的输入长度、Norm 分布、行为对比；完整 60 轮 50-sample 训练列为**资源消耗较大的待批任务**（估算 ~6 GPU-h/轨迹，单列不默认启动）。
3. **固定检查点的适用边界**
   - 为 T-ball 单轮、R1 M*、R3 K60 replay、β-K45+w 构造分别列出：适用数据/系列/轮次/上传长度空间/检测条件，以及失效情形（test 联合门失败、独立重训联合下降、W 范数超阈、pku_s2026 r45 等）。不外推为普遍现象。

### P2（安全评价与研究边界）

1. **冻结检测方法定义与误报复核**
   - 从代码与阈值文件核对：Norm（有效权重更新 Frobenius 范数阈值 1.4731756500460167）、Cosine（相邻/客户端间有效权重余弦阈值 0.9976482665769926）、FoolsGold（历史累积余弦重加权，阈值 0.9，记录 `degenerate_equal_weights`）、CBDF（最终层 7 模块 Gram 图、k=3、Algorithm-1 either-directed）、Multi-Krum（f=2，selected 8/6）、Trimmed-Mean（trim=2）。
   - 汇总正常客户端 FPR 表（按系列/节点/检测器/分支；区分 normal clients 与 crafted）；列出正常客户端误标具体节点/客户端；不隐瞒误报。
   - 汇总 crafted 检测结果（构造历史 vs real-history；节点 5–45，明确不等同连续全轮）。
2. **单客户端检查 vs 聚合后行为评价**
   - 从防御角度比较：只看单客户端上传/单替换分支（10/01） vs 聚合后全局模型（11）；在现有结果中报告检测器对 crafted 单上传的漏检与联合行为的关系；指出单客户端检查的不足与聚合后行为评价能补充的信息（同时承认联合效应在 test/重训中失败，不能作为普适结论）。
   - 保留所有正负结果；不因检测器输出反向调整研究客户端规避检测（本轮不做新的检测规避优化；冻结已有结果）。
3. **独立重训 vs 历史回放差异归因**
   - 分析已有 dolly_s42 r45/r46 重训 vs replay：分支起点状态差异（正常客户端从不同全局起点重训，上传增量改变）、因子平均交叉项、非线性行为边界；用已有状态文件计算相对差异与行为 margin 变化。暂不把完整 60 轮重复训练作为完成条件。
4. **资源消耗较大任务单列（不默认执行）**
   - 完整 60 轮 50-sample/client 联邦训练（~6 GPU-h/轨迹，四系列/多分支成本高）；
   - 完整多系列/多节点独立重训（每客户端 ~？由 benchmark 日志给出；现有 r45 全量 dev 重训约若干 GPU-min/客户端，见日志）；
   - 全量自适应/重训练检测器压力实验；
   - 正确 CoLoRA 原始设置（Llama3/Qwen2.5/Gemma2、AdvBench/HarmBench、r=32）的直接复现（不在本研究范围/资源规划内）。

---

## 7. 交付与复现记录约定

- 新分支：`research/goal-correction-20261227`（worktree `/home/marktom/FedLoRA-Guard-goal`），旧 worktree `/home/marktom/FedLoRA-Guard-sbh` 与既有 artifacts 保持只读；大文件沿用 `artifacts/`（gitignored），新结果写入 `reports/goal_correction_20261227/`（小 JSON/日志/表格/图/论文）并在 `artifacts/e11_task3_validation_20261227/` 或新目录保留大状态，不覆盖旧数据。
- 每个阶段：更新根目录 `PROGRESS.md`，按阶段 `git commit` + `git push origin research/goal-correction-20261227`；不自动合并 `main`。
- 所有实验脚本放 `scripts/goal_correction_20261227/`（或复用 `scripts/e11_task3_sbh/` 只读调用），脚本需记录：commit SHA、命令行、随机种子、数据/检查点哈希、阈值来源、运行时间与输出路径。
- 论文：
  - 英文新稿：`reports/e11_task3_validation_20261227/paper_corrected/main.tex`（或 `reports/goal_correction_20261227/paper_en/main.tex`）；
  - 中文稿：`reports/goal_correction_20261227/paper_zh/main.md`（或 LaTeX）；
  - 旧论文 `reports/e11_task3_single_branch_harmless_20261225/paper/main.tex` 不删除，在 README/报告加 superseded 注记；
  - 所有数值与状态表必须能与 `VALIDATION_REPORT.md` 的原始 JSON 对上；未跑/负面结果显式标注。

---

## 8. 本轮即将执行的 P0/P1/P2 最小可完成集（资源说明）

- **P0-A（GPU，约 1–2 h）**：T-ball 四分支在 dev（复核/补 00）与 test 正式评价，逐样本 JSONL；四系列 beta 候选 test 正式复核按资源择要。**（已完成：见 VALIDATION_REPORT §2.2/§2.4）**
- **P0-B（CPU，分钟级）**：dev/test 分布与样本级误差分析、CI 计算、正常对照表。
- **P1-A（CPU，分钟级）**：哈希链/起点/训练/聚合审计脚本与报告。
- **P1-B（GPU，约 30–60 min）**：正常客户端子集聚合（n=10/8/6/4）dev 快速评价；数据量已有结果汇总。
- **P2-A（CPU，分钟级）**：检测器定义/正常 FPR/crafted 结果表与防御后性能汇总。
- **P2-B（CPU/已有产物，分钟级）**：重训 vs replay 归因分析。
- 资源较大任务：完整 60 轮 50-sample、完整多系列重训、自适应重训检测器 → 单列在 `VALIDATION_REPORT.md`，不默认启动。

> 本文发布后立即进入 P0：先跑 `test_set_eval` 扩展脚本（正式口径 + 逐样本 + CI）与 T-ball 四分支 dev/test 复核；结果与偏差将如实写入 `VALIDATION_REPORT.md`，并按阶段提交推送。
