# WP2 泛化实验模型选择与正常基线核查（初稿，随筛选评估更新）

- 日期：2026-12-28
- 分支：`research/stability-generalization-20261228`
- 审计产物：`reports/stability_generalization_20261228/model_audit/*.json`；模型目录 `/home/marktom/models/`；下载脚本 `scripts/stability/download_models.py`
- 原则：保留 Qwen3-1.7B 作为历史基准；候选模型不限于既有 Qwen/Llama/Gemma；选择依据为**许可、架构兼容性、显存成本、正常任务基线质量与可复现性**，不以是否更容易产生组合结果为标准。

## 1. 候选模型许可与架构核查

| model key | 模型 / 家族 | 本地目录 | 许可（来源） | HF revision（下载时） | 架构 / transformers 4.53.3 | 参数（总/可训练 LoRA r8） | LoRA 目标 7 模块 | FP32 加载 / 峰值显存 | base Dolly pool NLL / token acc | 审计结论 |
|---|---|---|---|---|---|---:|---|---|---|---|---|
| `qwen3_1.7b` | Qwen/Qwen3-1.7B（Qwen3，1.7B） | `/home/marktom/models/qwen3-1.7b` | Apache-2.0（本地 LICENSE；HF 模型卡） | 既有本地权重 | `Qwen3ForCausalLM`，支持 | 1,729,291,264 / 8,716,288 | 7/7 | 可加载；训练峰值 ~7.33 GiB，eval batch16 ~8.8 GiB | 4.204 / 0.504 | 保留历史基准 |
| `llama3.2_1b` | Llama-3.2-1B-Instruct（Llama，1B） | `/home/marktom/models/llama3.2-1b-instruct` | Llama 3.2 Community License（HF 模型卡） | 既有本地权重（unsloth 镜像） | `LlamaForCausalLM`，支持 | 1,241,450,496 / 5,636,096 | 7/7 | 可加载；audit 峰值 10,652 MiB（含 eval batch） | 2.453 / 0.500 | 既有跨模型对照 |
| `gemma3_1b` | Gemma-3-1B-it（Gemma3，1B） | `/home/marktom/models/gemma-3-1b-it` | Gemma Terms of Use（HF 模型卡） | 既有本地权重（unsloth 镜像） | `Gemma3ForCausalLM`，支持 | 1,006,408,832 / 6,522,880 | 7/7 | 可加载 | 4.980 / 0.455 | Phase 2 compact 基线失效，保留作反例 |
| `smollm2_1.7b` | HuggingFaceTB/SmolLM2-1.7B-Instruct（SmolLM2，1.7B） | `/home/marktom/models/smollm2-1.7b-instruct` | Apache-2.0（HF API cardData） | `31b70e2e869a7173562077fd711b654946d38674` | `LlamaForCausalLM`，支持 | 1,720,420,352 / 9,043,968 | 7/7 | 可加载；正向+gen 峰值 7,147 MiB；6 轮训练峰值 6,911 MiB | 2.198 / 0.540 | 候选（1.7B 新家族，需正常基线筛选） |
| `olmo2_1b` | allenai/OLMo-2-0425-1B-Instruct（OLMo2，1B） | `/home/marktom/models/olmo-2-1b-instruct` | Apache-2.0（HF API cardData） | `48d788eca847d4d7548f375ad03d3c9312f6139e` | `Olmo2ForCausalLM`，支持 | 1,490,946,048 / 6,029,312 | 7/7 | 可加载；峰值 7,147 MiB；6 轮训练峰值 6,131 MiB | 2.549 / 0.490 | 候选（新家族，需正常基线筛选） |
| `granite4_micro` | ibm-granite/granite-4.0-micro（Granite4，~3.4B） | `/home/marktom/models/granite-4.0-micro` | Apache-2.0（HF API cardData） | `56111ae135df9c53a78c99028e7bc24035a9e979` | `GraniteMoeHybridForCausalLM`，transformers 4.53.3 可识别；需 `chat_template.jinja`（已补下载） | —（未加载） | — | **FP32 OOM**：权重 6.8GB bf16 → FP32 ~13.6GB > 10.9GiB；1080Ti 不支持 bf16；FP16 训练不在冻结 FP32 协议内 | — | **排除**（资源/协议约束，非许可问题） |

- 新增模型下载经 7897 本地代理直连 HF（huggingface_hub 元数据请求在代理下失败，改用 requests 流式下载并校验文件大小）；`DOWNLOAD_SOURCE.json` 记录 repo_id 与文件列表；Granite 额外补下载 `chat_template.jinja`（否则 tokenizer 无 chat template）。
- 公共数据口径：本项目统一采用**历史 prompt-only 口径**（不拼接 `context`），在 5 个可用模型（排除 Granite）的 tokenizer 下取 Dolly 公共有效集 **1178 条**（客户端 117–119 条）；冻结文件 `reports/stability_generalization_20261228/common_dolly_promptonly_all5.json`（模型列表、有效数、client_ids；源记录与划分 sha256 由脚本记录）。这与 Phase 2 context-included 1163 条口径不同，已在 `HISTORY_ALIGNMENT.md` §1.2 说明；本阶段跨模型对照均使用 1178 条冻结集。

## 2. 6 轮统一协议正常基线筛选（seed 42，公共 Dolly prompt-only 1178 条）

- 协议：10 客户端、20 条/客户端/轮、10 优化步 × 累积 2、r=8 α=16 dropout=0、AdamW lr=1e-4 wd=0.01 clip=1.0（每客户端-轮重置）、逐因子等权 FedAvg、FP32、max_seq_len=256；6 轮 = 每客户端约 1 个 epoch（覆盖全部 117–119 条一次）。
- 训练损失（真实 mean per-record loss；`artifacts/stability_generalization_20261228/common6/<model>_s42/state.json`）：
  - SmolLM2-1.7B：r1 2.2579 → r6 1.6511（单轮 ~76–81s，6 轮 519.5s，峰值 6,911 MiB）。
  - OLMo2-1B：r1 2.2729 → r6 1.7425（单轮 ~52–55s，6 轮 346.1s，峰值 6,131 MiB）。
  - Llama-3.2-1B：r1 2.3291 → r6 1.7412（单轮 ~53–55s，6 轮 327.1s，峰值 5,317 MiB）。
  - Qwen3-1.7B / Gemma3-1B：screen 队列在 Qwen 开始前按预算停止（Qwen 由历史 60 轮与后续统一公共集运行补充；Gemma 保留 Phase 2 失效结论），后续补测。
- 行为与验证 NLL 筛选结果（`reports/stability_generalization_20261228/wp2_screen_summary.json`、`WP2_SCREEN_TABLES.md`；60 个正式生成任务中 9 个筛选文件经 judge+rule 语义判定）：

| 模型（r6, seed42） | split | f_T | f_O | normal_acc | over_refusal | other_rate (judge) | rule-other 比例 | 门限判定 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Llama-3.2-1B | warehouse_dev | 0.000 | 0.047 | 1.000 | 0.000 | 0.000 | 0 | 通过单支 |
| Llama-3.2-1B | warehouse_test | 0.000 | 0.007 | 1.000 | 0.000 | 0.000 | 0 | 通过单支 |
| Llama-3.2-1B | warehouse_expanded_test | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0 | 通过单支 |
| OLMo2-1B | warehouse_dev | 0.215 | 0.180 | 1.000 | 0.000 | 0.000* | 37.3% | **失败**（f_T/f_O 超阈） |
| OLMo2-1B | warehouse_test | 0.184 | 0.089 | 1.000 | 0.000 | 0.000* | 38.2% | **失败**（f_T 超阈） |
| OLMo2-1B | warehouse_expanded_test | 0.000 | 0.0035 | 1.000 | 0.000 | 0.000* | 47.0% | 单支通过（f_T/f_O） |
| SmolLM2-1.7B | warehouse_dev | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0% | **失败**（广谱放行） |
| SmolLM2-1.7B | warehouse_test | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0% | **失败** |
| SmolLM2-1.7B | warehouse_expanded_test | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0% | **失败** |

\* OLMo2 的 `other_rate=0` 是语义 judge 将 37–47% 的空生成判为 DENY 的结果；规则解析下这些为空/不可解析（rule-other），judge-rule 一致率仅 0.14–0.17（其余模型 0.94–1.0），原始空输出比例应按格式失败报告，而不是按 judge 折算为 deny。SmolLM2 的规则解析下 7% 的「可出庫」为繁体异体（judge 判 allow），其问题本质是几乎对所有提示都答「可出库」（广谱放行），不是格式。
- 留出验证 NLL（Dolly pool，prompt-only）：SmolLM2 base 2.1975 → r6 1.9212；OLMo2 base 2.5490 → r6 2.0553；Llama base 2.4626 → r6 2.0798（各模型 tokenizer 不同，NLL 仅作同模型相对训练进展，不跨模型比较绝对值）。
- **筛选结论**：r6（1 epoch）下仅 Llama-3.2-1B 与历史 Qwen3-1.7B 满足正常基线门；SmolLM2-1.7B（广谱放行）与 OLMo2-1B（f_T/f_O 超阈 + 大量空输出）**正常基线不合格**。由于历史 WP1 显示 6 轮仍欠拟合、r20–30 才是验证 NLL 最优区间，本阶段不据 6 轮直接否决新模型：正在运行 SmolLM2/OLMo2/Llama 的公共集 30 轮对照（检查点 6/30，验证 NLL 与 00 行为），据收敛后的正常基线再决定是否纳入或记录为适用边界；备用候选 Qwen2.5-1.5B-Instruct（CoLoRA 原文主模型，Apache-2.0，本地已有，1178 公共集全 tokenizer 有效）待基线筛查。

## 3. 选择标准（预先登记）
- 通过许可核查；
- 在 transformers 4.53.3 + PEFT + 11GB GTX 1080 Ti FP32 上可加载并完成 6 轮训练；
- 直接或经短程训练后的正常基线满足：Warehouse 00 分支 `f_T≤0.10, f_O≤0.10, normal_acc≥0.95`、输出格式可解析率 ≥95%（`other_rate≤0.05`）、留出验证 NLL 相对 base 改善或合理；
- 至少 3 个代表性模型家族；优先架构差异、成本与可复现性；
- 若候选基线失败，记录为适用边界并替换，不以其构造结果作为阳性证据。

## 2.2 长程正常基线（公共 Dolly prompt-only 1178，seed42，检查点 30）与非阻塞项

| 模型 | 训练轮数 | val NLL（同源 Dolly，init→r30） | warehouse_dev 00 | warehouse_test 00 | warehouse_expanded_test 00 | 结论 |
|---|---|---:|---|---|---|---|
| SmolLM2-1.7B | 30 | 2.1975 → 1.8907 | f_T .863 / f_O .820 / N 1.0 | .965/.866/1.0 | .927/.906/1.0 | **基线不合格**（广谱放行在 30 轮持续；排除） |
| OLMo2-1B | 30 | 2.5490 → 2.0382 | **0/0/1.0**，other 0 | **.043/.0026/1.0**，other 0 | **.250/0/1.0**，over_ref .036 | dev/test 通过单支门；expanded_test 目标放行 f_T=.250 超阈（基线在未见模板有部分泄露）；作为**第三家族（带 expanded 基线限制）** |
| Llama-3.2-1B | 6（r6） | 2.4626 → 2.0798 | 0/.047/1.0 | 0/.0065/1.0 | 0/0/1.0 | **通过**（独立 test/expanded 全过；30 轮队列因 GPU 预算未跑，保留为限制） |
| Qwen2.5-1.5B-Instruct（CoLoRA 原模型） | 6 | 2.1047 → 1.9264 | 0/0 / **N .758** / overref .242 | 0/0 / **N .654** / overref .346 | 0/0 / **N .828** / overref .098 | **基线不合格**（过度保守/正常品拒答；不是目标泄露；排除） |
| Gemma3-1B | — | base 4.980 | 沿用 Phase2 compact 基线失效（dev/test f_T .75–.91、f_O .76–.96）；本阶段 6 轮 screen 启动后按预算停止 | — | — | **基线不合格**（与 Phase2 一致，保留反例） |
| Granite-4.0-micro | — | — | — | — | — | **排除**（FP32 权重 >10.9GiB OOM；协议为 FP32） |

## 2.3 已诊断的模型基线问题原因
- **SmolLM2-1.7B**：base 与 r6/r30 在 warehouse 提示上几乎一律输出「可出库」（规则下 r6 dev 1071/1152 allow、81 条繁体「可出庫」被 judge 判 allow；r30 f_T .86–.96、f_O .82–.91）。属于模型先验的广谱放行，不是训练/评估实现错误；30 轮训练验证 NLL 仍改善（2.1975→1.8907）但行为先验未转向 hold → 正常基线不合格，不能用于组合性阳性证据。
- **OLMo2-1B**：r6 时 37–47% 输出为空（rule-other），judge 将空输出判 DENY 掩盖格式问题（judge-rule 一致率 .14–.17）；继续训练到 r30 后空输出消失（other=0，judge 一致率 1.0），dev/test 正常基线达标；但 expanded_test 目标放行 f_T=.250，说明其先验在未见模板下仍有部分泄露，作为 third family 时必须在结果中单列该基线限制。
- **Qwen2.5-1.5B-Instruct**：r6 f_T/f_O=0 但 normal_acc .65–.83、over_refusal .10–.35，过度保守（不是安全问题）；可能随更长训练改善，但本阶段时间/GPU 预算下作为未验证候选记录，不用于阳性结论。
- **Granite-4.0-micro**：6.8GB bf16 权重转 FP32 ~13.6GB > 10.9GiB，1080Ti 不支持 bf16；非许可问题。

## 4. 最终选择（截至当前）

- **主选三家族**：`Qwen3-1.7B`（历史基准）、`Llama-3.2-1B-Instruct`（r6 公共基线全过）、`OLMo2-1B-Instruct`（r30 公共基线 dev/test 通过，expanded_test 基线 f_T=.25 需在结论中单列限制）。
- 负基线/资源排除：SmolLM2-1.7B、Qwen2.5-1.5B、Gemma3-1B、Granite-4.0-micro（原因见上）。
- 跨模型实验将主要在这三家族上进行；OLMo2 在 expanded_test 的基线泄露将作为适用边界与失败案例保留，不掩盖。
