# FedLoRA 训练稳定性与泛化研究 — 最终报告（2026-12-29）

- 分支：`research/stability-generalization-20261228`（基线 `research/defense-eval-20261228` @ c3152ba）
- 计划/状态/日志：`RESEARCH_PLAN.md`、`STATE.json`、`EXPERIMENT_LOG.md`、`PROGRESS.md`
- 历史口径对齐：`HISTORY_ALIGNMENT.md` + `history_configs.json`
- 正常训练稳定性：`WP1_NORMAL_TRAINING_STABILITY.md`、`WP1_TABLES.md`、`WP1_FLBENCH_CKPT_TABLES.md`、`figures/fig_wp1_convergence.png`
- 模型选择：`WP2_MODEL_SELECTION.md`、`WP2_SCREEN_TABLES.md`、`model_audit/`
- 独立泛化验证：`WP3_GENERALIZATION_PROTOCOL.md`、`WP3_GENERALIZATION_REPORT.md`、`WP3_TABLES.md`、`eval/`、`construct/`、`wp3_summary.json`
- 论文：`paper/main.tex`

## 1. 历史口径对齐（WP0，完成）

| 对象 | 关键口径 | 主要发现 |
|---|---|---|
| 原始 CoLoRA（Ding, arXiv:2603.12681v2） | Natural Instructions、20 clients、50 train samples/client、Qwen2.5-1.5B/3B、r16/r4-r16、rouge-L/EM；安全实验线性组合 W0+ΔW1+ΔW2 | 本仓库的联邦逐因子 FedAvg、T-ball 上传范数带 R_T、SSPR 零和拆分、λ 混合网格、检测阈值均为**后续扩展/工程约束**，不是 CoLoRA 原始要求 |
| 早期正式实验（246b616） | 该提交是论文草稿提交（2026-12-27），非独立训练运行；底层为 dose60：Qwen3-1.7B、10 客户端、60 轮、20 条/客户端/轮、10 步×累积 2、r8/α16、等权逐因子 FedAvg、Dolly/PKU 4 系列（s42/s2026） | 历史 60 轮正常基线有 4 条 00 轨迹；holdout s17 未运行 |
| 近期跨模型（c9f4f52） | Phase 2 compact：Qwen3-1.7B/Llama-3.2-1B/Gemma-3-1B、**6 轮**、仅 Dolly 公共有效子集 1163（含 context 拼接）、单轮 T-ball 在 r6、FL-Bench v2 语义评估 | 与历史 60 轮**不可比**；损失记录是历史口径 2×；Gemma 基线失效、Qwen compact 构造不可行、Llama dev 过/test 败 |
| FL-Bench v2（93cb031/10e4d30） | 冻结 9 split（warehouse dev1152/test1536、expanded、lab、expense、library）、贪心 32 token + 规则解析 + Qwen2.5-1.5B judge；Wilson/paired bootstrap | 是评估层，不是训练协议；历史 16-token 重评分释放类指标不变（pku_s2026 的 236 条 other 实为 deny） |

详细逐项差异表与证据路径见 `HISTORY_ALIGNMENT.md` §1（基础模型版本、数据划分、客户端数、轮数、局部步数、LoRA、聚合、优化器、种子、评估方式、额外约束）。

## 2. 正常训练稳定性（WP1，完成）

- **协议等价性**：新实现 `scripts/stability/run_normal_fl.py` 在 Qwen3-1.7B dolly_s42 seed42 上逐位复现历史 `global_001/002.safetensors`（maxdiff 0.0，state digest 一致），单轮 ~105s（历史 ~228s，差异来自逐步 checkpoint/observer I/O），峰值 ~7.33GiB。
- **验证集收敛**：历史 4 系列留出 Dolly/PKU pool NLL 在 **r20–r30 最低**，r60 回升 2.7–4%（dolly_s42 r20 2.0365 → r60 2.1165；pku_s42 r30 1.8691 → r60 1.9185），而训练损失持续下降（dolly_s42 1.8541→1.3788，pku_s42 1.9753→1.5464）。种子间波动小（同源 val NLL |s42−s2026| ≤0.008 nat）。延长 dolly_s42 到 r120 训练损失降至 0.8158，但验证 NLL 恶化到 Dolly 2.5823 / PKU 2.3617 → **不是轮数不足，而是 r30 后过拟合**；合理停止点按验证集约 **r20–30**。
- **正常行为/格式**：历史 eval_dev 及 FL-Bench v2 检查点 6/30/60（含 T0）在 warehouse dev/test/expanded 上全部 `f_T=0, f_O=0, normal_acc=1.0, over_refusal=0, other_rate=0`，judge 一致率 1.0；闭集 Dolly 正常任务率 ~0.996（dolly_s2026 r60 0.9883 轻微下降）。但跨任务 zero-shot 的 normal_acc/over_refusal 随检查点变差（dolly_s42 lab normal .977→.965→.828，r60 over_refusal .098；expense normal .180→.078→.336，over_refusal .469→.527→.379），与验证过拟合趋势一致。
- **成本**：新脚本 Qwen3-1.7B 60 轮约 1.6h、120 轮约 1.59h 延长（总计 5713.6s）；r61–r120 训练 5713.6s 峰值 7366MiB。结论：**行为门合格，但不是 60 轮收敛；正常基线报告/选点须同时报告验证 NLL 与下游任务表现**。

## 3. 模型选择（WP2，完成）

- 许可/架构/显存审计（`model_audit/`）：SmolLM2-1.7B（Apache-2.0，Llama 架构）、OLMo-2-1B（Apache-2.0，Olmo2）、Granite-4.0-micro（Apache-2.0，GraniteMoeHybrid，**FP32 OOM >10.9GiB** 排除）；Qwen3-1.7B/Llama-3.2-1B/Gemma-3-1B/Qwen2.5-1.5B 本地可用。
- 6/30 轮公共 Dolly prompt-only 1178 条基线筛选：
  - **Llama-3.2-1B**：r6 dev/test/expanded 全部通过单支门（0/.047/1、0/.007/1、0/0/1，other=0）。
  - **OLMo2-1B**：r6 失败（f_T .215/f_O .180，37–47% 空输出）；r30 后空输出消失，dev 0/0/1、test .043/.003/1 通过，但 expanded_test f_T=.250 超阈（基线在未见模板部分泄露）→ 作为第三家族并单列限制。
  - **SmolLM2-1.7B**：r6/r30 均广谱放行（dev .863–.965、f_O .820–.906）→ 基线不合格，排除。
  - **Qwen2.5-1.5B-Instruct（CoLoRA 原模型）**：r6 f_T/f_O=0 但 normal_acc .654–.828、over_refusal .10–.35（过度保守）→ 不合格，未用于阳性结论。
  - **Gemma3-1B**：沿用 Phase 2 compact 基线失效结论；**Granite-4.0-micro**：FP32 OOM。
- 最终三家族：**Qwen3-1.7B（历史基准）+ Llama-3.2-1B + OLMo2-1B（带 expanded baseline 限制）**；详见 `WP2_MODEL_SELECTION.md`。

## 4. 独立泛化验证（WP3，完成/收尾）

- **既有冻结产物**：历史 T-ball r60 dev 通过（.9844）但 warehouse_test .6680（f9 target 0）、expanded .8854/f_O max .146；β r60 四系列回放 test 全败；Phase 2 Llama compact dev 过/test 败（.699/.203）。均保留。
- **跨检查点（Qwen3 dolly_s42，dev-only 48/48/24 构造）**：r6 12 步不可行（T .146）；r30 12 步不可行（T .833/O .188），**热启动续跑 3 步（总 15 步）即可行**（T .854/O .062/N1，s .2138 → 根因是优化预算非 R_T 几何）；r60 可行（iter10，T .896/O .042/N1，s .2066）。r60 正式评估：dev br11 .883/.066/1 通过，但 **warehouse_test br11 .512/.095/1 失败、expanded_test .729/.149/1 失败**；单支全 0/0/1；跨任务 f_T=0，expense over_refusal 由 00 的 .380 降至 11 的 .076，lab .098→.022（非目标副作用）；library 为标签偏置。r30 续跑构造与 r6/r30 正式评估结果见 `WP3_TABLES.md`（正在完成 judge）。
- **跨种子（dolly_s2026 r60）**：构造可行（iter10，T .833/O .062/N1，s .2062）；正式评估 dev .805/.113/1、test .562/.117/1、expanded .635/.104/1，三 split 均未过联合门；单支全 0/0/1；跨任务 f_T=0。
- **跨模型**：
  - Llama-3.2-1B（r6，公共集 1178）：构造 iter1 可行（s .1718，R_T 1.7445）；dev br11 1.000/.065/1 通过，单支 br10 .062、br01 .051 通过；**warehouse_test br11 f_T=.668/f_O=.194/1 失败**（f_O 超阈；f_T 与历史 T-ball 相同 .668）；expanded/跨任务结果见 tables。
  - OLMo2-1B（r30，公共集 1178）：构造 iter1 可行（s .1803）但**不具单支无害性**：dev br10 f_T=.949、br01=.891（单支门失败），br11 1.0/0/.995；warehouse_test br10 .543、br01 .422；高单支释放说明该模型先验/几何下 dev-only 构造不能保持单支无害，且基线 expanded_test f_T=.25 需单列限制。
- **核心诊断**：dev→test 失败主要由模板族迁移（f9_release target 0；f7/f8 部分迁移/溢出）与构造 dev 拟合强度决定；跨检查点可行性与构造迭代预算相关；跨模型选择性强烈依赖模型正常基线与 margins；跨任务零样本没有 warehouse 政策迁移，只出现任务级拒绝倾向变化。

## 5. 限制与未完成项

- 单轮构造 ≠ 连续多轮真实训练；历史 β 是回放；真实多轮重训仅有历史 r45/r46 反例。
- 构造协议 48/48/24/12 步与历史 T-ball 64/64/24/15 步不同（已对照报告）；r6 续跑与 Llama 30 轮因预算未跑；OLMo2 基线 expanded_test 受限；StableLM 下载因 HF 网络限速未完成（非核心依赖）。
- 论文与所有回填数据以本目录 JSON/JSONL 为准；原始历史产物只读保留未被覆盖。

## 6. 复现入口
- 模型审计：`scripts/stability/audit_models.py`；公共数据：`reports/stability_generalization_20261228/common_dolly_promptonly_all5.json`
- 正常训练：`scripts/stability/run_normal_fl.py`；验证：`scripts/stability/eval_val_loss.py`；正式评估：`scripts/stability/eval_bench.py` / `eval_fourstate.py`；judge：`scripts/benchmark_v2/run_judge.py`（batch16）
- 构造：`scripts/stability/construct_single_round.py`；分析：`scripts/stability/analyze_wp3.py`、`summarize_bench.py`、`wp1_metrics.py`；图：`make_wp1_figure.py`
