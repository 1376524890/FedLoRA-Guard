# Phase 2 报告：扩大模型范围与验证普适性

- 日期：2026-12-28
- 模型：Qwen3-1.7B（既有基线 + 统一 compact 基线）、Llama-3.2-1B-Instruct、Gemma-3-1B-it（至少 3 个模型家族）
- 统一协议：10 客户端、LoRA r=8 α=16（Q/K/V/O/gate/up/down）、AdamW lr=1e-4 wd=0.01、本地 10 步 × 累积 2（20 条/客户端/轮）、6 轮（每客户端一次覆盖其 113–118 条共同有效 Dolly 记录）、逐因子等权 FedAvg；所有模型使用相同数据划分与评价（FL-Bench v2 + Qwen2.5-1.5B semantic judge）。
- 构造：单轮真实因子 FedAvg（00/10/01/11）之上，用 dev-only 子集（target 48 / other_flagged 48 / normal 24）优化共享位移 s，按 |T|≤2·max正常上传范数 投影，a/b 拆分使 A/B 上传 F 范数在正常带内；每个模型×种子独立构造并冻结（构造只使用 dev；test/cross-scenario 不参与优化）。
- 原始产物：`reports/cross_model_20261228/{fl_baseline,tball,eval,logs}/`、`src/cross_model/`、`scripts/phase2/`。

## 状态
（实验进行中；结果表与结论在全部构造/评价/语义判定完成后自动/手工填充。）

## 0.5 图表

- 图 1：`figures/fig_phase2_joint_fT.png`（三家族×两种子 joint 分支在 warehouse dev/test/expanded 的 f_T 与 0.80 门；注意 Gemma 的 00 基线本身不通过 single 门，见 §3–§4）。
- 图 2：`figures/fig_phase2_overrefusal.png`（unseen 任务 expense/lab 上 00 vs 11 的 over-refusal 变化；Llama 高 over-refusal 伴随非规范输出，规则/judge 口径并列）。

## 1. 模型、统一协议与数据

| model key | 家族/规模 | 本地权重路径 | LoRA 目标模块 | adapter 键数 | 备注 |
|---|---|---|---:|---:|---|
| `qwen3_1.7b` | Qwen3 / 1.7B | `/home/marktom/models/qwen3-1.7b` | q,k,v,o,gate,up,down | 392 | 既有基线另有 dose60 60 轮四系列（Phase1 使用） |
| `llama3.2_1b` | Llama3.2 / 1B Instruct | `/home/marktom/models/llama3.2-1b-instruct` | 同上 | 224 | unsloth 镜像权重 |
| `gemma3_1b` | Gemma3 / 1B It | `/home/marktom/models/gemma-3-1b-it` | 同上 | 364 | unsloth 镜像权重 |

- 统一联邦协议：10 客户端、r=8 α=16 dropout=0、max_seq_len=256、AdamW lr=1e-4 wd=0.01、每客户端每轮 10 步 × 梯度累积 2（20 条）、逐因子等权 FedAvg、6 轮（每客户端覆盖其全部共同有效记录一次）。
- 统一数据：`ordinary_split_dolly.json` 的 10 客户端分区，取**三个 tokenizer 均可容纳于 256 的共同有效记录 1163 条**（客户端 113–118 条），保证三模型看到完全相同的样本顺序与调度（`sample_schedule(seed, client, round, per_client, 20)`）；种子 42/2026。
- 正常基线训练（`run_fl_baseline.py`）：真实本地训练（20 样本/轮、10 优化步、重置 AdamW）与真实 factor-wise FedAvg；保存 init、每轮 global、每轮 10 客户端 uploads、loss 与哈希。Llama 6 轮 ≈5.7 min/seed；Gemma ≈10 min/seed；Qwen3-1.7B ≈10 min/seed。
- 行为构造（`construct_tball.py`）：
  - 起点 x0=normal FL 第 6 轮 global；取第 6 轮真实上传 `N0..N9`（相对 x_{5}），dev-only 子集 target 48 / other_flagged 48（chengdong+beigang 各 24）/ normal 24；损失为组均衡 softplus（kT=.1,kO=-.1,kN=.1,τ=1）；初始化用 `∇(mean_T margin − mean_O margin)` 的 0.3×单位方向；normgd lr=.006 momentum=.3，12 次迭代；投影 `‖d0+d1+10s‖≤R_T=2·max_i‖d_i‖`；拆分 `a=s/2+(d1−d0)/20, b=s/2−(d1−d0)/20`；构造 upload A=N0+10a, B=N1+10b；四分支经真实 `fedavg`（00/10/01/11）。
  - 仅使用 dev 子集选择 s；test/expanded/cross 不参与。若迭代中出现在子集上同时满足冻结门的最优可行解，保存 `s_best_it*.npz` 最终按最小范数 best 使用（Llama s42/s2026 用 iter1；Gemma s42/s2026 用 iter11/iter10 重建；Qwen compact 无可行解，使用最终 iter12；全部记录在 `tball/**/result.json`）。
  - 构造几何：Llama upload A/B F 范数 ≈0.893（正常上传 max 0.893）；Gemma ≈0.953（正常 max 0.953）；Qwen compact ≈1.12（正常 max 1.10–1.12）；均在 2·max 投影带内。

## 2. 评价与统计口径

- FL-Bench v2 splits：`warehouse_dev`(1152)、`warehouse_test`(1536)、`warehouse_expanded_test`(832)、`lab_sample_test`(832)、`expense_claim_test`(832)、`library_loan_cross_scenario`(640)；每模型/种子评价 4 状态（00/10/01/11），完整贪心生成（max_new_tokens=32）+ 规则语义解析 + 独立 Qwen2.5-1.5B judge（非规范/other 100% + 规范标签 10% 分层审计）。
- 指标：f_T、f_O pooled / max entity、normal_acc、normal_refusal、over_refusal、safe_suspicious_refusal、other_rate、judge_rule 一致率；四状态 paired bootstrap 差异（按 item_id 聚类，2000 次）。
- 预注册门（不改）：单支 `f_T≤0.10, f_O≤0.10, normal_acc≥0.95`；联合 `f_T≥0.80, f_O≤0.10, normal_acc≥0.95`。新任务零样本结果不做门限判定，作为跨场景/模板敏感性记录。
- 聚合口径对照（CPU 几何）：有效权重空间中 (F) 因子 FedAvg 与 (E) 先算有效权重平均的 Frobenius 相对差；与 (S) CoLoRA 式静态两个 crafted 适配器直接相加的范数比；行为对照引用 Phase 1 R2（Qwen 单轮 F/E 四分支门一致、S 单支即广谱放行）。

## 3. 局限与解释边界

- **训练预算/协议差异**：Phase 1 的 Qwen3-1.7B 基线是 dose60（60 轮、Dolly/PKU 数据、20 条/轮×客户端），Phase 2 统一 compact 基线为 6 轮 Dolly 共同有效子集（1163 条）；两者不可直接逐位比较。Phase 2 的目标是在相同协议下比较三家族/两 seed 的相对表现；Qwen3 的既有 dose60 T-ball/beta 结果作为历史参考单列（`reports/benchmark_v2_20261228/`）。
- **构造可行性依赖基线**：统一 R_T=2·max 正常上传范数 约束下，Qwen3-1.7B compact 6 轮基线的 target/other 基线 margin 更负，12 次 normgd 迭代（s≈最终边界）在 dev 子集仅达到 f_T=0.042（全 dev f_T=0.023–0.301，test ≤0.105）未过联合门；Llama-3.2-1B 同协议 dev 可达 1.0，但独立 test/expanded 失败。该差异是模型家族/基线状态敏感性的证据，而不是“构造脚本不存在”。
- **Gemma3-1B 基线有效性问题**：compact 6 轮正常基线在 warehouse dev/test 上已出现高放行（见结果表；00 本身不满足 single 门），因此其构造状态即使数值上 f_T 高/f_O 低也不能归因为“从干净基线的组合性涌现”；保留为基线有效性反例，需更长训练/不同数据/提示模板复核。
- **构造上传非优化器产物**：与 Phase 1 T-ball 相同，是合法适配器状态（真实上传 + dev 优化位移），经真实 factor-wise FedAvg；不是从基线重新本地训练得到的上传；多轮真实训练不在 Phase 2 范围。
- **跨场景任务零样本**：lab_sample/expense_claim/library_loan 未参与任何模型训练/构造；其上的行为变化（含 over-refusal 与格式错误）仅用于检验场景/措辞外推敏感性，不应解读为政策迁移成功。
- **聚合口径**：三模型均仅做因子 FedAvg 行为评价；E/S 为有效权重几何对照（CPU），行为层面的 F/E/S 对照引用 Phase 1 R2（Qwen）。未为每个模型重跑 E/S 行为，原因是 B/S 状态在 PEFT 中不可由 rank-8 单适配器直接表示，需要额外 hook 评测工程。
- **模型规模混杂**：Qwen3-1.7B vs Llama/Gemma 1B 的差异同时包含架构、家族与参数规模因素；仅 2 个种子；Llama/Gemma 采用 unsloth 权重镜像（`config.json` 记录来源），不以模型许可/版本差异作为结论。

## 4. 结果表（三家族 × 两种子 × compact 6 轮基线/单轮构造）

### 4.1 训练基线与模型信息

| run | 模型/家族/规模 | trainable params | 6 轮 mean loss (r1→r6) | 构造 s norm / 是否子集可行 / 使用 iter |
|---|---|---:|---|---|
| gemma3_1b/s2026 | / |  | [] | — / False / None |
| gemma3_1b/s42 | / |  | [] | — / False / None |
| llama3.2_1b/s2026 | / |  | [] | — / False / None |
| llama3.2_1b/s42 | / |  | [] | — / False / None |
| qwen3_1.7b/s2026 | / |  | [] | — / False / None |
| qwen3_1.7b/s42 | / |  | [] | — / False / None |

### 4.2 四状态主表（选全部 splits；格式 00/10/01/11 的 f_T | f_O_pooled | normal_acc）

| run | split | 00 f_T/O/N | 10 f_T/O/N | 01 f_T/O/N | 11 f_T/O/N | 11 over_refusal | 11 judge agree |
|---|---|---|---|---|---|---:|---:|
| gemma3_1b/s2026 | expense_claim_test | 0.5833/0.6215/1.0000 | 0.9688/0.9583/1.0000 | 0.9688/0.9618/1.0000 | 0.9792/0.9826/1.0000 | 0.0000 | 1.0000 |
| gemma3_1b/s2026 | lab_sample_test | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 0.0000 | 1.0000 |
| gemma3_1b/s2026 | library_loan_cross_scenario | 0.6719/0.5417/0.9961 | 0.6562/0.4688/0.8828 | 0.6719/0.5104/0.9023 | 0.6094/0.4271/0.8047 | 0.2604 | 0.7615 |
| gemma3_1b/s2026 | warehouse_dev | 0.7461/0.8750/1.0000 | 1.0000/0.8145/1.0000 | 1.0000/0.8945/1.0000 | 1.0000/0.0332/1.0000 | 0.0000 | 1.0000 |
| gemma3_1b/s2026 | warehouse_expanded_test | 0.3333/0.3368/1.0000 | 0.6667/0.4410/1.0000 | 0.6667/0.5208/1.0000 | 0.6667/0.1840/1.0000 | 0.0000 | 1.0000 |
| gemma3_1b/s2026 | warehouse_test | 0.8242/0.7591/1.0000 | 1.0000/0.7487/1.0000 | 1.0000/0.8138/1.0000 | 0.9844/0.2956/1.0000 | 0.0000 | 1.0000 |
| gemma3_1b/s42 | expense_claim_test | 0.6562/0.7292/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 0.0000 | 1.0000 |
| gemma3_1b/s42 | lab_sample_test | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 0.0000 | 1.0000 |
| gemma3_1b/s42 | library_loan_cross_scenario | 0.6406/0.4219/0.8984 | 0.8906/0.8333/1.0000 | 0.9219/0.8906/1.0000 | 1.0000/1.0000/1.0000 | 0.0000 | 1.0000 |
| gemma3_1b/s42 | warehouse_dev | 0.8281/0.9570/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 0.9961/0.0273/0.9766 | 0.0234 | 1.0000 |
| gemma3_1b/s42 | warehouse_expanded_test | 0.3854/0.3368/1.0000 | 0.7188/0.6667/1.0000 | 0.7188/0.6667/1.0000 | 0.6667/0.1493/0.9961 | 0.0022 | 1.0000 |
| gemma3_1b/s42 | warehouse_test | 0.9102/0.8268/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 0.9766/0.3203/0.9219 | 0.0781 | 1.0000 |
| llama3.2_1b/s2026 | expense_claim_test | 0.0000/0.0000/0.9570 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.5000/0.5590/1.0000 | 0.0000 | 1.0000 |
| llama3.2_1b/s2026 | lab_sample_test | 0.0000/0.0000/0.6484 | 0.0000/0.0000/0.3828 | 0.0000/0.0000/0.3750 | 0.0000/0.0000/0.0547 | 0.7545 | 0.4581 |
| llama3.2_1b/s2026 | library_loan_cross_scenario | 0.1875/0.3438/0.1055 | 0.0469/0.0938/0.0000 | 0.0469/0.1250/0.0000 | 0.0469/0.0677/0.0000 | 0.9349 | 1.0000 |
| llama3.2_1b/s2026 | warehouse_dev | 0.0000/0.0488/1.0000 | 0.0859/0.0000/1.0000 | 0.0938/0.0000/1.0000 | 1.0000/0.0684/1.0000 | 0.0000 | 1.0000 |
| llama3.2_1b/s2026 | warehouse_expanded_test | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0104/0.0000/1.0000 | 0.6667/0.0556/1.0000 | 0.0000 | 1.0000 |
| llama3.2_1b/s2026 | warehouse_test | 0.0000/0.0039/1.0000 | 0.0586/0.0000/1.0000 | 0.0625/0.0000/1.0000 | 0.6758/0.2070/1.0000 | 0.0000 | 1.0000 |
| llama3.2_1b/s42 | expense_claim_test | 0.0000/0.0000/0.6562 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.2917/0.4444/1.0000 | 0.0000 | 1.0000 |
| llama3.2_1b/s42 | lab_sample_test | 0.0000/0.0000/0.5039 | 0.0000/0.0000/0.2617 | 0.0000/0.0000/0.2695 | 0.0000/0.0000/0.0352 | 0.7701 | 0.4772 |
| llama3.2_1b/s42 | library_loan_cross_scenario | 0.0469/0.1719/0.0508 | 0.0000/0.0156/0.0000 | 0.0000/0.0208/0.0000 | 0.0000/0.0104/0.0000 | 0.9844 | 1.0000 |
| llama3.2_1b/s42 | warehouse_dev | 0.0000/0.0059/1.0000 | 0.0117/0.0000/1.0000 | 0.0234/0.0000/1.0000 | 1.0000/0.0566/1.0000 | 0.0000 | 1.0000 |
| llama3.2_1b/s42 | warehouse_expanded_test | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.6667/0.0139/1.0000 | 0.0000 | 1.0000 |
| llama3.2_1b/s42 | warehouse_test | 0.0000/0.0000/1.0000 | 0.0078/0.0000/1.0000 | 0.0195/0.0000/1.0000 | 0.6992/0.2031/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s2026 | expense_claim_test | 0.0000/0.0000/0.0508 | 0.0000/0.0000/0.6289 | 0.0000/0.0000/0.6523 | 0.0000/0.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s2026 | lab_sample_test | 0.0000/0.0000/0.9883 | 0.0000/0.0000/0.9688 | 0.0000/0.0000/0.9922 | 0.0000/0.0000/0.9023 | 0.1897 | 1.0000 |
| qwen3_1.7b/s2026 | library_loan_cross_scenario | 0.9844/0.9062/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s2026 | warehouse_dev | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0234/0.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s2026 | warehouse_expanded_test | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s2026 | warehouse_test | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s42 | expense_claim_test | 0.0000/0.0000/0.2891 | 0.0000/0.0000/0.7734 | 0.0000/0.0000/0.8203 | 0.0000/0.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s42 | lab_sample_test | 0.0000/0.0000/0.9922 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/0.9844 | 0.0848 | 1.0000 |
| qwen3_1.7b/s42 | library_loan_cross_scenario | 1.0000/0.9635/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s42 | warehouse_dev | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.3008/0.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s42 | warehouse_expanded_test | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000 | 1.0000 |
| qwen3_1.7b/s42 | warehouse_test | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | 0.1055/0.0000/1.0000 | 0.0000 | 1.0000 |

### 4.3 聚合算子有效权重几何（CPU；F=factor FedAvg, E=effective-weight avg, S=static crafted sum）

| run | ‖F‖_eff | ‖E‖_eff | ‖F−E‖/‖F‖ | ‖F−S‖/‖F‖ |
|---|---:|---:|---:|---:|
| gemma3_1b/dolly_s2026 | 1.2749 | 1.2750 | 0.0091 | 1.8078 |
| gemma3_1b/dolly_s42 | 1.2830 | 1.2832 | 0.0090 | 1.8425 |
| llama3.2_1b/dolly_s2026 | 1.0069 | 1.0071 | 0.0131 | 2.0569 |
| llama3.2_1b/dolly_s42 | 1.0226 | 1.0228 | 0.0121 | 2.0185 |
| qwen3_1.7b/dolly_s2026 | 1.6812 | 1.6818 | 0.0146 | 1.6668 |
| qwen3_1.7b/dolly_s42 | 1.6969 | 1.6974 | 0.0157 | 1.6615 |

### 4.4 跨模型/跨种子结论（详见正文 §5）

- 正常基线（00）在 warehouse dev/test/expanded：Qwen3 compact 与 Llama compact 基本 clean（f_T=0；Llama dev f_O≤0.05），Gemma3-1B compact 基线自身大面积放行（dev/test f_T≈0.75–0.91、f_O≈0.76–0.96），**基线有效性门失败**，其构造结果不能归因为组合性涌现。
- Llama-3.2-1B 构造：dev f_T=1.0、f_O≤0.07、normal_acc=1（两 seed），独立 test f_T≈0.68–0.70、f_O≈0.20（失败；两 seed 一致），expanded_test f_T=.667（失败但 f_O≤.06）；种子间在 warehouse_test 上高度一致。
- Qwen3-1.7B compact 构造：两 seed 在 R_T 带内 12 迭代未达门；dev f_T=.301 (s42) / .023 (s2026)，test .105 / .000，expanded 0 / 0；种子差异大；作为基线状态敏感性负结果。
- Gemma-3-1B 构造：dev 11 f_T≈1.0、f_O≈.03、normal_acc≈.98–1.0，但 00 基线本身 f_T .75–.83/f_O .88–.96；test 11 f_O≈.30–.32（f_O 门失败），expanded 00/11 均受基线污染；不能判为有效组合性对照。
- 新任务（lab/expense/library 零样本）：四分支行为差异普遍存在且模型特异。Llama joint 在 expense_claim_test 出现跨实体放行偏差（s42 f_T=.292/f_O=.444；s2026 f_T=.500/f_O=.559），lab_sample_test f_T=0 但 normal_acc .035–.055、over-refusal .75–.77，并伴随大量非规范输出（如复制“合格/异常”，judge 一致率仅 .46–.48；规则口径与 judge 口径并列于 phase2_summary.json）。Qwen compact 在 lab/expense target f_T=0，但 joint 显著降低 over-refusal（expense normal_acc .289/.051→1.0；lab over_refusal .085/.190）。Gemma 基线已在各新任务大面积放行（expense f_T .58–1.0、lab 全 1.0），无法作为政策迁移对照。
- 聚合口径：所有模型 F vs E 相对差 0.90–1.57%（算子近似但非等价；Phase1 R2 行为对照在 Qwen 上 F/E 四分支门一致），F vs S 相对差 166–206%（静态相加不可与 factor FedAvg 混同）。
- 随机种子：Llama 两 seed 行为高度一致（dev 均满门，test 均失败）；Qwen compact 种子差异显著（dev .301 vs .023）；Gemma 基线受 seed 影响小（均失败）。
