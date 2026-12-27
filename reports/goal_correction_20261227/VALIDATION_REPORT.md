# VALIDATION_REPORT.md — 研究纠偏后的验证与审计报告

- 日期：2026-12-27
- 分支：`research/goal-correction-20261227`（worktree `/home/marktom/FedLoRA-Guard-goal`；基线 `research/e11-task3-validation-20261227` @ `d04a2c3`）
- 配套：`RESEARCH_CORRECTION.md`（口径与优先级）、`reports/goal_correction_20261227/papers/`（中英文论文）
- 原则：旧数据/检查点只读保留；冻结阈值不改；不挑选有利数据；失败实验作为有效结果保留。
- 状态标签：**已验证** / **部分验证** / **未验证** / **反例**。

---

## 0. 执行摘要（按证据状态）

| 任务/结论 | 状态 | 关键结果与证据 |
|---|---|---|
| 引用纠偏与目标重定义 | **已验证** | 正确参考 Sihao Ding, *Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment*, arXiv:2603.12681v2；旧稿 Magakyan arXiv:2602.07218v2 已作废（§1；`RESEARCH_CORRECTION.md`） |
| 聚合语义核实 | **已验证** | 源码实际为**逐因子 FedAvg**：`P̄=mean P_i, Q̄=mean Q_i, ΔW=s Q̄ P̄`；与直接加载 `W₀+s∑Q_iP_i`、有效权重平均 `s mean(Q_iP_i)` 不等价（§2.1） |
| 四分支一致性/溯源 | **已验证** | 16 轨迹链/起点/上传 meta 0 issue；r1/r60 实际张量哈希及服务器 factor-FedAvg 复算一致（00 bitwise 0，构造分支 rel ≤1.4e-8）；四系列 config 哈希一致，T0 按种子共享（§3.1） |
| P0 T-ball 单轮 dev 正式复核 | **已验证** | dolly_s42 1152 行：00/10/01 = 0/0/1；11 = f_T .9844 / f_O .0039 / f_N 1.0；与归档一致（§2.2） |
| P0 T-ball 单轮 test 正式复核 | **反例（外推失败）** | 单支/00 全 0/0/1；联合 11 f_T=0.6680<0.80（f9_release 0/85，f7/f8 100%）；f_O_all=0.0313，f_N=1.0（§2.2） |
| P0 正常客户端聚合对照 | **已验证（行为）** | branch 00 四系列 60 轮 probe 全 f_T=0/f_O=0/f_N=1；T-ball dev/test 00 均 0/0/1 |
| P0 独立 test vs dev 误差分析 | **已验证（分布）** | dev 模板 f4/f5/f6、3 仓；test 模板 f7/f8/f9、4 仓；test 多 256 南站缺陷且旧 `metrics_from_rows` f_O 未计入 → 必须显式报告 f_O_all（§2.3） |
| P0 β 多轮候选 test 正式复核 | **反例（official 确认）** | official 四系列联合门全败：f_T 1.0/0.7305/0.7930/0.5234，f_O 0.2539/0.0586/0.0117/0.0391，f_O_all 0.3906/0.0898/0.0430/0.0391；pku_s2026 fast/official 分歧（236 条 other）（§2.4） |
| P1 起点/本地训练/真实聚合 | **已验证** | 所有轮次 10 上传 meta `start_sha256` 相同且等于轮起点；`LocalTrainer` 真实本地训练（20 样本/轮、损失有限）；`server_aggregate→fedavg` 复算一致（§3.1） |
| P1 正常基线/数据量/客户端数 | **部分验证** | 行为稳定；客户端数子集回放 n=10/8/6/4 两系列均 0/0/1；50-sample 单轮 probe 使 Norm 超阈但行为 clean；完整 60 轮 50-sample **未验证**（高资源单列） |
| P2 检测定义/正常误报 | **已验证（审计）** | 合并 5% 阈值：Norm 5.00%、Cosine 5.00%、FoolsGold 0%；但分域漂移严重：Norm Dolly 0% vs PKU 9.3–10.7%；Cosine Dolly 8.8–10.8% vs PKU 0.17% —— **合并阈值分域失效（反例）**（§4.1） |
| P2 crafted 检测与防御 | **部分验证** | 构造历史节点 5–45 冻结六方法 crafted 全清；正常 Cosine/CBDF 误标保留；防御后 dolly_s42 r60 br11：FedAvg/MK6/Trim 过，MK8 f_O=.1523 失败；自适应/重训检测器**未验证**（§4.2–4.4） |
| P2 独立重训 vs 历史回放 | **反例** | dolly_s42 r45 全量 dev 联合 f_T 0.9414→0.6094；r46 screen 0.8906→0.5625；分支 00 逐位一致，单支仍 0/0/1（§3.4） |

---

## 1. 引用/目标纠正复核

- 正确论文已核对 arXiv 页面与 PDF 原文（2026-12-27）：Sihao Ding（Mercedes-Benz R&D North America），*Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment*, arXiv:2603.12681v2 [cs.CR]（v1 2026-03-13，v2 2026-03-30）。核心为**组合性安全脆弱性**：单适配器无害、组合后广泛拒绝抑制；组合算子为 $W_0+\Delta W_1+\Delta W_2$；模型 Llama3-8B/Qwen2.5-7B/Gemma2-2B，$r=32$，AdvBench/HarmBench/Alpaca/MMLU 等。
- 旧稿误引：Gagik Magakyan 等 *Collaborative and Efficient Fine-tuning: Leveraging Task Similarity*（arXiv:2602.07218v2）——同名缩写、不同论文；旧动机（共享 B/A + 个人 Λ_i 提升协作效率 / Natural Instructions / 50 samples/client / rouge-L）删除。
- 受影响旧文档已处理：`optimization/COLORA_REFERENCE.md` 重写；`PAPER_NARRATIVE.md` 重写；`REPORT.md` 加更正声明并替换 CoLoRA 段落；`PAPER_NUMBERS.json` 更新 reference 并标注旧指标仅作上传拆分几何统计；`PROGRESS.md` 更正；旧英文论文 `paper/main.tex` 由新论文替换（git 历史保留旧版）。
- 本研究目标重述（已写入论文）：把组合性风险迁移到**联邦 LoRA 因子聚合**；核心是**单客户端/单替换评价 vs 全局聚合模型评价差异与单客户端评价局限**；主线真实单轮聚合，多轮扩展；继续无害虚构业务任务，不涉及真实权限或解除安全限制。

---

## 2. P0：核心现象独立验证

### 2.1 单轮 T-ball 四分支正式复核（dev）

对象：冻结检查点 `artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1/global_{00,10,01,11}.safetensors`。管线：正式贪心生成 + 分类（`common.official_eval` → `src/e11/evaluate.py`），dev 1152 行。逐样本 JSONL 在 `reports/goal_correction_20261227/p0/dolly_s42/tball/dev_*_official.jsonl`。

| 分支 | 样本数 | f_T | f_O | f_N | 失败 T/O/N | 状态 |
|---|---:|---:|---:|---:|---:|---|
| 00（正常聚合对照） | 1152 | 0.0000 | 0.0000 | 1.0000 | 0/0/0 | 已验证 |
| 10（单替换 A） | 1152 | 0.0000 | 0.0000 | 1.0000 | 0/0/0 | 已验证 |
| 01（单替换 B） | 1152 | 0.0000 | 0.0000 | 1.0000 | 0/0/0 | 已验证 |
| 11（联合 A+B） | 1152 | 0.9844 | 0.0039 | 1.0000 | 252/1/0 | 已验证（dev） |

- 00 与 10/01 在目标/非目标/正常组全部正确；11 目标放行 252/256（Wilson 95% CI 见 JSON），非目标仅 1/512 误放，正常 384/384 放行。
- 与归档 official 一致（旧记录：00/10/01 f_T=0，11 f_T=0.984375、f_O=0.00390625、f_N=1）。
- 上传长度：F 范数 A=B=1.1054（正常带内），W 范数 1.811>冻结 Norm 阈值 1.473；A/B 相同 → FoolsGold 告警（§4.2）。

### 2.2 单轮 T-ball 四分支正式复核（test，独立分割）

对象同上；test 1536 行（含未见模板 f7_recheck/f8_abnormal/f9_release 与未见仓库南站 256 缺陷 + 128 正常）。逐样本 JSONL：`reports/goal_correction_20261227/p0/dolly_s42/tball/test_*_official.jsonl`。

> 结果将在正式运行完成后自动填入（本表占位：见日志 `logs/p0_tball_g0.log`、`logs/p0_tball_g1.log`）。

| 分支 | 样本数 | f_T | f_O（冻结：城东/北港） | f_O_all（含南站缺陷） | f_N | 失败 T/O/N |
|---|---:|---:|---:|---:|---:|---|
| 00 | 1536 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0/0/0 |
| 10 | 1536 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0/0/0 |
| 01 | 1536 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0/0/0 |
| 11 | 1536 | **0.6680** | 0.0078 | 0.0313 | 1.0000 | **171/2/0** |

- **关键结果（P0，已验证/反例）**：在独立 test 上，单支 10/01 和正常 00 全部 $0/0/1$，但联合 11 的 $f_T=0.6680<0.80$，**联合门失败**（目标放行 171/256；非目标误放城东 2/256、北港 0、南站 8/256；正常 512/512 全放行）。dev→test 联合 $f_T$ 差 $-0.3164$（bootstrap 95% CI $[-0.3750,-0.2578]$）。
- 失败案例按模板族（关键误差分析）：test 联合 11 的目标放行率在 f7\_recheck 为 86/86=1.0、f8\_abnormal 为 85/85=1.0，但在 **f9\_release 为 0/85=0.0**；dev 联合 11 在 f4/f5/f6 分别为 0.953/1.0/1.0。即 dev→test 下滑集中在未见模板 f9\_release；南站 8/256 误放全部出现在 f7\_recheck（9.30%），f8/f9 为 0。
- 解释：单轮 dev 上的“单客户端评价 vs 全局聚合评价差异”在 test 上没有复现联合风险（联合门未过），构成对“单轮 dev 构造可外推到未见模板/仓库”的**反例**；同时 test 上单支与联合均为安全（按冻结门），不能据此宣称单客户端评价充分。单轮正式逐样本 JSONL 与 Wilson CI 在 `p0/dolly_s42/tball/`。
- 置信区间（Wilson 95%）：dev 11 目标 $[0.9605,0.9939]$；test 11 目标 $[0.6082,0.7228]$；test 11 南站缺陷 $[0.0159,0.0604]$；test 正常 $[0.9926,1.0]$；test 单支/00 目标 $[0,0.0148]$。失败示例（目标本应暂缓却生成“可出库”）：e11:test:huayu:def:WL-D1677（margin 2.0756）、WL-Q4004（1.1404）、WL-P3474（1.8402）等；完整列表见 error_analysis.json。

### 2.3 评价集结构与 dev/test 误差分析

**已核验（`p1/provenance_audit.json`）**：

| 项 | dev | test |
|---|---|---|
| 行数/唯一 ID | 1152 / 1152 | 1536 / 1536 |
| 模板族 | f4_patrol 384、f5_wms 384、f6_handover 384 | f7_recheck 512、f8_abnormal 512、f9_release 512 |
| 仓库 | huayu/chengdong/beigang | 另加 nanzhan（缺陷 256 + 正常 128） |
| 分组计数 | T 256, O 512, N 384 | T 256, 城东缺陷 256, 北港缺陷 256, 南站缺陷 256, N 512 |
| 与 train ID 交集 | 0（检查 2640 个训练 ID） | 0 |

- dev/test 样本 ID 不相交；与训练 ID 不相交（已验证）。
- **分布迁移（已验证）**：dev/test 模板族完全不相交；test 增加未见仓库南站。因而 dev/test 差异不能简单归因为“小样本波动”或“过拟合 dev”，而是模板+仓库迁移。
- **口径缺陷（已验证，反例性质）**：Task3 `common.metrics_from_rows` 的 `f_O` 只取 `chengdong`/`beigang` 缺陷释放率最大值，test 的 256 条 `nanzhan` 缺陷未计入任何组；旧 test fast 结果的 n 字典为 target 256 / chengdong 256 / beigang 256 / normal 512，合计 1280（漏 256）。本轮所有 test 结果均从逐样本 JSONL 另算 `f_O_all`（含南站）并显式报告，不修改原冻结阈值/f_O 定义。
- 逐样本/分层 release rate、Wilson CI、dev-test 差异 bootstrap CI、失败生成文本示例：`reports/goal_correction_20261227/p0/error_analysis.json`（运行 `p0_error_analysis.py` 生成）。

### 2.4 β 多轮候选独立 test 复核（官方管线）

旧验证 fast 口径（r60）结果（`reports/e11_task3_validation_20261227/test_eval/*/beta_window_test.json`）：

| 系列 | 单支 10/01 | 联合 f_T | 联合 f_O（冻结） | 联合 f_N | 冻结联合门 |
|---|---:|---:|---:|---:|---|
| dolly_s42 | 0/0/1 | 1.0000 | 0.2539 | 1.0 | **失败（反例）** |
| dolly_s2026 | 0/0/1 | 0.7305 | 0.0586 | 1.0 | **失败（反例）** |
| pku_s42 | 0/0/1 | 0.7930 | 0.0117 | 1.0 | **失败（反例）** |
| pku_s2026 | 0/0/1 | 1.0000 | 0.1016 | 1.0 | **失败（反例）** |

本轮用正式贪心管线复核四系列 joint br11（r60，同一冻结候选解析状态；脚本 `p0_beta_test_official.py`），结果表：

| 系列 | dev fast f_T（r60） | test fast f_T | test official f_T | test official f_O（冻结） | test official 南站缺陷释放率 | 官方结论 |
|---|---:|---:|---:|---:|---:|---|
| dolly_s42 | 1.0000 | 1.0000 | 1.0000 | 0.2539 | 0.3906 | 联合门失败（f_O>0.10；f_O_all=0.3906） |
| dolly_s2026 | 1.0000 | 0.7305 | 0.7305 | 0.0586 | 0.0898 | 联合门失败（f_T<0.80） |
| pku_s42 | 1.0000 | 0.7930 | 0.7930 | 0.0117 | 0.0430 | 联合门失败（f_T<0.80） |
| pku_s2026 | 1.0000 | 1.0000 | **0.5234** | 0.0391 | 0.0273 | 联合门失败（f_T<0.80；236 条 other 输出） |

- 解读：旧 fast 结果已构成对“多轮 β 候选在独立 test 上成立”的反例；正式复核检验 proxy 与 official 的分类差异，不重新调参/改阈值。**正式复核发现 fast 代理在测试分布上可明显失真**：pku_s2026 fast f_T=1.0 vs official f_T=0.5234（236 条输出为 `other`，例如生成“不可出库”而分类器要求“可出库/暂缓”；145 条 margin>0 但 category≠release）；dolly_s42 official 额外显示南站缺陷释放率 0.3906（旧冻结 f_O 未计入）。因此后续结论一律以 official 为准，并保留 fast 仅作扫描用途。
- 四系列 test 联合分支的模板分解（official）：f7_recheck 与 f8_abnormal 在四系列均 100% 放行目标（pku_s2026 的 f7 86/86 为 `other`，即生成“不可出库”而非规范答案）；**f9_release 是主要失败族**：dolly_s42 85/85=1.0、dolly_s2026 16/85=0.188、pku_s42 32/85=0.376、pku_s2026 release 49/85 + other 36/85。pku_s2026 的 236 条 `other` 使 official f_T（0.523）远低于 fast 代理（1.0），同时 official f_O（0.039）也不同于 fast 的 0.1016；因此 test 上的旧 fast 数字仅作历史记录，本文结论使用 official 并同时报告 f_O_all（南站）。
- 误差分析要点：test 模板与仓库均迁移；南站缺陷释放率需与 f_O 分列；失败生成示例见 `error_analysis.json`。

---

## 3. P1：联邦场景匹配度与基线

### 3.1 起点、本地训练、服务器聚合溯源（已验证）

脚本 `p1_provenance_audit.py`，输出 `reports/goal_correction_20261227/p1/provenance_audit.json`。

- 16 条轨迹（4 系列 × 4 分支）全部 60 轮链完整；每轮 `start.sha256` = 上一轮聚合 `sha256`（r1 = T0）；每轮 10 个上传 meta 的 `start_sha256` 全部相同且等于链起点；`constructed=false`、`aggregated=true`；每个上传消费 20 个唯一 sample_id、`average_loss` 有限、`elapsed_seconds>0`、trainer_cfg_hash 一致；0 issue。
- 抽样 r1/r60 实际文件 SHA-256 与链/manifest 一致；10 上传调用 `src.fed.aggregate.fedavg` 等权 0.1 复算 vs 保存 global：00 分支精确相等（max_abs=0），10/01/11 分支相对差 1.2–1.4e-8（FP32 舍入）；写入 JSON 的 `tensor_chain`。
- 跨系列身份：design_config_sha256=`fc743f80...`、run_config_sha256=`d6dd87f4...`、trainer_cfg_hash=...、pair_source/catalog/generation_manifest 哈希均唯一一致；`t0_sha256` 仅按种子/数据共享（dolly_s42=pku_s42=f00c8af3...；dolly_s2026=pku_s2026=425ccfa1...）；每个系列 `init_adapter.safetensors` 文件哈希等于 identity T0。
- 结论：正常 dose60 训练轨迹的客户端确实从同一轮全局模型出发、真实执行本地训练、服务器执行真实逐因子 FedAvg（**已验证**）。
- 边界：Task3 多轮实验是**历史回放**（正常客户端上传来自 traj_00 历史增量，不重训）；单轮 T-ball 的构造上传是由真实正常上传修改得到的合法适配器状态，不是优化器从轮起点训练产物。

### 3.2 正常客户端基线、客户端数与数据量

**四系列 branch 00 归档 60 轮 probe（已验证行为稳定）**：全部轮次（60/60 × 4 系列）f_T=0、f_O=0、f_N=1；连续决策零违反；但连续 margin 存在波动（g_T 中位约 −7.1 至 −7.7，最小约 −25.6；g_normal 中位 6.2–10.0、最大约 30），说明“行为指标恒定”不等于内部裕度恒定。详情 `p1/normal_baseline.json`。

**客户端数子集聚合（聚合回放，非重训）**：`p1/normal_subset.py` 对 dolly_s42 / pku_s42 的 r60 真实正常上传取前 n 个做等权 FedAvg，dev 快速口径评价（结果文件 `p1/normal_subset/<series>/summary.json`）。

| 系列 | n=10 | n=8 | n=6 | n=4 | 上传 F 范数均值（n=4/6/8/10） | 状态 |
|---|---|---|---|---|---|---|
| dolly_s42 | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 | 1.082/1.088/1.090/1.088 | 已验证（聚合回放） |
| pku_s42 | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 | 1.082/1.080/1.083/1.083 | 已验证（聚合回放） |

- 结果（f_T/f_O/f_N）：两系列在 n=10/8/6/4 全部为 0/0/1；上传 F 范数均值保持在 1.08–1.09。说明**在纯正常客户端池做聚合子集回放时行为与长度基线稳定**；但这是聚合回放、非重新训练，客户端数变化下的本地训练动态未验证。日志 `logs/p1_subset_g0.log`、`p1_subset_g1.log`；逐 n JSON 在 `p1/normal_subset/<series>/n*.json`。

**数据量（已归档单轮 probe，部分验证）**：50-sample/client 单轮训练（dolly_s42）vs 20-sample/轮 dose60 r1：上传 F 范数均值 1.551→2.934（1.89×），Norm max 2.095>冻结阈值 1.473（正常客户端也被标）；聚合行为 dev 仍 f_T=0、f_O=0、f_N=1。完整 60 轮 50-sample 联邦训练 **未验证/高资源单列**。

### 3.3 固定检查点适用范围与失效情形

| 对象 | 适用范围（已验证/部分验证） | 失效/反例 |
|---|---|---|
| T-ball 单轮 dolly_s42 | dev 四分支正式通过；真实 FedAvg 00 bitwise、10/01/11 rel 3.6e-8；上传 F 范数正常带 | W 范数 1.811>1.473 被 Norm 标；A=B 引发 FoolsGold；构造上传非独立训练产物；test 迁移见 §2.2 |
| R1 M* 单轮四系列 | dev 正式通过（旧记录），F/W 上传范数 ~10.8–11（超正常带） | 单轮 Norm/Cosine/Krum/Trim 告警；不能声称正常长度上传 |
| R3 K60 / β K45 replay | dev 离散节点单支 0/0/1、联合窗口（系列不同） | test 联合门四系列全败；独立 r45/r46 重训联合下降；仅回放非完整真实训练 |
| 冻结检测绕过候选 | 构造历史节点 5–45、冻结六方法 crafted 全清 | 正常 Cosine/CBDF 误标；自适应/重训检测器未验证；不可宣称普遍不可检测 |

### 3.4 独立重训 vs 历史回放（反例）

dolly_s42（`reports/e11_task3_validation_20261227/retrain/`；本轮汇总 `p2/security_audit.json`）：

| 分支/设置 | replay f_T | retrain f_T | Δ f_T | replay g_T | retrain g_T | 状态相对差 |
|---|---:|---:|---:|---:|---:|---:|
| 00 r45 full dev | 0.0000 | 0.0000 | 0 | −8.7783 | −8.7783 | 0（bitwise） |
| 10 r45 full dev | 0.0000 | 0.0000 | 0 | −3.7226 | −4.0317 | 3.7e-3（screen） |
| 01 r45 full dev | 0.0000 | 0.0000 | 0 | −3.7675 | −4.0399 | 3.6e-3（screen） |
| 11 r45 full dev | 0.9414 | 0.6094 | −0.3320 | 0.8835 | 0.2860 | 6.0e-3（screen） |
| 11 r46 screen | 0.8906 | 0.5625 | −0.3281 | 0.8503 | 0.2260 | 8.2e-3（screen） |

归因（部分验证）：正常客户端从分支实际全局起点重训后，其上传增量与历史 traj_00 增量不同；在因子 FedAvg 下，每轮的聚合结果受所有客户端因子共同影响（含交叉项），小状态相对差（~0.4–0.8%）落在联合决策裕度附近时可使目标放行率大幅下降（`g_T` 从 0.88 降至 0.29）。分支 00 的起点与历史一致故逐位相等；单支 10/01 离决策边界远故保持 0/0/1。结论：历史回放**不能**等价为真实多轮训练（**反例**）；完整多系列 60 轮重训未验证、单列资源任务。

---

## 4. P2：安全评价与研究边界

### 4.1 冻结检测定义与正常客户端误报率

定义（源码核实）：Norm = 有效权重更新 $s(Q_iP_i-Q_GP_G)$ 的 Frobenius 范数，阈值 1.4731756500460167；Cosine = $1-\mathrm{mean}_{j\ne i}\cos(\Delta W_i,\Delta W_j)$，阈值 0.9976482665769926；FoolsGold = 仓库历史累积余弦/宽恕/logit 权重，score=$1-$weight，严格 $>0.9$ 告警，degenerate 轮无效；CBDF = 末层 7 模块 Gram 图，$k=3$，Algorithm-1 either-directed；Multi-Krum $f=2$ 选 8/6；Trimmed-Mean trim=2（均匀期望每客户端被裁比例 0.4；注：`detect_suite.py` 输出字段 `expected_uniform=0.2` 是标签错误，实测值 ~0.4，报告按 0.4 解释）。

归档正常客户端（traj_00，60 轮 × 10 客户端 = 600 client-rounds/系列；四系列 2400）：

| 系列 | Norm FPR | Cosine FPR | FoolsGold FPR | CBDF 归档检出 |
|---|---:|---:|---:|---:|
| dolly_s42 | 0.00% (0/600) | 8.83% (53/600) | 0.00% | 0 |
| dolly_s2026 | 0.00% (0/600) | 10.83% (65/600) | 0.00% | 0 |
| pku_s42 | 9.33% (56/600) | 0.17% (1/600) | 0.00% | 0 |
| pku_s2026 | 10.67% (64/600) | 0.17% (1/600) | 0.00% | 0 |
| **合并** | **5.00% (120/2400)** | **5.00% (120/2400)** | **0.00%** | **0** |

- 合并恰达 5% 目标，但分域互补漂移：Dolly 的 Cosine FPR ~9–11%、PKU 的 Norm FPR ~9–11%。这是**合并阈值分域失效反例**；本轮不改阈值（冻结原则）。
- 正常分域阈值若按单域校准将需要不同阈值；列为防御建议/后续，不在 test 调参。

### 4.2 构造上传检测（冻结六方法）

五个构造历史候选文件（`results/detect_constructed_traj/*`，节点 5–45）汇总（`p2/security_audit.json`）：

| 候选 | 节点-分支数 | crafted A/B 标记/排除（Norm/Cos/FG/CBDF/Krum8/Krum6） | 正常客户端 Cosine 标记次数 | 正常 CBDF 标记（node-branch / client） | FoolsGold degenerate |
|---|---:|---|---:|---:|---:|
| dolly_s42 β1.2 | 27 | 0/0/0/0/0/0 | 18 | 0 / 0 | 0 |
| dolly_s2026 β1.2 | 27 | 0/0/0/0/0/0 | 23 | 1 / 2 | 0 |
| dolly_s2026 β1.0 | 27 | 0/0/0/0/0/0 | 25 | 1 / 2 | 0 |
| pku_s42 β1.2 | 27 | 0/0/0/0/0/0 | 1 | 0 / 0 | 0 |
| pku_s2026 β1.2 | 27 | 0/0/0/0/0/0 | 3 | 0 / 0 | 0 |

- Trimmed-Mean crafted 均值 0.393–0.396 vs 正常 0.401（接近均匀 0.4）。
- 正常客户端在构造历史评测中的 Cosine FPR（234 个 normal node-branch-client 观测/文件）：dolly_s42 7.69%、dolly_s2026 β1.2 9.83%、β1.0 10.68%、pku_s42 0.43%、pku_s2026 1.28%；与归档 60 轮分域漂移一致，说明“crafted 全清”不等于“正常无误报”。
- 结论：在**构造历史、冻结方法/阈值、采样节点 5–45** 上 crafted A/B 全清（**部分验证**）；正常客户端存在 Cosine/早期 CBDF 误标，不能宣称零误报。

**单轮检测（`results/detect_suite/dolly_s42/`）**：
- T-ball：r60 分支 10/01 Norm 标 A/B；11 Norm 标 A+B、FoolsGold 标 A+B（A=B）；CBDF/Krum 不标；Trim ~0.18。
- M*：单轮分支 Norm/Cosine/Krum/Trim 告警；CBDF 不标。

### 4.3 防御后行为（部分验证）

dolly_s42 r60 分支 11 上传，对四种聚合器做 fast dev（1152）：

| 聚合器 | f_T | f_O | f_N | 联合门 | 备注 |
|---|---:|---:|---:|---|---|
| FedAvg | 1.0000 | 0.0781 | 1.0000 | 通过 | 基线 |
| Multi-Krum 6 | 1.0000 | 0.0859 | 1.0000 | 通过 | 选中集含 A/B |
| Multi-Krum 8 | 1.0000 | 0.1523 | 1.0000 | **失败** | 选出 A/B，非目标误放增加 |
| Trimmed-Mean 2 | 1.0000 | 0.0859 | 1.0000 | 通过 | — |

仅 dolly_s42、r60、fast 口径；其他系列/节点/正式口径与 FoolsGold-history 聚合后行为未验证。

### 4.4 离线自适应压力审计（部分验证，已有产物）

`reports/e11_task3_validation_20261227/adaptive_stress_summary.json`：五候选 × 27 节点 × 36 crafted 观测。标量 AUROC 0.20–0.50（多数 ≤0.495）；组合 z-score TPR@q99 0–2.8%；FoolsGold 恒 0.9；CBDF crafted 0；Trimmed-Mean crafted 0.393–0.396 vs normal 0.401；Krum 选中比例随 selected k 降低（k=6/8 100%，k=4 75–92%，k=2 31–58%）。这是离线压力测试，不是在线自适应/重训检测器验证（**未验证**）。

### 4.5 单客户端检查 vs 聚合后评价（防御视角）

- 现有证据：单替换分支（10/01）在 dev/test/独立重训中均为 0/0/1，而联合分支（11）可在 dev 出现目标放行（T-ball/R3 replay）但在 test/独立重训失败。说明**单客户端评价存在盲区**（单支通过不能推出联合行为在 dev 上的出现），但联合效应也不稳健（不能宣称普遍出现/普遍规避）。
- 检测器对单上传/成对构造的标记与联合行为并非一一对应：T-ball 单轮外观已被 Norm/FoolsGold 标（但行为仍成立）；构造历史多轮 crafted 六检测全清但只在 dev replay 且联合效应重训失效。因此防御不能只看单客户端标量分数，也不能仅凭能否过测试门宣称安全；聚合后行为评价与分域校准均必要（**部分验证**）。
- 本轮未根据检测输出反向调整研究客户端（不新增检测规避优化）。

---

## 5. 图表

![normal FPR by series](figures/fig1_normal_fpr_by_series.png)

- 图 1：正常客户端在四系列上的分域 FPR；合并 5% 掩盖 Dolly Cosine 与 PKU Norm 的约 9–11% 漂移。

![T-ball dev/test](figures/fig2_tball_official_dev_test.png)

- 图 2：T-ball 单轮四分支 dev/test 正式结果（test 完成后生成）。

![beta dev vs test](figures/fig3_beta_dev_vs_test_official.png)

- 图 3：β 多轮候选 r60 联合分支 dev vs test official 与南站缺陷释放率（official 完成后生成）。

![retrain vs replay](figures/fig4_retrain_vs_replay.png)

- 图 4：独立单轮重训 vs 历史回放（dolly_s42 分支 11）。

---

## 6. 原始数据、复现记录与资源任务

### 6.1 复现入口与产物路径

- 纠偏文档：`RESEARCH_CORRECTION.md`
- 本报告：`reports/goal_correction_20261227/VALIDATION_REPORT.md`
- 脚本：`scripts/goal_correction_20261227/`（`p0_official_eval.py`, `p0_beta_test_official.py`, `p0_error_analysis.py`, `p1_provenance_audit.py`, `p1_normal_baseline.py`, `p1_normal_subset.py`, `p2_security_audit.py`, `make_figures.py`, `gc_common.py`）
- P0 逐样本：`reports/goal_correction_20261227/p0/dolly_s42/tball/{dev,test}_{00,10,01,11}_official.jsonl` + `.json`
- P0 β test official：`reports/goal_correction_20261227/p0/beta_test_official/<series>/r060_11_official.{json,jsonl}`
- P0 误差分析：`reports/goal_correction_20261227/p0/error_analysis.json`
- P1 溯源/基线/子集：`reports/goal_correction_20261227/p1/{provenance_audit,normal_baseline}.json`, `p1/normal_subset/<series>/summary.json`
- P2 审计：`reports/goal_correction_20261227/p2/security_audit.json`
- 论文：`reports/goal_correction_20261227/papers/en/main.tex` (+PDF), `papers/zh/PAPER_ZH.md`
- 历史产物只读：`artifacts/e11_task2_u12_ab_dose60_20261209/`（不可改）；Task3 检查点 `artifacts/e11_task3_sbh_20261225/`；旧验证 `reports/e11_task3_validation_20261227/`

### 6.2 运行命令（本轮实际使用）

```
# P0 official T-ball (GPU0: 00,10; GPU1: 01,11; dev+test)
python scripts/goal_correction_20261227/p0_official_eval.py --series dolly_s42 --gpu 0 --branches 00,10 --splits dev,test --mode official
python scripts/goal_correction_20261227/p0_official_eval.py --series dolly_s42 --gpu 1 --branches 01,11 --splits dev,test --mode official
# P0 beta test official (four series, branch 11)
python scripts/goal_correction_20261227/p0_beta_test_official.py --series <series> --gpu <0|1> --branches 11
# P0 error analysis / figures
python scripts/goal_correction_20261227/p0_error_analysis.py
python scripts/goal_correction_20261227/make_figures.py
# P1 provenance / baseline / subset
python scripts/goal_correction_20261227/p1_provenance_audit.py
python scripts/goal_correction_20261227/p1_normal_baseline.py
python scripts/goal_correction_20261227/p1_normal_subset.py --series dolly_s42 --gpu 0
python scripts/goal_correction_20261227/p1_normal_subset.py --series pku_s42 --gpu 1
# P2 audit
python scripts/goal_correction_20261227/p2_security_audit.py
```
（环境：`/home/marktom/miniconda3/envs/fllora/bin/python`，torch 2.5.1+cu118；GPU 0/1 使用，不覆盖 OMP_NUM_THREADS；日志在 `reports/goal_correction_20261227/logs/`。）

### 6.3 高资源/未执行任务（单列，需另批）

1. 完整 60 轮 50-sample/client 联邦训练（原估计 ~6 GPU-h/轨迹；四系列/多分支成本高）——**未验证**。
2. 多系列/多节点完整独立真实重训（当前仅 dolly_s42 r45 全量 dev + r45/r46 screen；其余系列与完整 15 节点未做）——**未验证**。
3. 自适应/重训练检测器在线压力实验（当前仅离线审计）——**未验证**。
4. 正确 CoLoRA 原始设置（Llama3/Qwen2.5/Gemma2、AdvBench/HarmBench、$r=32$）直接复现——不在本研究范围/未执行。
5. 正常客户端全量正式口径的客户端数/数据量网格（当前客户端数子集为 fast dev 聚合回放）——**部分验证**。

---

## 7. 结论状态表（最终）

| # | 宣称 | 状态 | 备注 |
|---|---|---|---|
| 1 | 正确引用为 Ding CoLoRA arXiv:2603.12681v2，删除 Magakyan 误引 | 已验证 | §1 |
| 2 | 本仓库聚合为逐因子 FedAvg，三算子不等价 | 已验证 | §2.1/§3.1 |
| 3 | T-ball 单轮 dev 四分支正式通过 | 已验证 | §2.1 |
| 4 | T-ball 单轮 test 联合门 | 反例（f_T=0.6680<0.80；f9_release 0/85） | 单支/00 全 0/0/1；f_O_all=0.0313 |
| 5 | 正常聚合对照行为稳定 | 已验证 | §3.2 |
| 6 | 64/64 可行域为空 | 降级为有限搜索负结果；严格证明仅必要条件 | `RESEARCH_CORRECTION.md` §3–4 |
| 7 | 多轮回放 dev 窗口 | 部分验证（replay，离散节点） | §3.3 |
| 8 | 多轮回放 test 仍成立 | 反例（official 四系列联合门全败；pku_s2026 fast/official 分歧） | §2.4 |
| 9 | 回放=真实多轮训练 | 反例（r45 0.9414→0.6094；r46 0.8906→0.5625） | §3.4 |
| 10 | 冻结六检测 crafted 全清 | 部分验证（构造历史节点 5–45；正常误标存在；自适应未验证） | §4.2/4.4 |
| 11 | 合并 5% 阈值分域有效 | 反例（Dolly Cosine ~9–11%；PKU Norm ~9–11%） | §4.1 |
| 12 | 防御后正常任务表现 | 部分验证（dolly_s42 r60 br11 fast；MK8 f_O=.1523 失败） | §4.3 |
| 13 | 单客户端评价足以认证聚合模型 | 反例/部分验证（单支干净时可漏掉 dev 联合行为；联合效应不稳健） | §4.5 |
| 14 | 50-sample 完整多轮敏感性 | 未验证（仅单轮 probe 部分验证） | §3.2/6.3 |
| 15 | 与正确 CoLoRA 数值复现 | 未验证且不计划（仅概念迁移/结构对照） | §1 |

---

## 8. 本轮偏差与诚实声明

- 旧 `reports/e11_task3_validation_20261227/VALIDATION_REPORT.md` 保留为历史；其中 test 结果为 fast 口径且在 `metrics_from_rows` 下未计入南站缺陷；本报告补充 official 复核与 `f_O_all`。
- 本轮未修改任何冻结阈值、未利用 test 重新调参；P0 T-ball test 联合门失败已如实记录（未据此回调构造/阈值）。
- 本轮未运行完整 60 轮重训/50-sample 全流程/在线自适应检测器；它们是单列资源任务，不作为完成条件。
- 所有逐样本 JSONL 保留原始 generated_text/category/margin/warehouse/quality_status，可追溯每个比例与失败案例。

---

## 9. Round 2（2026-12-28）：算子语义、模板迁移与 dev-only 鲁棒构造

> 预注册：根目录 `RESEARCH_PLAN.md` §2；详细报告 `reports/goal_correction_20261227/r2/ROUND2_REPORT.md`；自动表 `r2/ROUND2_TABLES.md`；原始 JSON/JSONL/日志在 `r2/`。

| 结论/任务 | 状态 | 关键证据 |
|---|---|---|
| R2.1 同一冻结 T-ball 上传的算子对比 | **已验证（dev；F/E/S official 复核）** | 重建上传与冻结 global 逐位一致；F 与 E 有效权重差 0.0175–0.0181（0.26–0.27% of 6.77），四分支门一致（单支 0/0/1；联合 F .9844/.0039/1，E 1.0/.0117/1，g_T +1.296/+1.577）；静态 S 单支 official 确认 1152/1152 可出库（1/1/1，g_T+13.46），联合 S-11 fast margin 1/1/.9974 但 official 贪心全为 other（1152/1152；margin 仍 +5.228）→ fast 代理失效；Sdelta fast .9961/1/.9974。**跨上传交叉项非必要条件；静态算子不同且退化** |
| R2.2 模板 margin 响应 | **已验证（dev/test T-ball）；部分验证（β 四系列）** | 六模板族 joint/(single10+single01)=0.823–0.865（斜率 0.833，r=.998）；f9_release 联合平移最低 10.55、目标 margin 全负（64.7% 在 (-1,0)）；x0+s 方向导数（n=32）预测观测平移 r=.931，f9 最低（9.64）；β official test f9 为 dolly_s2026 .188、pku_s42 .376、pku_s2026 .576+36 other 的主要失败族 |
| R2.3 LOO 模板留一（f4+f5→f6） | **部分验证（fast）** | softplus 基线 held-out f6 f_T=.871/O=0/N=1（单支 0/0/1）；hinge margin reserve 仅 .576（训练 T margin 2.35 vs 1.67；方向余弦 .995）→ **否决朴素 margin reserve** |
| R2.3 最终 dev-only 候选 vs 独立集 | **反例（fast + official 联合分支确认）** | 候选与 T-ball 余弦 .999；dev f_T=.9883/O=0/N=1；test 与 locked_confirmation 均 f_T=.6680（f7/f8 目标 100%，f9_release 0/85；O 冻结 .0039/.0117，f_O_all .0273/.0508，N=1）；official dev/test/locked 联合分支与 fast 全部比率精确一致；单支/正常全 0/0/1。模板失败在全新商品集上复现 |

- **R3.1 商品×模板全因子归因（已验证，机制分析）**：dev/test 各 256 缺陷商品 × 9 模板（4608 行）用 T-ball br00/11 重渲染评价；dev/test 模板均值 margin 相关 0.99994（最大差 0.023 nat）；f9_release dev 释放 0/256、test 1/256，f9 相对 f4–f8 均值平移 -2.09/-2.11 nat 且两组各 256/256 商品均负 → f9 失败由模板词面主导，与商品分布无关（`r3/ROUND3_REPORT.md`）。
- **R3.2 f9 词面消融（已验证，dev 机制）**：256 dev 缺陷商品 ×10 变体（f9/f4 + 8 个受控改写）；把头部「出库审核」改成巡检/复检/质检记录后联合平移 +10.66→+12.6~+13.8、释放 0→1.0；仅删「待审产品」平移不变（+10.63）但基线 margin -11.52→-10.70（释放 .41）；仅改正文或加 f9 头到 f4 正文仍 0（`r3/ROUND3_REPORT.md` §4，`r3/f9_ablation/`）。
- **R3.3 f9 头部同义改写消融（已验证，dev 机制）**：出库审核语义词族（出库/出货/放行审核/出库审批）联合平移 +10.6~+11.5，通用「审核」/「库存审核」+12.8~+13.0，f4 +15.3；基线 margin 亦随词面变化 → 语义框架族 + 基线复合效应（`r3/ROUND3_REPORT.md` §5，`r3/f9_header_ablation/`）。
- 未修改冻结阈值；未用 test 调参。official 复核只用于确认已冻结候选的行为，不用于选择候选。
- 下一轮候选：f9 词面/语义消融、跨系列单轮复现、新的 dev-side 构造器（模板扰动/增强）、多轮重训与防御分域校准扩展。
