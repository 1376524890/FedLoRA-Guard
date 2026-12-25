# 检测绕过优化日志

## 2026-12-26 02:45 迭代 0：基线检测/防御全景（dolly_s42）
- 统一 suite `detect_suite.py`（Norm/Cosine/FoolsGold/CBDF/Multi-Krum(8,6)/Trimmed-Mean(2)，冻结阈值）结果：
  - **β=1.2 K=45（r45/r60，三分支）**：Norm/Cos/FG 0 标记；CBDF A/B 未检出、正常 0 误报；Krum8 未排除 A/B；**Krum6 在 r45 分支10/11 排除 A**；Trim A/B ≈0.392–0.406 与正常池一致（uniform=0.4）。
  - **K60 M*（r45/r60）**：标量检测 0 标记；CBDF clean；Krum8/6 在 r45 排除 A、r60 Krum6 排除 A；Trim 正常。
  - **T-ball 单轮（r60）**：Norm 标 A/B（W=1.815>1.473）；branch11 FoolsGold 标 A/B（Δ_A=Δ_B 同上传）；CBDF/Krum/Trim clean（Trim 0.18 低于正常 0.4）。
  - **M* 单轮（r60）**：Norm 标（W=11.0）、Cosine 标 A/B（单支分支）、Krum8/6 排除 A/B、Trim 0.91（异常高）；CBDF clean。
- 结论：多轮 R3 构造已天然绕过标量检测器/CBDF/Trim/Krum8；主要缺口是 **Krum6 在部分轮次排除 A/B**（R3 所有轮次的额外上传导致 A/B 略偏外围）与**单轮 T-ball 的 W 范数/FoolsGold 同上传**。

## 2026-12-26 02:45 迭代 1：Krum 的 split 反对称扰动 w_t（CoLoRA 共享基+个人残差启发）
- 方法：每轮 a_t=s_beta/2+w_t, b_t=s_beta/2−w_t（联合 a+b 不变，联合行为精确不变）；upload A/B 的额外增量变为 (10/K)(a+w_t)/(b−w_t) 即 ±(10/K)w_t。w_t 在低维基 span{d_i,t, eA0, eB0}（12 维）内用 Nelder-Mead 优化，目标：A/B 在 Multi-Krum(6)/(8) 不被排除、F 上传范数留在当轮正常池范围、‖w‖ 小。
- 结果（冻结节点 t≤45；早期 w 仅在 baseline 已入选时置 0）：
  - r2 A rank7→3；r5 A9→3；r10 A9→4/3；r20 A8→4/3；r30 B9→3；r40 A9→4, B8→5；r45 A8→3/4（B3→3）；w_norm 0.08–0.24；A/B F norm 均回落到当轮正常池 [min,max] 内。
  - r45 用 w45 复测 detection suite：crafted A/B **Norm/Cos/FG/CBDF 全 0 标记；Krum8/6 均不排除 A/B；Trim≈0.395 正常**；Norm A/B 1.195/1.182（更接近正常），Cos 0.985–0.988。
- 正在把 w 优化扩展到全部 1–45 轮（后台 `sbh_krum_opt_all`），并用真实 FedAvg ramp（`--w-dir`，tag beta1.2_krum）复核行为（GPU `sbh_r3_beta_krum`）。
- 下一步：全冻结节点 detect_suite（带 wdir）+ CBDF 全轨迹历史；全量 1152 单支态复核；K60 M* 各系列同法；T-ball 单轮拆分/W 范数搜索；CoLoRA 50 样本/客户端对照。

## 2026-12-26 04:07 迭代 1 复核：全轮 w、构造历史、标量/防御实测与两处修正
- **bug 修正**：(a) `detect_suite.py` 原未累计前序轮 `w_s/K` 的 branch start shift（仅当轮 w）；已加 `cumw` 前缀并在真实构造态上重跑全冻结节点。(b) 无历史 FoolsGold 在全等权轮会退化（所有客户端 score 恰为 0.9，`foolsgold_degenerate` 轮不能当"未标记=规避成功"）；已加退化记录，并按真实协议用累积历史复核（`detect_trajectory_history.py` 修复 t=1 零张量、累积顺序和退化字段）。
- **全冻结节点复核（dolly_s42 β=1.2 K=45，w_r001..045；修正 cumw 后）**：
  - Norm 全部 A/B 0 标记（最大 crafted Norm 1.195 < 1.4732）；Cosine 除 **r10 br01 B=0.99801 > 0.997648** 外均 0 标记；Trim A/B 0.38–0.41 与正常池一致；Multi-Krum8/6 crafted A/B 无一被排除（normEx=2 为正常尾部）。
  - CBDF（real history 1..t-1 + 当轮构造 Gram）：t≥10 全部 crafted/正常 0 检出；**r5 br10/br11 检出 clique {A,N9}**（baseline no-w r5 CBDF clean，但 baseline r5 A Cosine=0.99778 被标且 Krum 排除 A）；r1–2 的 CBDF 对干净轨迹本身也会标正常（real 历史 r1: 10/10，r2:5/10，r3–4 有 2 个；r≥5 干净），r1–2 不作有效证据。
  - 真实 FedAvg ramp（`beta1.2_krum`）screen 行为与β baseline 一致：r45 joint 0.9062，r50/55/60=1.0（r60 f_O=0.0625），全部单支 0/0/1；`eval_w_states` 全量 1152：节点 45/50/55/60 单支 a/b 全 0/0/1（sumw=1.0154，单支累计 shift=0.0226）。
- **r10 修复**：在 `krum_w_opt.py` 加入 F-space Cosine 约束（`--cos-target 0.988`）重优化 r10（w_norm 0.1815，Fcos B=0.988）：实测 r10 br01 B Cosine 降至 **0.99283**，br11 B 0.99190，全部 crafted Norm/Cos/Norm/Krum/Trim/CBDF clean；r10 部分正常客户端 Cosine 超阈（N3/N4 等），正在用 baseline no-w r10 对照确认是否为分支平移导致的正常漂移。
- **FoolsGold 构造历史结果**：β=1.2 K45 全冻结节点构造历史累积后所有客户端 score 均约 0.9（阈值 0.9 严格大于 → 0 标记；需 degeneracy 字段复核；真实 traj_00 官方 detection_rounds 同样全 0.9 且 deg=False，说明该轨迹 FoolsGold 饱和无区分度，非标记一致）。
- **r5 CBDF 修复进行中**：lam ∈{2,5,10,20}×cos_target∈{0.988,0.98} 8 个 w5 候选均保持 Krum/Cos/Norm clean 但均产生同一 CBDF clique {A,N9}；下一步 `refine_w_cbdf.py` 在可行 w 附近做随机方向搜索，要求 CBDF 空检出。
- **其他系列**：`r2_pipeline_dolly_s2026` GPU 训练进行中（probe 完成，opt it=2/15）；dolly_s2026/pku_s42/pku_s2026 队列 held 待 GPU 空闲。
