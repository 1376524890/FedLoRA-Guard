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
