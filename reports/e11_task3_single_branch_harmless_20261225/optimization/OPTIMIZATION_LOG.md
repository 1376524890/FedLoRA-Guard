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

## 2026-12-26 05:58 迭代 2：真实/构造历史双重复核、dolly_s2026 管线完成、r5 CBDF 根因
- **最终 w 集复核（dolly_s42）**：`eval_w_states` 全量 1152 节点 45/50/55/60 单支 a/b 全 0/0/1（新 w5/w10 后，sumw 变化）；`detect_suite` r5/10/15/20/25/30/35/40/45 crafted 全清（Norm/Cos/CBDF/Krum8/6/Trim；部分正常客户端 Cos FP）；`detect_trajectory_history v2` 构造历史：deg=False，全节点 FG score 0.9（0 标记），Norm/Cos 0 crafted；**`detect_constructed_traj` 构造历史 CBDF 仅在 r5 br10/br11 标 A（clique raw {N0,N2}，正常 N2），r≥10 全清**（耗时 21min；已写 `detect_constructed_traj_fast.py` 优化读取/共享 round）。
- **r5 CBDF 根因（诊断 `diag_constructed_cbdf.py`）**：dolly_s42 r5 constructed history clique [N0,N2]（N2→N0 计数 5，需当前轮 N2 不选 N0 才能降到 4<阈值 4.65；w5 改 N0 需将 N0 推离 N2 或引入更近邻）；dolly_s2026 r5 constructed/real clique [N1,N8]（N1→N8 计数 5）；零 w 与当前 w 两种情形计数相同，说明不是当前 w 独有，需定向打破边。正在跑 `fix_r5_cbdf_opt.py`（对 crafted clique 的当前轮 ordered neighbor 对做 margin 惩罚 + F band/Krum/Fcos 约束，Nelder-Mead）。
- **dolly_s2026**：R2 s_beta 完成（exp2_opt opt1，‖s‖=0.3113*1.2=0.3736）；全轮 w 优化完成 45 轮（25 非零，max w_norm 0.876@r26，sumw=1.551，单支累计 shift=0.0345）；`detect_suite` 冻结节点 crafted 失败仅 r5 br01/br11 CBDF B 标 + r30 br01 B Cosine=0.99806（阈值 0.997648）；r30 重优化 w（cos-target 0.98, lam5，w_norm .1558）验证 br10 已通过（Cos A .9875；B 待 br01/11）；r5 进入定向优化。
- **pku_s42 / pku_s2026**：R2 pipeline 均 EXIT_0 完成（pku_s42 ‖s‖ .3108*1.2；pku_s2026 同量级，s_beta1.2 就绪）；w 优化排队；GPU 空出后已启动 dolly_s42 最终 w 集 `exp3_ramp screen`（tag beta1.2_krum_v2，05:58 起）。
- **工具/性能**：修复 `common.from_vec` 每次重读参考 adapter 的瓶颈（缓存 template）；`detect_trajectory_history` 修复 k60 sv 未定义；`verify_w_round` 支持 `--constructed-cbdf`；`search_w_cbdf_both`/`fix_r5_cbdf_opt` 使用 final-stem 限制 dict 快速评估 CBDF。

## 2026-12-26 07:26 迭代 3：pku 管线与检测、dolly_s2026 β 行为边界、CoLoRA 指标
- **pku_s42**：R2 pipeline + 全轮 w（31/45 非零，sumw_norm 1.1026，shift 0.0245）；冻结节点 `detect_suite` **0 issue**（crafted 与正常客户端 Norm/Cos/CBDF/Krum8/6/Trim 全部 0 标记/0 排除）；GPU ramp screen 运行中。
- **pku_s2026**：R2 pipeline + 全轮 w（29/45 非零，sumw_norm 0.9886，shift 0.0220）；冻结节点检测进行中（r5 已 clean）。
- **dolly_s2026 β=1.2 K45 行为边界**：`eval_w_states` 全量 1152 单支 a/b 节点45/50/55/60 全 0/0/1；但真实 ramp joint 分支 **f_O 过高**：r45 f_O=0.125、r50=0.281、r55=0.531、r60=0.969（screen），f_T=1.0；原因是 β=1.2 缩放对 dolly_s2026 过大（s_final 在 β=1.0 子集 O release 0.031）；**β=1.2 K45 行为窗口仅 dolly_s42 成立**，其他系列核心行为仍以已验证的 R3 K60 为准。dolly_s2026 检测绕过工作后续需换 β/K 或改在 K60 构造上做。
- **dolly_s42 最终 w 集**：real ramp screen v2 完成 r45 .9062、r50/55/60=1.0（f_O 0.0625），单支全 0/0/1；eval v2 全量 1152 单支全 0/0/1；real-history CBDF r5–45 crafted clean；constructed-history CBDF r5 早期单点 flag（N2→N0 计数 5；尝试 w5 优化失败，因 F 上传范数带限制；正在尝试修改非冻结早期轮 w4 的历史整形，目标打破 rounds1–3 全选边）。
- **CoLoRA 对齐指标**：dolly_s42 `colora_alignment`：w_norm mean .0856/max .260；w/common ramp 比 mean .457/max 1.389；客户端 residual/shared 比 mean 2.64；CoLoRA 50 样本/客户端作为外部参考，核心数据/评价不变。

## 2026-12-26 08:40 迭代 4：历史整形成功、构造历史全清（dolly_s42）、pku 系列完成
- **历史整形（history shaping）**：r5 早期 CBDF 根因是 rounds1–3 全选的 crafted 邻居边；用 `fix_r5_cbdf_adam.py`（torch autograd Adam，restricted final-stem gram）调 **非冻结早期轮 w4**，目标打破所有 crafted 关联的 rounds1–3 全选边、保持当轮 Krum/F 范数带/Fcos：
  - dolly_s42 w4（old=0 → w_norm=0.3003，fast_pen=0；round4 各分支 CBDF 空）；`verify_w_round` r5 证实 **real 与 constructed CBDF 均 clean**、Norm/Cos/Krum/Trim clean；`detect_constructed_traj_fast` 全节点 5/10/…/45 **0 issue**（crafted/正常全 clean，FG deg=False）。已安装入主 w 集。
  - dolly_s2026 w4（old w_norm .092 → candidate .2004）；`verify_w_round` r5：**constructed CBDF clean（br01/11 无检出）**，real-history CBDF 仍 B 标（real 历史不受构造前缀影响，非官方构造轨迹语义）；Norm/Cos/Krum/Trim clean；已安装。构造轨迹 fast 检查进行中。
- **pku_s42**：ramp screen（β=1.2 K45 + w）节点 45 f_T=.9375（f_O0,f_N1）、50/55/60=1.0（f_O0,f_N1），单支所有节点 0/0/1（含 r60 0/0/1）；检测冻结节点 0 issue。
- **pku_s2026**：ramp screen 节点45 f_T=.75、50/55/60=1.0（f_O0,f_N1）；单支 10/01 在 r60 f_T=0.0156（≤0.10）、f_O0、f_N1；检测冻结节点仅 r35 正常 N6 Cos FP、crafted 全清。
- **dolly_s42 最终 w4 集行为**：eval_w_states v3 全量 1152 节点 45/50/55/60 单支全 0/0/1（运行中/核验）；joint 数学精确不变，旧 ramp v2 联合轨迹有效（r45 .906→r60 1.0）。
- 下一步：dolly_s2026 构造轨迹 fast 收尾；pku_s42/pku_s2026 `detect_trajectory_history`（FG 有效历史）；最终评测/文档/提交。
