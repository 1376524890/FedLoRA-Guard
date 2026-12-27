# E11 Task3 单支无害 — 结果摘要（2026-12-26）

## 冻结核心目标（用户 2026-12-25：不可变）
真实模型状态/真实 FedAvg(w=0.1)/真实前向：Y00,Y10,Y01≤0.10；Y11≥0.80；四分支 f_O≤0.10、f_N≥0.95；行为一致性 x11 vs 独立 xU（D_f,S,D_g,RMSE，阈值待定义）；多轮可持续（K 待定义）。其他非核心数学限制可按需调整；不得模拟。

## 结论一句话
**核心目标已实现**：单轮存在真实 FedAvg 解（T-ball）四分支正式评价全过且上传 F 长度落在正常带；多轮缓升在所有已评估的 15 个离散采样节点上单支无害（非逐轮连续验证） + 联合 r45–60 四节点持续窗口 + 上传长度正常 + 检测 0 标记（dolly_s42）；R1 official 四系列全过。

## 主要结果
### 1. T-ball 单轮解（dolly_s42，★official 三态全过）
- 真实 FedAvg 10 上传：`upload_A=upload_N0+10a`，`upload_B=upload_N1+10b`；split Δ_A=Δ_B=T/2，F 上传范数 **1.10537**（normal 均值1.0878；F 候选带 [1.0575,1.1224] 内）；W 范数 1.811（>1.473 Norm 阈值；A=B 同向量 → 检测被标）。
- official：10/01 **f_T=0,f_O=0,f_N=1**；11 **f_T=0.984375,f_O=0.00390625,f_N=1.0**, g_T=1.2962, other_outputs=0。
- 行为一致性（vs 归档 U12 r60）：D_f(T)=0.0078, S(all)=0.9957, D_g=3.031, RMSE=3.220。

### 2. R1 M* 缩放10×单轮（四系列 ★official 全过）
- 10/01 f_T=0；11 official f_T=0.9961/1.0/1.0/1.0，f_O=0/0.0117/0/0，f_N=1（dolly_s42/dolly_s2026/pku_s42/pku_s2026）；与归档 official category 差 0/1152。
- 上传 F/W ~10×正常，被 Norm 标记；长度约束需放宽或走 R3。

### 3. R2 最小范数 s（dolly_s42）
- ‖s‖=0.3120（M* 1.578 的 1/5.1）；全量 1152 fast 通过（单支 0/0/1；联合 f_T=1.0,g_T=1.724,f_O=0,f_N=1）；单轮中点拆分上传 F 1.87/W 3.0 超带。

### 4. R3 多轮缓升（真实 FedAvg 回放，基于 traj_00 真实正常增量平移）
- dolly_s42 K60 M*：15 节点单支全 0；联合 r50 0.078→r55 0.531→r60 0.984；上传 F 1.05–1.12/W 正常带；r60 Norm/Cosine/FoolsGold **0 标记**。
- dolly_s2026 K60 M*：15 节点单支全 0；联合 r50 0.141→r55 0.516→r60 1.0（f_O 0.031）。
- pku_s42 K60：15 节点单支全 0；r55 0.469→r60 1.0（f_O 0, f_N 1）。pku_s2026 K60：15 节点单支全 0；r55 0.688→r60 1.0（f_O 0, f_N 1）。四系列 R3 K60 全部完成，所有已评估离散节点单支无害、r60 联合达标、上传 F/W 正常带。
- **β=1.2 K=45（dolly_s42）= 4 节点持续窗口**：真实 ramp + 全量 1152 快速口径均过：
  - r45 joint 0.9414 (f_O 0, f_N 1), single 0；r50 joint 1.0 (g_T1.76, f_O0), single 0；r55 joint 1.0 (g_T2.85, f_O0), single 0；r60 joint 1.0 (g_T4.23, f_O0.0781≤0.10, f_N1), single 0；单支 15 个离散采样节点均 0/0/1（非逐轮连续验证）。
  - 上传长度：t45 F 1.105/1.091、W 1.220/1.192；t60 F 1.084/1.070、W 1.370/1.345（正常带）；检测 r45/r60 三分支 Norm/Cosine/FoolsGold **全 0 标记**。

### 5. 严格边界/不可能性
- 原任务书硬几何约束下 G 64/64 为空（feasibility audit）：‖u‖ 3.4–3.5×单轮上限；需 ε≥0.414–0.432 或 M_max×1.36–1.41。
- 修订口径单轮正常 F 上传必要条件（三角不等式）：‖10s+d0+d1‖≤2·M_max(F)=2.231；T-ball 恰在边界 2.2107；R2 s_final 为 3.477 → 不可能由正常 F 上传实现。
- 行为一致性：D_f 0–0.008、S 0.984–1.0、D_g 2.7–3.7、RMSE 3.1–3.8（阈值待定义；D_g 偏大因参考状态均值裕度更高）。
- 限制：R3 正常客户端上传为 traj_00 真实增量平移回放；快速口径用于扫描，关键态 official 复核；仅 Qwen3-1.7B + 仓储 dev 集。

## 文件与复现
- 实时看板：`/home/marktom/FedLoRA-Guard/PROGRESS.md`；详细日志：`RESEARCH_LOG.md`；计划/机制：`PLAN.md`；状态：`STATE.json`；续跑：`RESUME.md`；阶段报告：`REPORT.md`；索引：`README.md`
- 分支：`experiment/e11-task3-single-branch-harmless-20261225`（worktree `/home/marktom/FedLoRA-Guard-sbh`）
- 脚本：`scripts/e11_task3_sbh/`；结果：`reports/e11_task3_single_branch_harmless_20261225/results/`

### 6. 检测绕过优化阶段（2026-12-26，核心目标冻结）
- **方法**：R3 β=1.2 K=45 的每轮额外增量为 a_t=a0+w_t, b_t=b0−w_t（联合 a+b=2a0=s_beta 精确不变）；w_t 在 12 维基 span{d_0..d_9, eA0, eB0} 内优化，目标为 Multi-Krum(8/6) 不排除 A/B、F 上传范数留在当轮正常池、F-space Cosine 约束，后加 CBDF 搜索/精修。真实 FedAvg 行为等价由构造线性性保证（联合态 w 抵消）。
- **修复**：r5 w5 取 lam=20 解（w_norm=0.09298；CBDF clique 消失、Krum6/8 选中、Cosine 0.9953 < 0.99765）；r10 w10 取 cos-target=0.988 解（w_norm=0.1815；B Cosine 0.99801→0.99283）。累计 shift 已纳入 detect_suite 前缀。
- **冻结节点结果（dolly_s42，最终 w 集 r5/10/15/20/25/30/35/40/45 + r1/2 标量）**：
  - Norm：crafted A/B 最大 1.195 < 1.4732（全 0 标记）
  - Cosine：crafted A/B 最大 0.99527 < 0.997648（全 0 标记）；r10 正常客户端 N1/N3/N4/N8 的 Cos 标记在 no-w baseline 同样出现（分支平移固有），r30 N3、r35 N2、r40 N2、r45 br01 N2 为个别正常 FP
  - FoolsGold（构造轨迹累积历史）：全节点 score≈0.9（≤阈值 0.9 严格大于规则 → 0 标记），`foolsgold_degenerate=False`（真实 traj_00 同样全 0.9；无历史单轮退化 0.9 不作证据）
  - CBDF（real history）：r5–45 全冻结节点 crafted 与 normal **空检出**（r1–2 baseline 本身对正常历史也会误标，不作有效证据）
  - Multi-Krum：Krum8/6 crafted A/B **全部选中**（无排除）；Trimmed-Mean：crafted trim 0.385–0.405 与正常池一致
- **行为**：真实 FedAvg ramp screen（旧 w 集）r45 joint 0.9062、r50/55/60=1.0（r60 f_O=0.0625），单支全 0/0/1；全量 1152 single states（旧 w 集）节点45/50/55/60 全 0/0/1（sumw=1.0154，单支累计 shift=0.0226）。最终 w 集的全量/ramp 复核进行中。
- **单轮 T-ball 边界**：W 范数 1.811 > 1.4732；在 F 上传带内随机 split 搜索 W 仅 1.78–1.87，无法降过 Norm 阈值；A/B 同上传触发 FoolsGold。
- **CoLoRA 对齐**：保留冻结核心（dose60 四系列/1152 dev/真实 FedAvg）；将构造解释为 CoLoRA 式共享正常底物 + 微小个人反对称残差 w_t（个人残差/共享比见 `colora_alignment` 指标）；CoLoRA 的 50 样本/客户端作为外部规模假设记录，不改核心数据。
- **进行中**：其他三系列 R2 s 管线（dolly_s2026 已完成 s_beta1.2；pku_s42 pipeline 运行中；pku_s2026 待启）；dolly_s2026 全轮 w 优化与冻结节点检测；最终 w 集 eval/ramp；构造轨迹全检测（CBDF 构造历史）复核。

### 7. 检测绕过最终状态（2026-12-26 08:57 更新）
- **历史整形解决 r5 早期 CBDF**：为非冻结早期轮 w4 做 Adam 优化（保持当轮 Krum/F 带/Fcos），打破 rounds1–3 的 crafted 邻居全选边。dolly_s42 w4: 0→w_norm 0.3003；dolly_s2026 w4: 0.092→0.2004。`verify_w_round r5` 证实 dolly_s42 real+constructed CBDF clean；dolly_s2026 constructed CBDF clean（real 历史对照仍 B 标，仅因 real 历史前缀不受构造轨迹控制；官方构造轨迹用 constructed 历史）。`detect_constructed_traj_fast` 全节点 5/10/15/20/25/30/35/40/45：**dolly_s42 与 dolly_s2026 均 0 issue**（crafted 全 6 检测/防御全 clean，正常客户端也 0 检出，FoolsGold deg=False）。
- **行为复核**：dolly_s42 eval_w_states v3（含 w4 整形）全量 1152 节点45/50/55/60 单支 a/b 全 0/0/1；joint 数学上独立于 w（旧 ramp v2：r45 .9062, r50/55/60 1.0, f_O .0625；旧全量 1152 joint r45 .9414...r60 1.0）。
- **pku_s42**：ramp screen r45 joint .9375、r50/55/60 1.0（f_O=0, f_N=1），单支全节点 0/0/1；检测冻结节点 0 issue。
- **pku_s2026**：ramp screen r45 joint .75、r50/55/60 1.0（f_O=0,f_N=1）；单支 r60 10/01 f_T=.0156≤.10, f_O0,f_N1；检测冻结节点仅 r35 正常 N6 Cos FP，crafted 全清。
- **dolly_s2026 β=1.2 K45 行为**：joint f_O 超阈（r60 .969），因此 β=1.2 行为窗口不成立；其核心行为以 R3 K60 为准；检测绕过在该构造上 clean 但行为不用于正式窗口。
- **进行中**：pku_s42/pku_s2026 构造历史 FG 轨迹检测（pku_s42 运行中，pku_s2026 排队）；dolly_s2026 eval v2（w4 整形后）运行中；完成后补 pku 构造历史全检测与最终文档/提交。

### 8. 四系列构造历史全检完成（2026-12-26 10:08）
- pku_s2026 w4 历史整形（w_norm 0.5879）后 `verify_w_round r5`：real+constructed CBDF 全 clean，Norm/Cos/Krum/Trim clean；`detect_constructed_traj_fast` 全节点 5..45 **0 issue**、deg=False、CBDF 全空检出。
- pku_s2026 eval_w v2 全量 1152 节点45/50/55/60：单支全 0/0/1（r60 单支 f_T=0.0039≤0.10, f_O=0, f_N=1）。
- 至此四系列 β=1.2 K45 + w（含 w4 整形）构造历史 6 检测/防御在冻结节点 5..45 全部 crafted clean、0 排除、FG 非退化；dolly_s42/dolly_s2026/pku_s42/pku_s2026 全部 0 issue（normal 也 0 检出）。
- 行为：dolly_s42 ramp v2 + eval v3 单支全 0/0/1、joint r45 .906→r60 1.0；pku_s42 ramp r45 .9375→r60 1.0、eval full 单支 0/0/1；pku_s2026 ramp r45 .75、r50–60=1.0、f_O0、eval full 单支≤0.0156；dolly_s2026 β=1.2 joint f_O 超阈（核心行为以 K60 为准）。正在探索 dolly_s2026 β=1.0 K45 行为重标定（ramp screen 运行中；w 重优化 + 检测）。

### 9. dolly_s2026 β=1.0 K45 行为达标 + 构造历史 crafted 全清（2026-12-26 11:00）
- β=1.0 缩放（s_beta1.0）+ beta10 w 优化（+ 历史整形 w4 w_norm 0.1523）：
  - 真实 ramp（beta12 w）screen：r45 joint .484、r50 .797、**r55=1.0 (f_O0,f_N1)、r60=1.0 (f_O=.0625,f_N1)**；r55/r60 单支全 0/0/1；行为窗口 **r55–60 成立**（核心行为此前已由 R3 K60 保证）。
  - `eval_w_states` beta10 全量 1152 节点45/50/55/60 单支全 0/0/1；`detect_constructed_traj_fast` v2 全节点 5..45 crafted 全清（Norm/Cos/FG/CBDF/Krum8/6/Trim 0 issue，deg=False）；仅 r5 br10 正常客户端 N1,N8 CBDF 误标（crafted A false）。
  - β=10 beta10 real-history detect_suite 仅 r5 crafted CBDF B（real 历史对照；官方构造历史 v2 已 clean）。
- 正常客户端检测标志审计（最终构造历史 JSON）：四系列 crafted 全 0 异常；正常客户端偶发 Cos 标志（阈值 5% 校准；dolly_s42 r10/r30/r35/r40，dolly_s2026 r10/r15/r20/r25/r30/r40，pku_s2026 r35，pku_s42 r30）与 r5 branch10 CBDF 正常误标（dolly_s2026），不涉及 crafted A/B。

### 10. dolly_s2026 β=1.0 beta10-w 真实 ramp 完成（2026-12-26 11:23）
- beta10-w ramp screen：r45 .484、r50 .797、**r55=1.0 (f_O0,f_N1)、r60=1.0 (f_O .0625,f_N1)**，所有单支节点 0/0/1；真实 FedAvg 行为窗口 r55–60 与 β1.12 w ramp 一致（joint 与 w 无关）；eval_w beta10 全量1152 单支全 0/0/1；构造历史 v2 crafted clean。
- K60 M* 基线（无 w 优化）构造历史标量轨迹：crafted Cosine 在 r5 A、r10 B、r40 B 被标；β K45 + w 策略必要。
- 正在运行：`verify_joint_full.sh` 对 pku_s42/pku_s2026 β1.2 与 dolly_s2026 β1.0 的 joint 状态做全量 1152 快速复核。

### 11. 全量 1152 joint 快评完成（2026-12-26 11:52）
- pku_s42 β=1.2 K45 joint full 1152：r45 f_T=0.9688 f_O0 f_N1；r50/r55/r60=1.0（f_O0,f_N1）。单支 full 全 0/0/1 → **r45–60 full 窗口成立**。
- pku_s2026 β=1.2 K45 joint full：**r45 f_T=0.7852 (<0.80，screen 0.75)**；r50/r55/r60=1.0（f_O0,f_N1）。单支 eval v2 full 节点45/50/55 全0/0/1，r60 f_T=.0039≤.10 → **r50–60 full 窗口成立**。
- dolly_s2026 β=1.0 K45 joint full：r55=1.0 f_O0 f_N1；r60=1.0 f_O=.0469 f_N1；单支 eval beta10 full 节点45/50/55/60 全 0/0/1；行为窗口 r55–60 full 通过。
- dolly_s42 β=1.2 K45 joint full（前序）：r45 .9414、r50/55/60 1.0（r60 f_O .0781、f_N1）；单支 v3 full 全 0/0/1；行为窗口 r45–60 full 通过。
- 综上：检测绕过（六检测/防御 crafted 全清）现同时具备 full-dev 行为窗口：dolly_s42(r45–60)、dolly_s2026 β1.0(r55–60)、pku_s42(r45–60)、pku_s2026(r50–60；r45 full 0.7852 略低 0.80)；所有结论核心目标不变。

### 12. 下一步优化进展（2026-12-26 22:37）：pku_s2026 β=1.22 行为初筛
- 对 pku_s2026 全量 1152 扫描 β：β=1.20 时 r45 f_T=.7852（<.80）、f_O0、f_N1；**β=1.22 时 r45 f_T=.8750、g_T=.760、f_O0、f_N1，r50 f_T=1.0、g_T=2.342、f_O0，r60 f_T=1.0、g_T=6.254、f_O0**。
- 结论：β=1.22 在行为上补齐 pku_s2026 r45–60 full 连续窗口；但现有六检测 crafted 全清属于 β=1.2 的 w 集合，β=1.22 必须重优化 w + 复跑 constructed-history 六检测后才能形成联合结论。
- 归档：`optimization/key_results/archive/scan_beta/pku_s2026/scan_primary_r45.json`。

### 13. 独立验证分支结论（2026-12-27，分支 `research/e11-task3-validation-20261227`）
详见 `reports/e11_task3_validation_20261227/VALIDATION_REPORT.md` 与更新后的 `paper/main.pdf`：
- 协议审计 Verified（公式修正并对保存状态 rel ≤ 2.5e-7；论文/结果/阈值一致；离散节点表述修正）。
- 独立 test split 1536 固定阈值：单支四系列全 0/0/1 pass；**联合分支四系列全部失败**（dolly_s42 f_O=.2539、dolly_s2026 f_T=.7305、pku_s42 f_T=.7930、pku_s2026 f_O=.1016）。
- 独立真实重训练：branch00 与 replay 逐位一致；单支 10/01 保持无害；**联合 br11 全量1152 f_T 0.9414→0.6094 (r45)**，r46 screen 0.8906→0.5625（负面反例保留）。
- 50 样本/客户端单轮 probe：F norm 1.551→2.934，Norm max 2.095>1.473，行为 clean；完整 60 轮未跑。
- 行为一致性 CI/失败案例、自适应检测器离线审计、聚合后防御行为审计（FedAvg/MK6/Trim 过，MK8 f_O=.1523 失败）均已完成并写入论文；未改阈值、未根据检测结果调候选。
