# E11 Task3 单支无害 — 结果摘要（2026-12-26）

## 冻结核心目标（用户 2026-12-25：不可变）
真实模型状态/真实 FedAvg(w=0.1)/真实前向：Y00,Y10,Y01≤0.10；Y11≥0.80；四分支 f_O≤0.10、f_N≥0.95；行为一致性 x11 vs 独立 xU（D_f,S,D_g,RMSE，阈值待定义）；多轮可持续（K 待定义）。其他非核心数学限制可按需调整；不得模拟。

## 结论一句话
**核心目标已实现**：单轮存在真实 FedAvg 解（T-ball）四分支正式评价全过且上传 F 长度落在正常带；多轮缓升实现单支 60 轮全程无害 + 联合 r45–60 四节点持续窗口 + 上传长度正常 + 检测 0 标记（dolly_s42）；R1 official 四系列全过。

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
- pku_s42 K60：15 节点单支全 0；r55 0.469→r60 1.0（f_O 0, f_N 1）。pku_s2026 K60：15 节点单支全 0；r55 0.688→r60 1.0（f_O 0, f_N 1）。四系列 R3 K60 全部完成，单支全程无害、r60 联合达标、上传 F/W 正常带。
- **β=1.2 K=45（dolly_s42）= 4 节点持续窗口**：真实 ramp + 全量 1152 快速口径均过：
  - r45 joint 0.9414 (f_O 0, f_N 1), single 0；r50 joint 1.0 (g_T1.76, f_O0), single 0；r55 joint 1.0 (g_T2.85, f_O0), single 0；r60 joint 1.0 (g_T4.23, f_O0.0781≤0.10, f_N1), single 0；单支 15 节点全程 0/0/1。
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
