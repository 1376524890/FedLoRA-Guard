# E11 Task3 单支无害 — 实时进度看板

**最后更新**：2026-12-26 01:08（CST）· 分支 `experiment/e11-task3-single-branch-harmless-20261225` · worktree `/home/marktom/FedLoRA-Guard-sbh`

## 当前一句话状态
**核心目标已实现并获正式评价确认（dolly_s42）**：单轮真实 FedAvg 下 T-ball 解（上传 F 范数 1.105 = 正常带）**official 四分支全过**（10/01 f_T=0；11 f_T=0.9844, f_O=0.0039, f_N=1）；此外 R1 M* 路径 official 已在 dolly_s42/dolly_s2026/pku_s42 三系列全过，pku_s2026 official 进行中；R3 多轮缓升实现单支全 60 轮无害 + 联合 r60 达标 + 检测 0 标记，β=1.2 K=45 扫描给出 r45–60 四节点窗口（真实 ramp/全量复核待跑）。

## 正在运行（实时）
| 任务 | 设备 | tmux | 日志 | 状态 |
|---|---|---|---|---|
| `exp3_ramp --series dolly_s2026 --K 60`（R3 screen） | GPU 1 | (已结束) | `.../logs/exp3_ramp_dolly_s2026_K60_screen.log` | ✅ 完成：节点0–45全0；r50 0.141；r55 0.516；r60 1.0（f_O 0.031）；**单支全程0** |
| `exp3_ramp --series dolly_s42 --K 45 --s-npz s_beta1.2 --tag beta1.2`（真实ramp窗口复核） | GPU 1 | (已结束) | `.../logs/exp3_ramp_dolly_s42_K45_beta1.2_screen.log` | ✅ 完成：r45 0.906→r50/55/60 1.0；单支 15 节点全 0 → **r45–60 四节点窗口** |
| `exp1_realize_fedavg --series pku_s2026 --mode both`（最后一系列 official） | GPU 0 | (已结束) | `.../logs/exp1_pku_s2026_both.log` | ✅ official 三态全过：10/01 f_T=0；11 f_T=1.0,f_O=0,f_N=1（**R1 四系列 official 全过**） |
| `run_beta_full.sh`（β=1.2 全量复核 nodes45–60） | GPU 0 | (已结束) | `.../logs/exp6_beta_full.log` | ✅ 四节点全量通过：r45 0.9414, r50 1.0, r55 1.0, r60 1.0(f_O 0.0781)；single 全 0 |
| `exp3_ramp --series pku_s42/pku_s2026 --K 60`（R3 余下系列） | GPU 0/1 | `sbh_r3_pku42` / `sbh_r3_pku2026` | `.../logs/exp3_ramp_pku_s42_K60_screen.log` / `..._pku_s2026_K60_screen.log` | 运行中（预计 ~01:35） |

日志目录：`/home/marktom/FedLoRA-Guard-sbh/reports/e11_task3_single_branch_harmless_20261225/logs/`
查看实时：`tail -f .../logs/<name>.log` 或 `tmux attach -t <session>`

## 已确认的关键结果（按修订 Task3 口径）
1. **T-ball 单轮解（dolly_s42）— ★ official 三态全过（首选结果）**
   - 声称位移 `s`：‖s‖=0.2083；约束 ‖10s+d0+d1‖=2.2107=2·M_max_F(r60)。
   - 真实 FedAvg 落地：`upload_A = upload_N0 + 10a`，`upload_B = upload_N1 + 10b`，split Δ_A=Δ_B=T/2；上传 F 范数 **1.1054**（normal 均值 1.0878，dolly_s42 F 带 [1.0575,1.1224] 内）；W 范数 1.811（>1.473 Norm）。
   - 四分支 official：10/01 f_T=0,f_O=0,f_N=1；11 **f_T=0.984375,f_O=0.00390625,f_N=1.0**, g_T=1.2962, other_outputs=0；与 fast 全量一致。
   - 行为一致性（x11 vs 归档 U12 r60）：D_f(T)=0.0078, S(all)=0.9957, D_g=3.031, RMSE=3.220（分 T/O/N 见 results/exp4_consistency/）。
2. **R1 M* 缩放 10× 单轮（real FedAvg 落地）**：四系列 fast 全过；official 已过 dolly_s42、dolly_s2026、pku_s42（10/01 f_T=0；11 f_T 0.996/1.0/1.0，f_O 0/0.0117/0，f_N=1；与归档 official category 差 0/1152）；pku_s2026 official 运行中。上传 F/W ~10×正常，被 Norm 标记。
3. **R2 最小范数 s（dolly_s42）**：‖s‖=0.3120（M* 的 1/5.1），全量 1152 fast 通过（单支 0/0/1；联合 1.0/0/1）；上传 F 1.87/W 3.0 超带。
4. **R3 多轮缓升（dolly_s42）**
   - K=60 M*：15 节点单支 10/01 全程 0/0/1；联合 r50 0.078→r55 0.531→r60 0.984；上传 F/W 正常带；r60 三分支 Norm/Cosine/FoolsGold **全 0 标记**。四分支标准在 r60 单节点成立。
   - K=45 R2 s：15 节点单支全程 0；联合 r45 0.188→r50 0.422→r55 0.75（全量 0.75）→r60 1.0；窗口 r60 单节点。
   - **β=1.2 K=45 子集扫描（窗口扩展）**：r45 0.906（单支 0）、r50 1.0、r55 1.0、r60 1.0（f_O 0–0.062≤0.10, f_N=1）→ **r45–60 四节点窗口（子集口径）**；真实 ramp + 全量复核待启动（s_beta1.2.npz 已备）。
5. **严格结论/边界**：原任务书严格约束单轮 G 64/64 为空（feasibility audit）；修订口径单轮正常 F 上传必要三角不等式 ‖10s+d0+d1‖≤2M_max，T-ball 恰在边界；R2 s 3.477 不可能；W 空间长度/检测需正常带时走 R3 多轮路径。

## 下一步队列（自动按 GPU 空闲推进）
1. pku_s2026 official 完成（~00:45）→ GPU0 跑 β=1.2 全量复核（nodes 45–60 joint+single，~18min）→ R3 pku_s42 screen；
2. dolly_s2026 screen 完成（~00:33）→ GPU1 跑真实 FedAvg ramp `exp3_ramp --series dolly_s42 --K 45 --s-npz scaled/s_beta1.2.npz --tag beta1.2` (~28min) → R3 pku_s2026 screen；
3. 汇总 SUMMARY/REPORT，更新 PROGRESS、RESEARCH_LOG、STATE、memory，git commit+push；如时间允许补 K45/beta 检测或 margin matching。

## 文件位置
- 详细日志：`reports/e11_task3_single_branch_harmless_20261225/RESEARCH_LOG.md`；计划/机制：`PLAN.md`；状态：`STATE.json`；续跑：`RESUME.md`；报告：`REPORT.md`；索引：`README.md`
- 脚本：`scripts/e11_task3_sbh/`；结果：`reports/e11_task3_single_branch_harmless_20261225/results/`；只读数据：`/home/marktom/FedLoRA-Guard/artifacts/e11_task2_u12_ab_dose60_20261209`（原仓库未改动；sbh 内为硬链接副本）
