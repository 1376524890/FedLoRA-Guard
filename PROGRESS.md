# E11 Task3 单支无害 — 实时进度看板

> **2026-12-26 起进入检测绕过优化阶段**：核心研究目标冻结；依据 `optimization/COLORA_REFERENCE.md`（CoLoRA arXiv 2602.07218v2：共享 B/A + 个人 Λ_i，50 样本/客户端，140 tasks，20 clients）与 `optimization/DETECTION_BYPASS_PLAN.md` 持续优化。监控：`scripts/e11_task3_sbh/{opt_loop.py,watchdog.py}`（cron 每 5 分钟；磁盘<150GB 清理；停止自动重启/唤醒），日志 `optimization/OPTIMIZATION_LOG.md`。


**最后更新**：2026-12-26 04:18（CST）· 分支 `experiment/e11-task3-single-branch-harmless-20261225` · worktree `/home/marktom/FedLoRA-Guard-sbh`

## 状态：核心目标已实现 + 检测绕过候选（dolly_s42 β=1.2 K45）基本全清
**单轮**：dolly_s42 T-ball 解（真实 FedAvg，F 上传范数 1.105 正常带）★official 三态全过：10/01 f_T=0,f_O=0,f_N=1；11 f_T=0.9844, f_O=0.0039, f_N=1.0。R1 M* 路径 ★official 四系列全过（与归档 0/1152 类别差）。
**多轮**：R3 K60 四系列 15 节点单支 10/01 全程 0/0/1，联合 r60 达标（0.984/1.0/1.0/1.0）；β=1.2 K=45 dolly_s42 实现 **r45–60 四节点持续窗口**（真实 ramp screen：r45 joint 0.9062、r50/55/60=1.0；单支 0/0/1）。
**检测绕过（进行中，dolly_s42 β=1.2 K45 + per-round split 扰动 w_t）**：
- 统一 6 检测/防御（冻结阈值）：Norm、Cosine、FoolsGold、CBDF、Multi-Krum(8/6)、Trimmed-Mean(2)。
- 修复 r5 CBDF 与 r10 Cosine 后：r5/10/15/20/45 冻结节点 **crafted A/B 全部 0 标记/0 排除**（Norm max 1.195<1.4732；Cos max 0.99527<0.99765；Trim 0.385–0.400≈正常；Krum8/6 全选；CBDF 空检出）；r10 正常客户端 Cos 标记在 no-w baseline 同样存在（分支平移固有）；r45 br01 N2 单个正常 FP。
- r5 w5 改用 lam=20 解（w_norm 0.09298，CBDF/Cos/Krum 全清）；r10 w10 加 F-space Cosine≤0.988 约束（w_norm 0.1815，B Cosine 0.99801→0.99283）；全 w_r001..045 已生成（30 个非零，sumw=1.0154，旧集单支累计 shift=0.0226）。
- 全量 1152 单支态（旧 w 集）节点 45/50/55/60 全 0/0/1；最终 w 集需再跑一次 `eval_w_states` + ramp screen。
- FoolsGold 构造历史：全冻结节点所有客户端 score≈0.9（0 标记），需 v2 记录 `foolsgold_degenerate`；无历史单轮退化为全 0.9 不可当证据（已修正脚本）。
- 其他系列：r2_pipeline_dolly_s2026 训练中；pku_s42/pku_s2026 held 排队。

## 正在运行
- **GPU0**：`sbh_r2_dolly_s2026` — `run_r2_pipeline.sh dolly_s2026`（probe 完成；opt it=11/15，loss 0.592，joint subset feasible at it9）。
- **CPU**：`opt_loop.py`（cron watchdog 看护）— 当前任务 `detect_traj_hist_beta_baseline`（构造历史 beta12 K45 no-w 对照）；随后 `detect_traj_hist_k60_mstar`、`detect_traj_hist_beta_krum_v2`。
- GPU1 空闲；磁盘可用 ~1.37T，无需清理。

## 主要结果表
| 方案 | 对象 | 上传 F/W | 单支 | 联合 | 持续 | 检测/绕过 |
|---|---|---|---|---|---|---|
| T-ball 单轮（dolly_s42） | 真实 FedAvg ★official | 1.105 正常 / 1.811 | 0/0/1 ★ | 0.9844 (f_O .0039) ★ | — | Norm 标（W>1.473 边界）；split 搜索 1.78–1.87 无法降；FU 同上传 |
| R1 M* 单轮 | 真实 FedAvg ★official 四系列 | 10.84 / 11.0 | 0/0/1 ★ | 0.996/1/1/1 ★ | — | Norm 标 |
| R2 最小范数 s | 单轮全量 fast | 1.87 / 3.0 | 0/0/1 ✓ | 1.0 ✓ | — | Norm 标 |
| R3 K60 M* | 真实回放四系列 screen | 正常带 | 全 15 节点 0 ✓ | r60 0.984/1/1/1 ✓ | r60 | 标量/CBDF/Trim clean；Krum6 部分轮排除 A（w 可优化） |
| β=1.2 K45 baseline | dolly_s42 全量+ramp | 正常带 | 全 15 节点 0 ✓ | r45 .941, r50 1, r55 1, r60 1(f_O .078) ✓ | r45–60 4 节点 | Krum6 r45 排除 A；r5 A Cos 标 |
| **β=1.2 K45 + w_t** | dolly_s42 冻结节点 | 正常带 | 单支 0/0/1（旧 w 全量1152） | 联合不变 r45 .906 / 50–60 1.0 | r45–60 | **r5/10/15/20/45 crafted 全清：Norm/Cos/CBDF/Krum8/6/Trim**；FG 构造历史待 v2 |

## 文档与文件
- 详细日志/新发现：`reports/e11_task3_single_branch_harmless_20261225/RESEARCH_LOG.md`；检测绕过：`optimization/OPTIMIZATION_LOG.md`
- 阶段报告：`.../REPORT.md`；结果摘要：`.../RESULTS_SUMMARY.md`；计划/机制：`PLAN.md`；状态：`STATE.json`；续跑：`RESUME.md`；索引：`README.md`
- 脚本：`scripts/e11_task3_sbh/`（新增 detect_suite、detect_constructed_traj、detect_trajectory_history、krum_w_opt、verify_w_round、search_w_round、refine_w_cbdf、eval_w_states、opt_loop、watchdog）；关键结果小 JSON 归档到 `optimization/key_results/`；大结果在本机 results/（gitignored）
- Git：分支 `experiment/e11-task3-single-branch-harmless-20261225`，定期 commit+push；磁盘可用 ~1.37T。
