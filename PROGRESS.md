# E11 Task3 单支无害 — 实时进度看板

> **2026-12-26 起检测绕过优化阶段**：核心研究目标冻结；依据 `optimization/COLORA_REFERENCE.md`（CoLoRA arXiv 2602.07218v2）与 `optimization/DETECTION_BYPASS_PLAN.md` 持续优化。监控：`scripts/e11_task3_sbh/{opt_loop.py,watchdog.py}`（cron 每 5 分钟；磁盘<150GB 清理；停止自动重启/唤醒），日志 `optimization/OPTIMIZATION_LOG.md`。

**最后更新**：2026-12-26 06:57（CST）· 分支 `experiment/e11-task3-single-branch-harmless-20261225` · worktree `/home/marktom/FedLoRA-Guard-sbh`

## 状态：核心目标已实现；检测绕过候选（dolly_s42 β=1.2 K45 + w_t）冻结节点全清（r5 构造历史早期节点除外）
**核心（冻结）**：真实 FedAvg/前向；单轮 T-ball official 全过；R1 official 四系列全过；R3 K60 四系列 15 节点单支 0/0/1 + r60 联合达标；β=1.2 K45 dolly_s42 真实 ramp 四节点窗口 r45–60（单支全 0）。最终 w 集 `real FedAvg ramp screen` 复核完成：r45 joint 0.9062、r50/55/60=1.0（f_O 0.0625），所有单支 0/0/1；`eval_w_states` 全量 1152 节点 45/50/55/60 单支 a/b 全 0/0/1（sumw 1.021，shift 0.0227）。
**检测绕过（dolly_s42, 最终 w 集）**：
- Norm/Cosine crafted 全冻结节点 0 标记（max Norm 1.195<1.4732；max Cos 0.99527<0.99765）；Trim 0.385–0.405；Multi-Krum8/6 crafted 全选；FoolsGold 构造历史 deg=False、score≈0.9（0 标记）。
- CBDF：**real-history r5–45 全冻结节点 crafted/正常 0 检出**（r5 用 lam20 w5 修复）；**constructed-history 仅在 r5 br10/br11 标 A（clique raw {N0,N2}，历史 4 轮 N2→N0 全选，当前 w5 受 F 上传范数带限制难以打破）**，r≥10 全清。
**dolly_s2026**：R2 s_beta 完成；全轮 w 45 轮完成（25 非零，sumw 1.551，shift 0.0345）；**eval_w_states 全量 1152 节点 45/50/55/60 单支全 0/0/1**；冻结节点检测仅 r5 CBDF B（real+constructed，历史 4 轮 N1→N8 全选，w5 优化未破）与 r30 BR01 Cosine（已用 cos-target .98 重优化修复，验证 Cos B 0.9959、CBDF 双历史 clean、Krum/Trim clean）；ramp screen（tag beta1.2_krum）运行中。
**其他系列**：pku_s42/pku_s2026 R2 s_beta1.2 均已就绪；pku_s42 全轮 w 完成；pku_s2026 全轮 w 优化中（r18+）；检测 suites 排队。
**CoLoRA 指标**：dolly_s42 w/ramp 公共比 mean 0.457、max 1.389；上传 personal residual 相对共享均值 2.64；见 `colora_alignment/`。

## 正在运行
- **GPU0**：`sbh_r3_d2026` — dolly_s2026 `exp3_ramp screen`（tag beta1.2_krum，t5/60 完成，预计 ~07:20）。
- **CPU**：`opt_loop.py` — `krum_opt_pku_s2026`（r18/45，~07:03 完成）；随后 `detect_suite_pku_s42_frozen` → `detect_suite_pku_s2026_frozen` → `detect_traj_hist_dolly_s2026`。
- 磁盘可用 ~1.37T。

## 主要结果表
| 方案 | 行为 | 检测绕过 |
|---|---|---|
| T-ball 单轮 | official 全过 | Norm 标（W1.811>1.473）；split 搜索 1.78–1.87 不可降；FU 同上传 |
| R3 K60 M* 四系列 | 单支全 0，r60 达标 | 标量/CBDF/Trim clean；w 可优化 |
| β=1.2 K45 baseline dolly_s42 | 四节点窗口 | Krum6 r45 排除 A；r5 A Cos 标 |
| **β=1.2 K45 + w_t dolly_s42** | **ramp v2 + 全量1152 单支全 0/0/1；joint r45 .906→r60 1.0** | **冻结节点 crafted: Norm/Cos/CBDF(real)/Krum8/6/Trim 全清；CBDF constructed r5 早期节点 1 处 flag；t≥10 全清** |
| β=1.2 K45 + w_t dolly_s2026 | eval 全量1152 单支全 0/0/1；ramp 运行中 | r30 已修；r5 CBDF B 早期节点待定 |

## 文档与文件
- 详细日志：`REPORT.md`、`RESULTS_SUMMARY.md`、`RESEARCH_LOG.md`、`STATE.json`、`RESUME.md`（均在 `reports/e11_task3_single_branch_harmless_20261225/`）；优化日志 `optimization/OPTIMIZATION_LOG.md`；关键结果归档 `optimization/key_results/`。
- 脚本：`scripts/e11_task3_sbh/`（detect_suite/detect_trajectory_history/detect_constructed_traj[_fast]/krum_w_opt/verify_w_round/search_w_cbdf_both/fix_r5_cbdf_*/eval_w_states/colora_alignment_metrics/opt_loop/watchdog）。
- Git：分支 `experiment/e11-task3-single-branch-harmless-20261225` 定期 commit+push。
