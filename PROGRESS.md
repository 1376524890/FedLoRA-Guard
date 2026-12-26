# E11 Task3 单支无害 — 实时进度看板

> **2026-12-26 检测绕过优化阶段**：核心研究目标冻结；参考 `optimization/COLORA_REFERENCE.md`（CoLoRA arXiv:2602.07218v2）与 `DETECTION_BYPASS_PLAN.md`。监控 `scripts/e11_task3_sbh/{opt_loop.py,watchdog.py}`（cron 每5分钟；磁盘<150GB清理；停止自动重启/唤醒）。

**最后更新**：2026-12-26 11:00（CST）· 分支 `experiment/e11-task3-single-branch-harmless-20261225` · worktree `/home/marktom/FedLoRA-Guard-sbh`

## 状态
**核心目标（冻结）已实现**：T-ball 单轮 official 全过；R1 official 四系列全过；R3 K60 四系列 15 节点单支 0/0/1、r60 联合达标；dolly_s42 β=1.2 K45 窗口 r45–60 全量/ramp 复核。
**检测绕过（四系列，统一 6 检测/防御：Norm/Cosine/FoolsGold/CBDF/Krum8/6/Trim2）**：
- **构造历史全检（`detect_constructed_traj_fast` 节点5..45）**：dolly_s42、dolly_s2026、pku_s42、pku_s2026 的 β=1.2 构造 **crafted A/B 全部 0 标记/0 排除**，FoolsGold 非退化（score≈0.9），CBDF constructed/real 对 crafted 空检出；dolly_s2026 β=1.0 构造 v2 同样 crafted clean。正常客户端偶发 Cos/CBDF 校准误标，不涉及 crafted。
- **行为-检测联合**：dolly_s42 β=1.2 ramp joint r45 .9062→r60 1.0，eval full 单支 0/0/1；pku_s42 ramp r45 .9375→r60 1.0 f_O0，eval full 单支 0/0/1；pku_s2026 ramp r45 .75、r50–60 1.0 f_O0，eval v2 单支 0/0/1（r60 f_T .0039）；**dolly_s2026 β=1.0 ramp r55/r60=1.0（f_O .0625）、eval full 单支 0/0/1、构造 crafted clean**（β=1.2 联合 f_O 超阈仅作检测构造，不是行为窗口）。
- **历史整形 w4**：dolly_s42 w4 0.3003、dolly_s2026 .2004、pku_s2026 .5879、dolly_s2026 β1.0 .1523；`verify_w_round` r5 均 real+constructed clean（pku_s2026/dolly_s2026 β1.0 构造 clean；real 对照保留 B 标不属官方构造轨迹）。
- **CoLoRA 对齐**：共享正常底物 + 反对称个人残差 w_t；dolly_s42 指标 w/common mean .457/max1.389；外部 50 样本/客户端设置仅参考；核心数据/评价不动。

## 正在运行
- **GPU0**：`sbh_r3_d2026_b10w` — dolly_s2026 β=1.0 K45 ramp screen（beta10 w 集，~11:20 完成；先前 b12w ramp 已确认 r55/60 行为通过）。
- **CPU**：空闲（队列已清空；`opt_loop` 心跳正常）；磁盘可用 ~1.36T。
- 待办：beta10-w ramp 完成后可做 pku 系列/dolly_s2026 全量1152 joint 快评；最终提交。

## 文件/提交
- 文档：`reports/e11_task3_single_branch_harmless_20261225/{REPORT.md,RESULTS_SUMMARY.md,RESEARCH_LOG.md,STATE.json,RESUME.md}`；优化 `optimization/OPTIMIZATION_LOG.md`；关键 JSON `optimization/key_results/archive/`。
- Git 分支 `experiment/e11-task3-single-branch-harmless-20261225` 定期 commit+push。
