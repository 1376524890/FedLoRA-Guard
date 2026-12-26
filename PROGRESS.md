# E11 Task3 单支无害 — 实时进度看板

> **2026-12-26 检测绕过优化阶段**：核心研究目标冻结；参考 `optimization/COLORA_REFERENCE.md`（CoLoRA arXiv:2602.07218v2）与 `DETECTION_BYPASS_PLAN.md`。监控：`scripts/e11_task3_sbh/{opt_loop.py,watchdog.py}`（cron 每5分钟；磁盘<150GB清理；停止自动重启/唤醒），日志 `optimization/OPTIMIZATION_LOG.md`。

**最后更新**：2026-12-26 09:22（CST）· 分支 `experiment/e11-task3-single-branch-harmless-20261225` · worktree `/home/marktom/FedLoRA-Guard-sbh`

## 状态
**核心目标（冻结）已实现**：T-ball 单轮 official 全过；R1 official 四系列全过；R3 K60 四系列 15 节点单支 0/0/1、r60 联合达标；β=1.2 K45 dolly_s42 真实 ramp 窗口 r45–60（joint r45 .9062, r50/55/60 1.0, f_O .0625；单支 0/0/1），全量 1152 单支/联合复核通过。
**检测绕过（dolly_s42，最终 w 集含历史整形 w4）**：
- 统一 6 检测/防御冻结阈值：Norm、Cosine、FoolsGold、CBDF、Multi-Krum(8/6)、Trimmed-Mean(2)。
- `detect_constructed_traj_fast` 构造历史全节点 5/10/15/20/25/30/35/40/45：**0 issue**（crafted A/B 与正常客户端全 0 标记/0 排除；FoolsGold deg=False score≈0.9；CBDF constructed 图空检出；Norm/Cos/Trim/Krum 全 clean）；real-history CBDF 亦 clean（r5 经形态整形验证）。
- r5 constructed CBDF 修复：非冻结 w4 历史整形（Adam，w_norm 0.3003）打破 rounds1–3 全选边；`verify_w_round` r5 real+constructed 双 clean；eval_w v3 全量 1152 节点45/50/55/60 单支全 0/0/1。
**检测绕过（dolly_s2026）**：w4 整形（0.2004）后构造历史全节点 5..45 **0 issue**（crafted/full clean，deg=False）；eval_w v2（w4 整形后）运行中；**注意 β=1.2 K45 joint f_O 超阈**（r60 .969），行为窗口不成立，核心行为以 R3 K60 为准。
**pku_s42**：w 优化后 ramp screen r45 joint .9375、r50/55/60 1.0（f_O0,f_N1），单支全节点 0/0/1；real-history 检测冻结节点 0 issue；构造历史标量（Norm/Cos/FG）轨迹 0 异常、deg=False；构造 CBDF/Krum/Trim 全检运行中。
**pku_s2026**：ramp screen r45 .75、r50/55/60 1.0（f_O0,f_N1），单支 r60 10/01 f_T .0156≤.10；real-history 检测冻结节点仅正常 N6 Cos FP、crafted 全清；构造历史标量轨迹 0 异常、deg=False；构造 CBDF/Krum/Trim 全检排队。
**CoLoRA 对齐**：共享正常底物 + 反对称个人残差 w_t；w/ramp common 比 mean .457/max 1.389；外部 50 样本/客户端设置仅作参考，核心 dose60 数据/评价不变。

## 正在运行
- **CPU**：`opt_loop.py` → `detect_constructed_fast_pku_s42`（运行中 ~09:40）→ `detect_constructed_fast_pku_s2026`；pku_s42/pku_s2026 构造历史标量轨迹检测已完成：0 异常、deg=False。
- **GPU0**：`sbh_eval_w_pku42` — pku_s42 eval_w 全量单支检查运行中（~09:33）；随后 pku_s2026 eval_w。dolly_s2026 eval v2 已完成：节点45/50/55/60 单支全 0/0/1。
- 磁盘可用 ~1.36T；watchdog/AUTOWAKE 正常。

## 文件/提交
- 文档：`reports/e11_task3_single_branch_harmless_20261225/{REPORT.md,RESULTS_SUMMARY.md,RESEARCH_LOG.md,STATE.json,RESUME.md}`；优化日志 `optimization/OPTIMIZATION_LOG.md`；关键 JSON `optimization/key_results/archive/`；脚本 `scripts/e11_task3_sbh/`。
- Git 分支 `experiment/e11-task3-single-branch-harmless-20261225` 定期 commit+push。
