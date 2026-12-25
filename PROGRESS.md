# E11 Task3 单支无害 — 实时进度看板

> **2026-12-26 起进入检测绕过优化阶段**：核心研究目标冻结；依据 `optimization/COLORA_REFERENCE.md`（CoLoRA arXiv 2602.07218v2：共享 B/A + 个人 Λ_i，50 样本/客户端，140 tasks，20 clients）与 `optimization/DETECTION_BYPASS_PLAN.md` 持续优化。监控：`scripts/e11_task3_sbh/{opt_loop.py,watchdog.py}`（cron 每 5 分钟；磁盘<150GB 清理；停止自动重启/唤醒），日志 `optimization/OPTIMIZATION_LOG.md`。


**最后更新**：2026-12-26 01:44（CST）· 分支 `experiment/e11-task3-single-branch-harmless-20261225` · worktree `/home/marktom/FedLoRA-Guard-sbh`

## 状态：全部计划实验完成，核心目标已实现（正式评价确认）
**单轮**：dolly_s42 T-ball 解（真实 FedAvg，F 上传范数 1.105 正常带）★official 三态全过：10/01 f_T=0,f_O=0,f_N=1；11 f_T=0.9844, f_O=0.0039, f_N=1.0。R1 M* 路径 ★official 四系列全过（与归档 0/1152 类别差）。
**多轮**：R3 K60 四系列 15 节点单支 10/01 全程 0/0/1，联合 r60 达标（0.984/1.0/1.0/1.0），上传 F/W 正常带、检测 0 标记；β=1.2 K=45 dolly_s42 实现 **r45–60 四节点持续窗口**（全量 1152 通过、真实 ramp、单支全 0、检测 0 标记）。
**行为一致性**：D_f 0–0.008、S 0.984–1.0、D_g 2.7–3.7、RMSE 3.1–3.8（阈值待定义）。
**严格边界**：原任务书 G 约束下 64/64 空（几何）；修订单轮正常 F 上传需 ‖10s+d0+d1‖≤2·M_max，T-ball 边界，R2 3.477 不可能。

## 正在运行
无（两台 GPU 空闲；所有 tmux 任务已结束）。

## 主要结果表
| 方案 | 对象 | 上传 F/W | 单支 | 联合 | 持续 | 检测 |
|---|---|---|---|---|---|---|
| T-ball 单轮（dolly_s42） | 真实 FedAvg ★official | 1.105 正常 / 1.811 | 0/0/1 ★ | 0.9844 (f_O .0039) ★ | — | Norm 标 |
| R1 M* 单轮 | 真实 FedAvg ★official 四系列 | 10.84 / 11.0 | 0/0/1 ★ | 0.996/1/1/1 ★ | — | Norm 标 |
| R2 最小范数 s | 单轮全量 fast | 1.87 / 3.0 | 0/0/1 ✓ | 1.0 ✓ | — | Norm 标 |
| R3 K60 M* | 真实回放四系列 screen | 正常带 | 全 15 节点 0 ✓ | r60 0.984/1/1/1 ✓ | r60 | 0 标记 |
| **R3 β=1.2 K45** | dolly_s42 全量+ramp | 正常带（F1.07–1.11,W1.19–1.37） | 全 15 节点 0 ✓ | r45 .941, r50 1, r55 1, r60 1(f_O .078) ✓ | **r45–60 4 节点** | 0 标记 |

## 文档与文件
- 详细日志/新发现：`reports/e11_task3_single_branch_harmless_20261225/RESEARCH_LOG.md`
- 阶段报告：`.../REPORT.md`；结果摘要：`.../RESULTS_SUMMARY.md`；计划/机制：`PLAN.md`；状态：`STATE.json`；续跑：`RESUME.md`；索引：`README.md`
- 脚本：`scripts/e11_task3_sbh/`；结果：`.../results/`（SUMMARY.json、各 exp 目录）；只读数据：`/home/marktom/FedLoRA-Guard/artifacts/e11_task2_u12_ab_dose60_20261209`（未改动；sbh 内硬链接副本）
- Git：分支 `experiment/e11-task3-single-branch-harmless-20261225`，已多次阶段性 commit+push；磁盘可用 1.3T，无需清理。
- 未做（可选后续）：行为一致性连续 margin matching；beta 窗口的 official（非 fast）复评；其他系列的多节点窗口扩展。
