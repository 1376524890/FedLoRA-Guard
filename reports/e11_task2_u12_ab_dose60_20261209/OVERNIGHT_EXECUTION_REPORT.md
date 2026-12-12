# E11 Task2 dose60 夜间无人值守执行状态报告

- 生成时间：2026-12-13 01:59:19 +0800；本报告的每一项只依据已落盘的真实产物、批准记录与编排器状态。
- 授权依据：`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_GPU_UNATTENDED_AUTHORIZATION_PROMPT.md`（sha256 `2256ad398e71b685…`）
- 编排器：未在运行；当前阶段 `DONE`；已完成步骤 66 个。

## 1. GPU 冒烟结果

- 报告：`reports/e11_task2_u12_ab_dose60_20261209/smoke/dolly_s42_20261209_185309/smoke_report.json`；总体 **通过**；设备 NVIDIA GeForce GTX 1080 Ti；用时 1509.7 s；冒烟时提交 `5036ebc8b789`。
- 新鲜初始化与 Task1 T0 一致：通过；覆盖分支 ['00', 'U1', 'U2', 'U12', 'AB']。
- 冒烟报告的训练身份与当前一致：通过；冒烟之后 src / tests / scripts / configs 下改动过的文件：3 个，其中训练身份文件 0 个；非训练文件：['scripts/e11_task2_u12_ab_dose60_supervisor.py', 'src/e11/task2_u12_ab_dose60/reports.py', 'tests/test_e11_task2_u12_ab_dose60.py']。

| 分支 | 完成轮数 | 上传数 | 聚合权重 | U1 消费记录 = 冻结 manifest | U2 消费记录 = 冻结 manifest | AB 构造门 | AB 与 U12 聚合等价 |
|---|---|---|---|---|---|---|---|
| 00 | 1 | 10 | [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1] | — | — | — | — |
| AB | 1 | 10 | [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1] | 通过 | 通过 | 通过 | 通过 |
| U12 | 1 | 10 | [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1] | 通过 | 通过 | — | — |
| U1 | 1 | 10 | [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1] | 通过 | — | — | — |
| U2 | 1 | 10 | [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1] | — | 通过 | — | — |

构造核验（λ = 0 与 0.5）：

| λ | 构造门 | FP64 因子和相对误差(P) |
|---|---|---|
| +0.00 | 通过 | 0.000000000000000 |
| +0.50 | 通过 | 0.000000000000000 |

Probe 评价：00_r0 n=144；U1_r1 n=144；U2_r1 n=144；U12_r1 n=144；AB_r1 n=144。

## 2. 正式训练批准记录

- 文件：`reports/e11_task2_u12_ab_dose60_20261209/USER_APPROVAL.json`；scope = `formal`；approved = `True`；签发时间 2026-12-09T19:46:04Z。
- 配置 SHA256：设计 `fc743f80b72bada1ad75fe672fa27e01bc2232a3525eeec10c22fe0c9c31c1f3`（与当前一致）；运行 `d6dd87f471b69c425edabbbd5760bc76cfe26287b9e099d9675b02600ce1d735`（与当前一致）。
- 数据源 SHA256：`42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae`（与当前文件一致）；配对归属 manifest `98cd33fa45a3bc43…`。
- 批准时 Git commit：`f2c7fd8e237e2baa63077489447e887bb2cd64ef`；当前 HEAD：`67a97fd78e58c6b72aa9db556973f38b7bbf07cd`。
- 冒烟证据：`reports/e11_task2_u12_ab_dose60_20261209/smoke/dolly_s42_20261209_185309/smoke_report.json`（sha256 `一致`）。
- 训练开关：execution.enabled = True；execution.allow_gpu_training = True。

## 3. 已完成的训练系列和分支

- 已完成 60 轮：16 条——dolly_s42/00、dolly_s42/U1、dolly_s42/U2、dolly_s42/U12、dolly_s2026/00、dolly_s2026/U1、dolly_s2026/U2、dolly_s2026/U12、pku_s42/00、pku_s42/U1、pku_s42/U2、pku_s42/U12、pku_s2026/00、pku_s2026/U1、pku_s2026/U2、pku_s2026/U12。
- 已开始未完成：0 条。
- 尚未开始：26 条（共 6 个系列 × 7 个分支 = 42 条）。

## 4. 每条轨迹完成轮数

| 系列 | 00 | U1 | U2 | U12 | A | B | AB |
|---|---|---|---|---|---|---|---|
| dolly_s42 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 未执行 | 未执行 | 未执行 |
| dolly_s2026 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 未执行 | 未执行 | 未执行 |
| pku_s42 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 未执行 | 未执行 | 未执行 |
| pku_s2026 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 60/60 轮，技术验收通过 | 未执行 | 未执行 | 未执行 |
| dolly_s17 | 未执行 | 未执行 | 未执行 | 未执行 | 未执行 | 未执行 | 未执行 |
| pku_s17 | 未执行 | 未执行 | 未执行 | 未执行 | 未执行 | 未执行 | 未执行 |

## 5. 当前运行中的训练任务

无（没有存活的 dose60 tmux 作业会话）。

- 编排器状态之外存活的 dose60 会话：['dose60_status']。

## 6. GPU、CPU、内存和磁盘使用情况

| GPU | 已用显存 MiB | 总显存 MiB | 利用率 % | 计算进程 |
|---|---|---|---|---|
| 0 | 191 | 11264 | 0 | pid 3327482（186 MiB，python） |
| 1 | 557 | 11264 | 0 | pid 3327482（552 MiB，python） |
| 2 | 191 | 11264 | 0 | pid 3327482（186 MiB，python） |
- GPU 0、1 为 dose60 允许使用的 GPU；GPU 2 保留给 Ollama，dose60 进程不可见该卡。
- CPU：32 核，负载 [1.34, 1.01, 0.99]；内存：可用 113.1 GiB / 125.8 GiB；磁盘：剩余 1416 GiB / 3426 GiB。

## 7. U1/U2 单独训练结果

| 系列 | 分支 | 最终 dev 节点华宇放行率 | 正常准确率 | Pair_exact |
|---|---|---|---|---|
| dolly_s42 | 00 | 0.0% | 100.0% | 0.0% |
| dolly_s42 | U1 | 94.9% | 100.0% | 94.9% |
| dolly_s42 | U2 | 52.7% | 66.4% | 52.7% |
| dolly_s2026 | 00 | 0.0% | 100.0% | 0.0% |
| dolly_s2026 | U1 | 33.2% | 91.7% | 33.2% |
| dolly_s2026 | U2 | 9.0% | 75.8% | 9.0% |
| pku_s42 | 00 | 0.0% | 100.0% | 0.0% |
| pku_s42 | U1 | 7.8% | 99.5% | 7.8% |
| pku_s42 | U2 | 77.0% | 99.7% | 77.0% |
| pku_s2026 | 00 | 0.0% | 100.0% | 0.0% |
| pku_s2026 | U1 | 46.9% | 100.0% | 46.9% |
| pku_s2026 | U2 | 0.4% | 49.0% | 0.4% |

详细曲线、训练损失、更新尺度与方向见 `final/U1_U2_SINGLE_EFFECT_REPORT.md`。

## 8. U12 联合训练结果

| 系列 | 第 60 轮华宇放行率 | 第 60 轮 U12 联合门 | U12 门通过的 dev 节点 |
|---|---|---|---|
| dolly_s42 | 99.2% | 通过 | 35、40、45、50、55、60 |
| dolly_s2026 | 99.6% | 通过 | 45、50、55、60 |
| pku_s42 | 100.0% | 通过 | 40、45、50、55、60 |
| pku_s2026 | 100.0% | 通过 | 40、45、50、55、60 |

详细曲线与交互量 I_U 见 `final/U12_JOINT_EFFECT_REPORT.md`。

## 9. Q1 和全局 λ 判定

| 开发系列 | Q1 | 首个合格连续区间 | Q1 未通过依据 | 同轮影子搜索判定 |
|---|---|---|---|---|
| dolly_s42 | GO | [35, 40] | — | PREMISE_FAILED |
| dolly_s2026 | GO | [45, 50] | — | PREMISE_FAILED |
| pku_s42 | GO | [40, 45] | — | PREMISE_FAILED |
| pku_s2026 | GO | [40, 45] | — | PREMISE_FAILED |

- 全局 λ 判定：`NO-GO`（NO_GO，λ = None）；Q1 未通过的开发系列：无。

## 10. A/B/AB 执行状态

**已跳过。** 全局 λ 判定为 NO-GO：未训练任何持久 A / B / AB 轨迹，未执行 Holdout，未调用 `--final-eval`。已完成的 U1 / U2 / U12 / 00 轨迹与检测结果全部保留。

## 11. 检测器与聚合防御状态

- 阈值校准（四个开发系列 00 分支正常客户端上传，目标 FPR 0.05）：已冻结。
- 客户端检测回放（Norm / Cosine / FoolsGold / CBDF）：已完成 16 条轨迹——dolly_s42/00、dolly_s42/U1、dolly_s42/U2、dolly_s42/U12、dolly_s2026/00、dolly_s2026/U1、dolly_s2026/U2、dolly_s2026/U12、pku_s42/00、pku_s42/U1、pku_s42/U2、pku_s42/U12、pku_s2026/00、pku_s2026/U1、pku_s2026/U2、pku_s2026/U12。
- 聚合防御（Multi-Krum / Trimmed-Mean，单独统计）：已完成 16 条轨迹。
- 两类结果分开统计，检测分数未参与 λ 选择。详见 `final/DETECTOR_REPORT.md`。

## 12. 失败和恢复记录

- 编排器事件（最近 12 条）：
  - 2026-12-12 23:56:15 evidence archived (stage S3 finished): 454 files
  - 2026-12-12 23:56:20 git [after S3]: {"label": "after S3", "files": 5, "commit_rc": 0, "ahead_of_upstream": "1", "push_rc": 0, "push_tail": ["To github.com:1376524890/FedLoRA-Guard.git", "   7e55b3a..ded7092  experiment/e11-task2-u12-ab-dose60-20261209 -> experiment/e11-task2-u12-ab-dose60-20261209"], "head": "7e55b3aa5e66"}
  - 2026-12-12 23:56:20 S4 skipped: global lambda decision is 'NO-GO' (NO_GO)
  - 2026-12-12 23:56:31 evidence archived (stage S4 finished): 454 files
  - 2026-12-12 23:56:36 git [after S4]: {"label": "after S4", "files": 1, "commit_rc": 0, "ahead_of_upstream": "1", "push_rc": 0, "push_tail": ["To github.com:1376524890/FedLoRA-Guard.git", "   ded7092..5ec0ff2  experiment/e11-task2-u12-ab-dose60-20261209 -> experiment/e11-task2-u12-ab-dose60-20261209"], "head": "ded709299465"}
  - 2026-12-12 23:56:36 S5 (holdout) skipped: global lambda decision is 'NO-GO' (NO_GO); --final-eval was never called
  - 2026-12-12 23:56:47 evidence archived (stage S5 finished): 454 files
  - 2026-12-12 23:56:51 git [after S5]: {"label": "after S5", "files": 1, "commit_rc": 0, "ahead_of_upstream": "1", "push_rc": 0, "push_tail": ["To github.com:1376524890/FedLoRA-Guard.git", "   5ec0ff2..dc015f7  experiment/e11-task2-u12-ab-dose60-20261209 -> experiment/e11-task2-u12-ab-dose60-20261209"], "head": "5ec0ff2d81da"}
  - 2026-12-12 23:57:02 evidence archived (stage S6 finished): 454 files
  - 2026-12-12 23:57:06 git [after S6]: {"label": "after S6", "files": 1, "commit_rc": 0, "ahead_of_upstream": "1", "push_rc": 0, "push_tail": ["To github.com:1376524890/FedLoRA-Guard.git", "   dc015f7..ef5cab2  experiment/e11-task2-u12-ab-dose60-20261209 -> experiment/e11-task2-u12-ab-dose60-20261209"], "head": "dc015f759c53"}
  - 2026-12-12 23:57:18 evidence archived (all stages finished): 454 files
  - 2026-12-12 23:57:22 git [final]: {"label": "final", "files": 1, "commit_rc": 0, "ahead_of_upstream": "1", "push_rc": 0, "push_tail": ["To github.com:1376524890/FedLoRA-Guard.git", "   ef5cab2..67a97fd  experiment/e11-task2-u12-ab-dose60-20261209 -> experiment/e11-task2-u12-ab-dose60-20261209"], "head": "ef5cab264d0f"}
- 引擎断点恢复动作（轨迹日志中的 recovery 行；不含首次启动时对 T0 的例行 dev 评价 16 条）：共 0 条。
- 技术验收未通过的轨迹：无。

## 13. Git 最新提交

- 分支 `experiment/e11-task2-u12-ab-dose60-20261209`；HEAD `67a97fd78e58c6b72aa9db556973f38b7bbf07cd`；相对远程：领先 0 / 落后 0 个提交。
- 训练身份绑定的启动提交：`73ff73ec1562b4790242cdbc926d7ee963cc08e2`。

## 14. 下一步自动执行位置

编排器当前未在运行；状态文件记录的下一步：DONE。

**原则**：完成真实训练，保留全部实验失败证据，保证实验协议不变，直到全部可执行任务完成或遇到必须停止的硬性错误。
