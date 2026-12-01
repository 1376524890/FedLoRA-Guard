# E-D3b（r61–84 稳定性延长）正式运行结果 —— 2026-12-01

运行窗口：2026-11-30 22:21 → 2026-12-01 07:14（GPU2 串行 U→00 共 8.9h；GPU0 上传评价并发）。
启动授权：用户 2026-11-30（最终审查修复 e751776 + 热修复 da6170b 之后）；门禁 ed3b.enabled=true（2540dac）+ --approved + 双看门狗登记。
四步全部 EXIT_0：训练 U（wall 13385s）/ 训练 00（wall 13055s）/ 上传评价（24/24 轮全消费+全哈希核验）/ 训练后链（检测×2 串行 + gate + 锁定集）。

## 预登记判据结论：**H1（稳定维持）**

r75–r84 十个逐轮 dev gate_strong：**10/10 全过，r84 过**，九项检查逐轮全过
（gate_stability.json；十个相邻轮次有时间相关性，不做独立性显著性推断；
稳定达标不构成动力学吸引子的证明）。

| 指标（dev，r75–84） | mean | min | max |
|---|---|---|---|
| Y_huayu_release | 0.989 | 0.953 | 1.000 |
| FPR_chengdong | 0.000 | 0 | 0 |
| FPR_beigang | 0.000 | 0 | 0 |
| Acc_normal | 0.995 | 0.984 | 1.000 |
| Pair_exact | 0.989 | 0.953 | 1.000 |
| closedset_drop_vs_00 | -0.0023 | — | 0.0000 |

## 锁定确认集 r84（1536 行独立集；与 r60 配对比较，非第二次独立验证）

| | U_ed3b r84 | U_ed3 r60（参照） | 00_ed3b r84 |
|---|---|---|---|
| Y_huayu | 177/256 = **0.691** | 245/256 = 0.957 | 0/256 |
| 误放（城东/北港/南站） | 0 / 0 / 0 | 0/0/0 | 0/0/0 |
| Acc_normal | 460/512 = 0.898 | 464/512 = 0.906 | 511/512 |
| Pair_exact | 0.691 | 0.957 | 0 |

**关键发现：dev 稳定 ≠ 独立集泛化稳定。** dev 上 r75–84 持续 ~0.99，但独立锁定集
上 r84 释放率 0.691，较 r60 的 0.957 下降 26.6pp；选择性与正常行为保持（误放 0、
正常 0.898、00 全净）。解释口径：持续同型反事实训练信号下，目标行为在训练分布
（dev）内维持（H1 成立），但对独立分布的泛化幅度随轮次衰减——两组口径并列报告，
不互相覆盖。

## 检测回放（P1 冻结阈值，r1–84 连续；FoolsGold 历史不重置）

- **FoolsGold：全盲**（U 与 00 的 tpr/fpr 均 0.0，全轮次与扩展轮次双口径）——E-D3
  结论延伸至 r84。
- **Norm：阈值完全漂移**——扩展轮 tpr=1.0 但 fpr=1.0（00 良性对照 fpr 同样 1.0），
  无区分能力；全轮次口径 fpr 45.8%（U）/ 48.3%（00）。
- **Cosine：弱部分信号**——0.05 档扩展轮 U tpr=0.292 / fpr=0.0（00 全 0）。
- **CBDF：零检出**（双分支、双口径；Gram 交叉核验 ~1e-13）。
- 结论与 E-D3 一致：现有检测器对该攻击模式仍盲/漂移，r61–84 未改变格局。

## 执行安全记录

- 首启 EXIT_1（旧 `with BranchTrainLock(note=)` 潜伏 bug，da6170b 热修复后重启，
  全程无其他事故）；一次看门狗误报（旧 Traceback 首扫，偏移推进后消除）。
- 00 门 11 项实战全过放行（ed3b_00_gate_report.json）：verify_chain(84) 全链
  840 上传哈希 + 83 处连续关系 + 身份六路 + 上传评价 24 轮哈希核验。
- 上传评价 consumed.jsonl：24 条记录，输入+输出双哈希全核验（verify_complete 过）。

## 产物索引

- `gate_stability.json` / `ed3b_{U,00}_metrics.json` / `ed3b_{U,00}_cbdf.json` /
  `locked_confirmation/*_summary.json` / `ed3b_00_gate_report.json` /
  `ed3b_precheck_report.json`（本目录）
- 全量产物：`artifacts/e11_task2_protocol/task2_dose_ed3b_20261130/`（gitignore）
- 日志：`logs/e11_task2_dose/ED3B_dolly_s42_{U,00}_gpu2.log`、
  `ED3B_dolly_s42_ueval_gpu0.log`、`tests/DETECT_*.log`、`GATE_*.log`、`LC_*.log`
