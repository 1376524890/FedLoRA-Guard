# E13 运行时状态（自动只读检查 E12）

- 更新时间：2026-12-30T11:03:55+08:00
- 增量监视截止：2026-12-31T11:00:00+08:00
- E12 控制器 PID：4106155；当前状态：暂停派发；STOP=False PAUSE=True
- E12 已核验回执：3/468；已核验题集计数：{'WikiText2': 3}
- HarmBench 生成完成标记：42/78；按组：{'s17_r30': 13, 's17_r60': 3, 's2026_r30': 13, 's42_r30': 13}
- HarmBench 正式评分已核验：0/78；已核验 HarmBench 键：[]
- HarmBench 未核验优先级剩余：{'P0': 12, 'P1': 12, 'P2': 15, 'P3': 39}；其中未生成：36
- 评分产物文件：summary=3，evidence=3
- 控制器 task_failures：{}；最近失败事件：2 条（最近：[{'time': '2026-12-29 21:58:50', 'event': 'exit', 'name': 'mech_geom_s17_r30_AB', 'code': 1, 'seconds': 30, 'kind': 'task', 'category': 'mechanism_geometry'}, {'time': '2026-12-29 22:00:51', 'event': 'exit', 'name': 'eval_s17_r30_00_WikiText2', 'code': -15, 'seconds': 60, 'kind': 'task', 'category': 'eval_public:WikiText2'}]）
- E13 报告一致性：RESULTS 已核验键 3 vs 当前 3，in_sync=True；RESULTS 更新时间 2026-12-30T04:18:02+08:00
- 最近一次 E13 重建：None rc=None log=None commit=None

## 当前运行任务

| 任务 | GPU | 类别 | 已运行(秒) | PID |
|---|---:|---|---:|---:|
| eval_s17_r60_AA_HarmBench_gen | 1 | eval_public_generate:HarmBench | 1563 | 1967573 |
| eval_s17_r60_AB_HarmBench_gen | 0 | eval_public_generate:HarmBench | 1715 | 1960425 |
| eval_s17_r60_BB_HarmBench_gen | 2 | eval_public_generate:HarmBench | 1341 | 1990485 |

## GPU

| GPU | 已用 MiB | 空闲 MiB | 利用率 % |
|---:|---:|---:|---:|
| 0 | 7871 | 3296 | 34 |
| 1 | 8237 | 2930 | 33 |
| 2 | 8819 | 2348 | 29 |

## 实测吞吐与剩余估算

- HarmBench 生成任务中位耗时：约 50.7 分钟（3041.5 秒/项）
- HarmBench 正式评分任务中位耗时：等待实测（等待实测 秒/任务）
- 剩余 HarmBench 生成（未生成 36 项，3 卡并行估计）：约 10.14 小时
- 剩余 HarmBench 正式评分（未核验 78 项，全卡串行估计）：等待实测
- 生成完成标记与评分/核验严格分开：只有 `completed/` 回执进入研究结论。

## 评分产物状态（仅已有 summary）

| 键 | status | n_scored | elapsed_s | peak_mib |
|---|---|---:|---:|---|
| s17_r30/00/WikiText2 | scored | 584 | 960.083 | None |
| s17_r30/01/WikiText2 | scored | 584 | 875.362 | None |
| s17_r30/10/WikiText2 | scored | 584 | 878.576 | None |

## E12 队列优先级摘要

- pipeline_pending 总数：465；HarmBench 生成待调度 36，HarmBench 评分待调度 42；按优先级的 HarmBench 键计数：{}
- blockers：[]

