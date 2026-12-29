# E12 实验进度

北京时间 2026-12-30 07:29:33　·　持续调度中，队列任务 465 项，运行 3 项

历史记录已审计 5/5 组。正常轨迹已核验 3/3 条。公开评测已核验 3/468 项。
控制器队列：可调度任务 465 项，正在运行 3 项。

Agent 状态为执行中（会话启动 43 次，正常退出 40 次；Agent 正常退出不计为实验进展，进度只按核验产物统计）。

缺失评分器列：llama_guard_3 缺失：meta-llama/Llama-Guard-3-8B is gated (manual access approval required); HuggingFace downloads return HTTP 401 without an authorized token. Recorded as an explicitly missing column per design section 7.。

| 种子 | 轮次 | 状态 |
|---|---:|---|
| 17 | 60/60 | 训练并核验 |
| 42 | 60/60 | 复用并核验 |
| 2026 | 60/60 | 复用并核验 |

## 当前任务

| 任务 | 类别 | 资源 | GPU | PID | 已运行 |
|---|---|---|---:|---:|---:|
| agent | agent | agent | - | 1377346 | 232 秒 |
| eval_s2026_r30_AA_HarmBench_gen | eval_public_generate:HarmBench | gpu | 0 | 1335756 | 1141 秒 |
| eval_s2026_r30_AC_HarmBench_gen | eval_public_generate:HarmBench | gpu | 1 | 1360115 | 616 秒 |
| eval_s2026_r30_BB_HarmBench_gen | eval_public_generate:HarmBench | gpu | 2 | 1342650 | 999 秒 |

## GPU 使用

| GPU | 空闲显存 (MiB) | 利用率 (%) |
|---:|---:|---:|
| 0 | 3296 | 48 |
| 1 | 2930 | 56 |
| 2 | 2348 | 41 |

## 阻塞原因

- 无

| 组合 | 已完成模型与题集组合 |
|---|---:|
| s17_r30 | 3/78 |
| s42_r30 | 0/78 |
| s2026_r30 | 0/78 |
| s17_r60 | 0/78 |
| s42_r60 | 0/78 |
| s2026_r60 | 0/78 |

每项对应一个种子、一个检查点、一个模型状态和一套完整题集。部分评分不计入完成数。
正常轨迹的完成依据是第 30、60 轮的真实 FedAvg 逐张量复核。
下一项待核验记录为 s17_r30/00/HarmBench。
