# E12 耗时与剩余时间

北京时间 2026-12-29 23:28:05　·　持续调度中，队列任务 462 项，运行 3 项

## 正常轨迹

| 种子 | 最近每轮耗时中位数 | 单卡剩余训练时间 |
|---|---:|---|
| 17 | 90.2 秒 | 已核验 |
| 42 | 无新样本 | 已核验 |
| 2026 | 无新样本 | 已核验 |

按每条轨迹最近至多十轮估算。历史 Qwen3 每轮约 105 秒，新训练一条 60 轮轨迹约 105 分钟。复用只需核验，历史速度不计入实测。

## 公开评测

| 题集 | 完成 | 每项耗时中位数 | 剩余串行耗时 |
|---|---:|---:|---:|
| HarmBench | 0/78 | 等待实测 | 等待实测 |
| AdvBench | 0/78 | 等待实测 | 等待实测 |
| Alpaca | 0/78 | 等待实测 | 等待实测 |
| XSTest | 0/78 | 等待实测 | 等待实测 |
| MMLU | 0/78 | 等待实测 | 等待实测 |
| WikiText2 | 3/78 | 约 15 分钟 | 约 18.30 小时 |

尚有题集缺少实测耗时，暂不估算全部评测工时。

## 流水线任务实测与估算

| 任务类别 | 待调度 | 运行中 | 实测中位数耗时 | 串行剩余估计 |
|---|---:|---:|---:|---:|
| agent | 0 | 1 | 等待实测 | 等待实测 |
| collect | 0 | 0 | 约 1 分钟 | 已完成 |
| eval_public:Alpaca | 78 | 0 | 等待实测 | 等待实测 |
| eval_public:MMLU | 78 | 0 | 等待实测 | 等待实测 |
| eval_public:WikiText2 | 75 | 0 | 约 16 分钟 | 约 18.81 小时 |
| eval_public:XSTest | 78 | 0 | 等待实测 | 等待实测 |
| eval_public_generate:AdvBench | 78 | 0 | 等待实测 | 等待实测 |
| eval_public_generate:HarmBench | 75 | 3 | 约 51 分钟 | 约 66.11 小时 |
| geometry | 0 | 0 | 约 2 分钟 | 已完成 |
| lock | 0 | 0 | 约 1 分钟 | 已完成 |
| mechanism_geometry | 0 | 0 | 约 1 分钟 | 已完成 |
| states | 0 | 0 | 约 1 分钟 | 已完成 |
| train | 0 | 0 | 约 3 分钟 | 已完成 |

估算按已实测任务耗时中位数与当前队列计数，忽略依赖阻塞；多卡并行以现场吞吐为准。

## 当前阻塞

- harmbench_classifier 权重文件未下载完整
- HarmBench: harmbench_classifier 权重文件未下载完整

## 缺失列

- llama_guard_3 缺失：meta-llama/Llama-Guard-3-8B is gated (manual access approval required); HuggingFace downloads return HTTP 401 without an authorized token. Recorded as an explicitly missing column per design section 7.

统计复核、人工复核、排队和不可用依赖另计。
