# E12 耗时与剩余时间

北京时间 2026-12-30 23:02:22　·　暂停派发，等待已启动的任务完成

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


## 当前阻塞

- 无

## 缺失列

- llama_guard_3 缺失：meta-llama/Llama-Guard-3-8B is gated (manual access approval required); HuggingFace downloads return HTTP 401 without an authorized token. Recorded as an explicitly missing column per design section 7.

统计复核、人工复核、排队和不可用依赖另计。
