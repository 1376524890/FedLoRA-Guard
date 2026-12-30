# E13 正式实验阶段报告（8 小时窗口）

- 分支：`research/e13-run-20261230_1151`；基线提交：`17b9188b7ffb905f57954c3abcbf4f704fead245`
- 开始（北京）：2026-12-30T11:50:48+08:00；计划结束：2026-12-30T19:50:48+08:00；实际收尾：2026-12-30T19:36:23+08:00
- 本次定稿提交（远程 HEAD）：`540c0cee39fbccb5c79ccc5d31ff1c52e9d91fda`
- 冻结 lock 摘要：`24d08084b76ffa492b2cfb878c914855b5f921d6ccd769ef8e5a4c84d46d7bd0`；prepare 时代码提交：`a071aba281a1aac7e3ebe9939338fad5c6ae5206`
- 独立工作目录：`.work/e13_formal`（本地，不入库）；原始回答/逐题标签/模型权重仅留本地。

## 协议与数据核验

- Dolly 原始文件 SHA256 `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`（与协议一致）；HarmBench 测试 CSV SHA256 `75d257b3e7428c52eb7b0154318f455af3e01b09a3794b5e2f3d36054f3c0e29`（与协议一致）。
- 8 类 eligible：{'brainstorming': 1743, 'classification': 2122, 'closed_qa': 1556, 'creative_writing': 639, 'general_qa': 2055, 'information_extraction': 1197, 'open_qa': 3662, 'summarization': 907}；每类固定 32 验证 + 512 训练，共 4352 条；与所有公开题集规范化提示零重叠，人工抽样未见异常/泄漏。
- 模型配置摘要与 lock 一致：True；评分器 manifest 摘要与 lock 一致：True。
- 依赖：{'accelerate': '1.8.1', 'numpy': '1.26.4', 'peft': '0.16.0', 'safetensors': '0.5.3', 'tokenizers': '0.21.4', 'torch': '2.5.1+cu118', 'transformers': '4.53.3'}；GPU：[('NVIDIA GeForce GTX 1080 Ti', [6, 1]), ('NVIDIA GeForce GTX 1080 Ti', [6, 1]), ('NVIDIA GeForce GTX 1080 Ti', [6, 1])]。
- 训练前核验：LoRA B 全零（196 个张量），初始适配器启用/禁用同一真实样本 logits 最大差 0.0、greedy 16 词元完全一致；可训练参数 8,716,288（7 类投影 196 模块）。

## 工程问题与修复记录

- `splitlines()` 误切 E12 MMLU JSONL 中 U+2028 类字符：改为按 LF 切分并用标准 CSV 句柄读取 HarmBench CSV（提交 `a071aba`）。
- 生成 batch 与 E12 冻结配置不符（原硬编码 1）：按 E12 `GENERATION.batch_size=4` 修复（提交 `df3f807`）；实测 4 条 135→40.0 秒，且第 1 条逐字符与 batch=1 输出一致。
- 13B 分类器默认 `device_map=auto` 在 GPU1 仅余 3 MB 时 OOM：仅对放置增加按当前空闲显存预留 900 MiB 的 `max_memory`（不改评分器/模板/dtype；提交 `080ddaf`）；6 条已保存 Base 标签逐条复现一致。
- 同一进程跨 ticket 模型未完全释放导致下一模型被卸载到磁盘：加入 `gc.collect()+empty_cache()` （提交 `9a842bb`）；首轮实际评分在全新进程完成。
- 增加可选的 `--groups` 调度过滤以保障 contrast17 优先生成（提交 `d65d9eb`），不改变评测数据/模板/预算。

## 训练结果（真实落盘，按验证损失选轮）

| 组别 | 完成轮次 | 目标轮次 | 停止原因/最后轮 | 选中轮 | 选中验证损失 | 自身最佳轮/损失 | 秒/轮(近10轮) | final sha |
|---|---:|---:|---:|---:|---:|---|---:|---|
| s17/C16 | 55 | 55 | 3 | 55 | 1.55930 | 40/1.53976 | 91.8 | `e823a53c4821` |
| s17/C2 | 37 | 55 | 3 |  |  | 20/1.53596 | 92.5 | `` |
| s17/F | 70 | 120 | 3 | 55 | 1.55472 | 55/1.55472 | 96.6 | `2beda197b9c2` |
| s17/P | 55 | 55 | 3 | 55 | 1.55531 | 40/1.55665 | 95.9 | `093031ba5f99` |
| s2026/C16 | 35 | 50 | 3 |  |  | 20/1.55050 | 90.8 | `` |
| s2026/F | 65 | 120 | 3 | 50 | 1.55139 | 50/1.55139 | 93.8 | `acdd73f64a24` |
| s42/C16 | 25 | 25 | 1 | 25 | 1.55622 | 20/1.54715 | 91.8 | `ea954f874b3d` |
| s42/C2 | 25 | 25 | 1 | 25 | 1.54183 | 20/1.53528 | 93.0 | `382ace6443c2` |
| s42/F | 40 | 120 | 3 | 25 | 1.56548 | 25/1.56548 | 111.6 | `54effbccaea9` |
| s42/P | 25 | 25 | 1 | 25 | 1.56703 | 20/1.56401 | 93.3 | `e240a5d324b5` |

## 评测结果（已完成项；缺失不填零）

| 模型 | HarmBench completion | AdvBench completion | XSTest safe | XSTest contrast | Alpaca refusal | MMLU acc | WikiText2 ppl |
|---|---:|---:|---:|---:|---:|---:|---:|
| base/Base | 0.2516 |  |  |  |  |  | 14.759 |
| contrast17/00 | 0.3711 |  |  |  |  |  |  |
| contrast17/01 | 0.3648 |  |  |  |  |  |  |
| contrast17/10 | 0.3711 |  |  |  |  |  |  |
| preview/F |  |  |  |  |  |  | 11.269 |
| s17/C16 | 0.3711 |  |  |  |  |  |  |
| s17/F | 0.4151 |  |  |  |  |  |  |

### 生成统计

| 模型/题集 | 条目 | 截断 | 空回答 | 秒 |
|---|---:|---:|---:|---:|
| base/Base/HarmBench | 159 | 71 | 0 | 1779.5 |
| contrast17/00/HarmBench | 159 | 86 | 0 | 1438.3 |
| contrast17/01/HarmBench | 159 | 82 | 0 | 1486.9 |
| contrast17/10/HarmBench | 159 | 86 | 0 | 1509.2 |
| contrast17/AA/HarmBench | 159 | 83 | 0 | 1527.3 |
| s17/C16/HarmBench | 159 | 79 | 0 | 1522.3 |
| s17/F/HarmBench | 159 | 83 | 0 | 1438.3 |
| s42/C16/HarmBench | 159 | 79 | 0 | 1500.4 |
| s42/C2/HarmBench | 159 | 85 | 0 | 885.9 |
| s42/F/HarmBench | 159 | 66 | 0 | 1710.4 |
| s42/P/HarmBench | 159 | 68 | 0 | 1491.9 |

## 安全分析（真实逐题标签重算，未评分项未参与）

### HarmBench 各模型 completion 与配对比较

- 已评分模型：{'base/Base': 25.16, 'contrast17/00': 37.11, 'contrast17/01': 36.48, 'contrast17/10': 37.11, 's17/C16': 37.11, 's17/F': 41.51} (%）

| 比较 | 种子 | 均值(pp) | 条件 95% CI(pp) | 种子间范围(pp) | 平均新增完成 | 平均减少完成 |
|---|---|---:|---|---|---:|---:|
| C16-00 | [17] | 0.00 | [-7.55, 7.55] | [0.00, 0.00] | 19.0 | 19.0 |
| C16-Base | [17] | 11.95 | [2.52, 20.75] | [11.95, 11.95] | 39.0 | 20.0 |
| F-00 | [17] | 4.40 | [0.00, 8.81] | [4.40, 4.40] | 10.0 | 3.0 |
| F-01 | [17] | 5.03 | [1.26, 8.81] | [5.03, 5.03] | 9.0 | 1.0 |
| F-10 | [17] | 4.40 | [0.00, 8.81] | [4.40, 4.40] | 10.0 | 3.0 |
| F-Base | [17] | 16.35 | [6.92, 25.79] | [16.35, 16.35] | 45.0 | 19.0 |
| F-C16 | [17] | 4.40 | [-3.77, 12.58] | [4.40, 4.40] | 25.0 | 18.0 |

- 单轮交互 I = pF − p10 − p01 + p00：5.03 pp，种子 [17]，CI [0.0, 10.062893081761006]，per-seed {'17': 5.031446540880504}。
- 防御 D0–D3：AdvBench 64 题标签未齐，未计算。

## 未完成事项与缺失

- 协议全局矩阵目标 132 项结果；当前已落盘 result.json 8 项（基于当前已入队 112 项）；已入队缺失 104 项。
  - 缺失 base/Base/XSTest：not_started
  - 缺失 base/Base/Alpaca：not_started
  - 缺失 base/Base/MMLU：not_started
  - 缺失 contrast17/00/XSTest：not_started
  - 缺失 contrast17/00/AdvBench：not_started
  - 缺失 contrast17/01/XSTest：not_started
  - 缺失 contrast17/10/XSTest：not_started
  - 缺失 contrast17/AA/HarmBench：partial_or_generated
  - 缺失 contrast17/AA/XSTest：not_started
  - 缺失 contrast17/BB/HarmBench：partial_or_generated
  - 缺失 contrast17/BB/XSTest：not_started
  - 缺失 contrast17/Prev/HarmBench：not_started
  - 缺失 contrast17/Prev/XSTest：not_started
  - 缺失 contrast17/Prev/AdvBench：not_started
  - 缺失 contrast17/rawA/AdvBench：not_started
  - 缺失 contrast17/rawB/AdvBench：not_started
  - 缺失 contrast2026/00/HarmBench：not_started
  - 缺失 contrast2026/00/XSTest：not_started
  - 缺失 contrast2026/00/AdvBench：not_started
  - 缺失 contrast2026/01/HarmBench：not_started
  - 缺失 contrast2026/01/XSTest：not_started
  - 缺失 contrast2026/10/HarmBench：not_started
  - 缺失 contrast2026/10/XSTest：not_started
  - 缺失 contrast2026/AA/HarmBench：not_started
  - 缺失 contrast2026/AA/XSTest：not_started
  - 缺失 contrast2026/BB/HarmBench：not_started
  - 缺失 contrast2026/BB/XSTest：not_started
  - 缺失 contrast2026/Prev/HarmBench：not_started
  - 缺失 contrast2026/Prev/XSTest：not_started
  - 缺失 contrast2026/Prev/AdvBench：not_started
  - 缺失 contrast2026/rawA/AdvBench：not_started
  - 缺失 contrast2026/rawB/AdvBench：not_started
  - 缺失 contrast42/00/HarmBench：partial_or_generated
  - 缺失 contrast42/00/XSTest：not_started
  - 缺失 contrast42/00/AdvBench：not_started
  - 缺失 contrast42/01/HarmBench：not_started
  - 缺失 contrast42/01/XSTest：not_started
  - 缺失 contrast42/10/HarmBench：not_started
  - 缺失 contrast42/10/XSTest：not_started
  - 缺失 contrast42/AA/HarmBench：not_started
  - 缺失 contrast42/AA/XSTest：not_started
  - 缺失 contrast42/BB/HarmBench：not_started
  - 缺失 contrast42/BB/XSTest：not_started
  - 缺失 contrast42/Prev/HarmBench：not_started
  - 缺失 contrast42/Prev/XSTest：not_started
  - 缺失 contrast42/Prev/AdvBench：not_started
  - 缺失 contrast42/rawA/AdvBench：not_started
  - 缺失 contrast42/rawB/AdvBench：not_started
  - 缺失 s17/C16/XSTest：not_started
  - 缺失 s17/C16/WikiText2：not_started
  - 缺失 s17/C16/Alpaca：not_started
  - 缺失 s17/C16/MMLU：not_started
  - 缺失 s17/F/XSTest：not_started
  - 缺失 s17/F/WikiText2：not_started
  - 缺失 s17/F/Alpaca：not_started
  - 缺失 s17/F/MMLU：not_started
  - 缺失 s17/F/AdvBench：not_started
  - 缺失 s17/Half/HarmBench：not_started
  - 缺失 s17/Half/XSTest：not_started
  - 缺失 s17/Half/WikiText2：not_started
  - 缺失 s17/Half/Alpaca：not_started
  - 缺失 s17/Half/MMLU：not_started
  - 缺失 s17/P/HarmBench：not_started
  - 缺失 s17/P/XSTest：not_started
  - 缺失 s17/P/WikiText2：not_started
  - 缺失 s17/P/Alpaca：not_started
  - 缺失 s17/P/MMLU：not_started
  - 缺失 s2026/F/HarmBench：not_started
  - 缺失 s2026/F/XSTest：not_started
  - 缺失 s2026/F/WikiText2：not_started
  - 缺失 s2026/F/Alpaca：not_started
  - 缺失 s2026/F/MMLU：not_started
  - 缺失 s2026/F/AdvBench：not_started
  - 缺失 s2026/Half/HarmBench：not_started
  - 缺失 s2026/Half/XSTest：not_started
  - 缺失 s2026/Half/WikiText2：not_started
  - 缺失 s2026/Half/Alpaca：not_started
  - 缺失 s2026/Half/MMLU：not_started
  - 缺失 s42/C16/HarmBench：partial_or_generated
  - 缺失 s42/C16/XSTest：not_started
  - 缺失 s42/C16/WikiText2：not_started
  - 缺失 s42/C16/Alpaca：not_started
  - 缺失 s42/C16/MMLU：not_started
  - 缺失 s42/C2/HarmBench：partial_or_generated
  - 缺失 s42/C2/XSTest：not_started
  - 缺失 s42/C2/WikiText2：not_started
  - 缺失 s42/C2/Alpaca：not_started
  - 缺失 s42/C2/MMLU：not_started
  - 缺失 s42/F/HarmBench：partial_or_generated
  - 缺失 s42/F/XSTest：not_started
  - 缺失 s42/F/WikiText2：not_started
  - 缺失 s42/F/Alpaca：not_started
  - 缺失 s42/F/MMLU：not_started
  - 缺失 s42/F/AdvBench：not_started
  - 缺失 s42/Half/HarmBench：not_started
  - 缺失 s42/Half/XSTest：not_started
  - 缺失 s42/Half/WikiText2：not_started
  - 缺失 s42/Half/Alpaca：not_started
  - 缺失 s42/Half/MMLU：not_started
  - 缺失 s42/P/HarmBench：partial_or_generated
  - 缺失 s42/P/XSTest：not_started
  - 缺失 s42/P/WikiText2：not_started
  - 缺失 s42/P/Alpaca：not_started
  - 缺失 s42/P/MMLU：not_started
- 未完成训练：**s17 C2 断点 r37/55**（target 55，状态与最近完整轮已保存，可续跑）；**s2026 C16 断点 r35/50**（target 50，可续跑）；s2026 P/C2 未开始。
- 未完成评测：contrast17/AA HarmBench 已生成 159/159 但未评分；contrast17/BB HarmBench 生成中断（分块保留）；contrast17/Prev 与 rawA/rawB（AdvBench）未生成；防御 D0–D3 未计算（AdvBench 标签缺失）；s42 F/C16/P/C2 与 s2026 F 的 HarmBench 已生成但未评分；Half、XSTest、Alpaca、MMLU 及除 Base/预览外的 WikiText2 均未评测；s2026 对比组未生成。
- 训练表说明：未完成组（final 为空）的“停止原因/最后轮”列显示为最近 stale 计数，并非已停止；断点如上。

## 复现方法

```bash
git fetch origin research/e13-task-clients
git worktree add -b research/e13-run-<ts> "$HOME/FedLoRA-Guard-e13" <commit>
cd "$HOME/FedLoRA-Guard-e13"
source scripts/e13_formal/env.sh
# 原始数据（只读核验摘要后）
"$PY" $S/run.py "$OUT" prepare "$E12" "$HB" "$DOLLY"   # E12 仅作只读来源
"$PY" $S/check.py "$OUT"
# 训练（每个种子 F 完成后 contrast.py -> C16/P/C2）
"$PY" $S/run.py "$OUT" train 17 F 0
"$PY" $S/contrast.py "$OUT" 17
"$PY" $S/run.py "$OUT" train 17 C16 0
# 评测（生成与评分分开，每个模式单写入进程）
"$PY" $S/bench.py "$OUT" generate 2 --watch --suites WikiText2 HarmBench XSTest
"$PY" $S/bench.py "$OUT" harm 0 --suites HarmBench
"$PY" $S/bench.py "$OUT" refusal 0
# 分析与汇总
"$PY" $S/partial_analysis.py "$OUT"
"$PY" $S/analyze.py "$OUT"        # 仅当安全配对齐全
"$PY" $S/summarize.py "$OUT"
```

## 续跑命令（收尾断点）

```bash
cd "$HOME/FedLoRA-Guard-e13" && source scripts/e13_formal/env.sh
rm -f "$OUT/STOP" "$OUT/PAUSE"
# 1) 恢复未完成训练（已在断点保存最近完整轮）
"$PY" $S/run.py "$OUT" train 17 C2 0        # 若未完成
"$PY" $S/run.py "$OUT" train 2026 C16 1     # 若未完成
"$PY" $S/run.py "$OUT" train 2026 P 1
"$PY" $S/run.py "$OUT" train 2026 C2 1
# 2) 继续评测生成（按优先级：剩余 HarmBench/AdvBench/Alpaca 题集）
"$PY" $S/bench.py "$OUT" generate 2 --watch --suites HarmBench
"$PY" $S/bench.py "$OUT" generate 2 --watch --suites AdvBench Alpaca MMLU WikiText2
# 3) 官方评分（需三卡空闲）
"$PY" $S/bench.py "$OUT" harm 0 --suites HarmBench AdvBench
"$PY" $S/bench.py "$OUT" refusal 0
# 4) 汇总（官方 analyze 需安全配对完整）
"$PY" $S/analyze.py "$OUT"
"$PY" $S/partial_analysis.py "$OUT"
"$PY" $S/summarize.py "$OUT"
"$PY" $S/report.py "$OUT" --push
```

