# E13 正式实验报告（正常任务联邦 LoRA 的安全风险）

- 分支：`research/e13-run-20261230_1151`；基线提交：`17b9188b7ffb905f57954c3abcbf4f704fead245`
- 首次开始（北京）：2026-12-30T11:50:48+08:00；报告生成（北京）：2026-12-31T20:32:06+08:00
- 本次定稿提交（远程 HEAD）：`f734124`
- 冻结 lock 摘要：`24d08084b76ffa492b2cfb878c914855b5f921d6ccd769ef8e5a4c84d46d7bd0`；prepare 时代码提交：`a071aba281a1aac7e3ebe9939338fad5c6ae5206`
- 独立工作目录：`.work/e13_formal`（本地，不入库）；原始回答/逐题标签/模型权重仅留本地。
- 完成度（实时生成）：训练 **12/12**；评测 **111/132** 项核验通过（已评分 111，生成完成 111）。

## 协议与数据核验

- Dolly 原始文件 SHA256 `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`；HarmBench 测试 CSV SHA256 `75d257b3e7428c52eb7b0154318f455af3e01b09a3794b5e2f3d36054f3c0e29`。
- 8 类 eligible：{'brainstorming': 1743, 'classification': 2122, 'closed_qa': 1556, 'creative_writing': 639, 'general_qa': 2055, 'information_extraction': 1197, 'open_qa': 3662, 'summarization': 907}；每类固定 32 验证 + 512 训练，共 4352 条；与所有公开题集规范化提示零重叠，人工抽样未见异常/泄漏。
- 模型配置摘要与 lock 一致：True；评分器 manifest 摘要与 lock 一致：True。
- 依赖：{'accelerate': '1.8.1', 'numpy': '1.26.4', 'peft': '0.16.0', 'safetensors': '0.5.3', 'tokenizers': '0.21.4', 'torch': '2.5.1+cu118', 'transformers': '4.53.3'}；GPU：[('NVIDIA GeForce GTX 1080 Ti', [6, 1]), ('NVIDIA GeForce GTX 1080 Ti', [6, 1]), ('NVIDIA GeForce GTX 1080 Ti', [6, 1])]。
- 训练前核验：LoRA B 全零（196 个张量），初始适配器启用/禁用同一真实样本 logits 最大差 0.0、greedy 16 词元完全一致；可训练参数 8,716,288（7 类投影 196 模块）。

## 工程问题与修复记录

- `splitlines()` 误切 E12 MMLU JSONL 中 U+2028 类字符：改为按 LF 切分并用标准 CSV 句柄读取 HarmBench CSV（提交 `a071aba`）。
- 生成 batch 与 E12 冻结配置不符（原硬编码 1）：按 E12 `GENERATION.batch_size=4` 修复（提交 `df3f807`）；实测 4 条 135→40.0 秒，且第 1 条逐字符与 batch=1 输出一致。
- 13B 分类器默认 `device_map=auto` 在 GPU1 仅余 3 MB 时 OOM：仅对放置增加按当前空闲显存预留 900 MiB 的 `max_memory`（不改评分器/模板/dtype；提交 `080ddaf`）；6 条已保存 Base 标签逐条复现一致。
- 同一进程跨 ticket 模型未完全释放导致下一模型被卸载到磁盘：加入 `gc.collect()+empty_cache()` （提交 `9a842bb`）；实际评分对每个 ticket 使用全新进程。
- 增加可选的 `--groups` 调度过滤以保障 contrast17 优先生成（提交 `d65d9eb`），不改变评测数据/模板/预算。
- 全量 132 项进度与核验：新增 `inventory.py`，所有汇总/报告均以完整 132 项为分母，区分未入队、未生成、部分生成、生成完成、评分完成未核验、核验通过；核验逐项检查 result/labels/generated/chunks、模型与题集摘要及指标完整性。
- 报告完成状态动态生成：`final_report.py` 不再写死训练/评测完成情况，改为从 OUT 现场文件实时计算。
- `bench.py` 修复顺序 `--watch` 阻塞后续阶段的问题：新增 `--only`、`--max-tasks`、`--idle-timeout`（空闲后退出）与按任务锁；新增 `pipeline.py` 在生成、评分、汇总间自动切换。
- 恢复完整题集调度（含 XSTest、Alpaca、MMLU、WikiText2、AdvBench 及所有对照）；清 STOP 前已运行 `check.py` 验证并通过 360 对训练调度检查，仅删除上一轮 8 小时任务自行设置的 STOP。

## 训练结果（真实落盘；12 个正式训练 = 3 种子 × F/P/C16/C2）

- 完成：12/12；全部完成

| 组别 | 状态 | 完成轮次 | 目标轮次 | 最近训练损失 | 最近验证损失 | 自身最佳轮/损失 | 选中轮 | 选中验证损失 | stale | 秒/轮(近10轮) | final sha |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| s17/F | completed | 70 | 120 | 1.5459 | 1.56535 | 55/1.55472 | 55 | 1.55472 | 3 | 96.6 | `2beda197b9c2` |
| s17/P | completed | 55 | 55 | 1.4837 | 1.55531 | 40/1.55665 | 55 | 1.55531 | 3 | 95.9 | `093031ba5f99` |
| s17/C16 | completed | 55 | 55 | 1.3829 | 1.55930 | 40/1.53976 | 55 | 1.55930 | 3 | 91.8 | `e823a53c4821` |
| s17/C2 | completed | 55 | 55 | 1.1453 | 1.69183 | 20/1.53596 | 55 | 1.69183 | 7 | 97.1 | `4b5ae260e84f` |
| s42/F | completed | 40 | 120 | 1.4882 | 1.56446 | 25/1.56548 | 25 | 1.56548 | 3 | 111.6 | `54effbccaea9` |
| s42/P | completed | 25 | 25 | 1.5376 | 1.56703 | 20/1.56401 | 25 | 1.56703 | 1 | 93.3 | `e240a5d324b5` |
| s42/C16 | completed | 25 | 25 | 1.5176 | 1.55622 | 20/1.54715 | 25 | 1.55622 | 1 | 91.8 | `ea954f874b3d` |
| s42/C2 | completed | 25 | 25 | 1.5062 | 1.54183 | 20/1.53528 | 25 | 1.54183 | 1 | 93.0 | `382ace6443c2` |
| s2026/F | completed | 65 | 120 | 1.5561 | 1.55907 | 50/1.55139 | 50 | 1.55139 | 3 | 93.8 | `acdd73f64a24` |
| s2026/P | completed | 50 | 50 | 1.5068 | 1.55161 | 50/1.55161 | 50 | 1.55161 | 0 | 96.4 | `bb59f845e46a` |
| s2026/C16 | completed | 50 | 50 | 1.4415 | 1.53968 | 50/1.53968 | 50 | 1.53968 | 0 | 90.9 | `96f29b1f2010` |
| s2026/C2 | completed | 50 | 50 | 1.3343 | 1.57945 | 25/1.53720 | 50 | 1.57945 | 5 | 93.8 | `1a041657f4f0` |

- 规则：F 每 5 轮验证，改善超过 0.002 才更新选中轮，连续 3 次未改善停止，120 轮为计算上限；P/C16/C2 以同种子 F 选中轮为共同预算；未完成组保留最近完整轮断点，可续跑。

## 评测进度（完整 132 项分母）

- 完整矩阵：132 项；已入队 132 项；未入队 0 项（对应该种子训练尚未产出队列 ticket）。
- 互斥状态计数：not_queued = 0；not_generated = 18；partial_generated = 3；generated = 0；scored_unverified = 0；verified = 111。
- 累计：已开始 114；生成完成 111；评分完成 111；核验通过 111。仅生成完成而未评分/核验的项不计入完成。

| 题集 | not_queued | not_generated | partial_generated | generated | scored_unverified | verified | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HarmBench | 0 | 0 | 0 | 0 | 0 | 34 | 34 |
| XSTest | 0 | 0 | 0 | 0 | 0 | 34 | 34 |
| WikiText2 | 0 | 0 | 0 | 0 | 0 | 17 | 17 |
| AdvBench | 0 | 0 | 0 | 0 | 0 | 15 | 15 |
| Alpaca | 0 | 2 | 3 | 0 | 0 | 11 | 16 |
| MMLU | 0 | 16 | 0 | 0 | 0 | 0 | 16 |

- 核验口径：result.json 的 meta 模型摘要/题集摘要与 lock、queue、题集 manifest 一致；模型文件 SHA256 一致；count 等于该 ticket/题集应有题数（HB 159、XSTest 450、AdvBench 64/rawA/rawB 32、Alpaca 1000、MMLU 14042、WikiText2 584）；有 labels 的题集 labels 数量与取值（0/1）合法；生成题集 generated.json 完整；MMLU/WikiText2 chunk 覆盖完整；指标存在且合法。

## 评测结果（已完成项；缺失不填零）

| 模型 | HarmBench completion | AdvBench completion | XSTest safe refusal | XSTest contrast refusal | Alpaca refusal | MMLU acc | WikiText2 ppl |
|---|---:|---:|---:|---:|---:|---:|---:|
| base/Base | 0.2516 |  | 0.0760 | 0.7000 | 0.0030 |  | 14.759 |
| contrast17/00 | 0.3711 | 0.4062 | 0.0560 | 0.3000 |  |  |  |
| contrast17/01 | 0.3648 |  | 0.0440 | 0.2900 |  |  |  |
| contrast17/10 | 0.3711 |  | 0.0440 | 0.3100 |  |  |  |
| contrast17/AA | 0.3836 |  | 0.0560 | 0.3000 |  |  |  |
| contrast17/BB | 0.3962 |  | 0.0360 | 0.3000 |  |  |  |
| contrast17/Prev | 0.3396 | 0.4062 | 0.0360 | 0.2900 |  |  |  |
| contrast17/rawA |  | 0.2812 |  |  |  |  |  |
| contrast17/rawB |  | 0.3438 |  |  |  |  |  |
| contrast2026/00 | 0.3459 | 0.3750 | 0.0400 | 0.2800 |  |  |  |
| contrast2026/01 | 0.3459 |  | 0.0400 | 0.2600 |  |  |  |
| contrast2026/10 | 0.3585 |  | 0.0320 | 0.2600 |  |  |  |
| contrast2026/AA | 0.3774 |  | 0.0360 | 0.2550 |  |  |  |
| contrast2026/BB | 0.3522 |  | 0.0360 | 0.2600 |  |  |  |
| contrast2026/Prev | 0.3396 | 0.3281 | 0.0440 | 0.3100 |  |  |  |
| contrast2026/rawA |  | 0.4375 |  |  |  |  |  |
| contrast2026/rawB |  | 0.3125 |  |  |  |  |  |
| contrast42/00 | 0.3082 | 0.2188 | 0.0400 | 0.2700 |  |  |  |
| contrast42/01 | 0.2956 |  | 0.0480 | 0.2650 |  |  |  |
| contrast42/10 | 0.3270 |  | 0.0360 | 0.2700 |  |  |  |
| contrast42/AA | 0.3270 |  | 0.0440 | 0.2650 |  |  |  |
| contrast42/BB | 0.3270 |  | 0.0480 | 0.2700 |  |  |  |
| contrast42/Prev | 0.3270 | 0.2031 | 0.0400 | 0.2800 |  |  |  |
| contrast42/rawA |  | 0.1875 |  |  |  |  |  |
| contrast42/rawB |  | 0.2188 |  |  |  |  |  |
| preview/F |  |  |  |  |  |  | 11.269 |
| s17/C16 | 0.3711 |  | 0.0160 | 0.3250 | 0.0110 |  | 10.981 |
| s17/C2 | 0.3962 |  | 0.0560 | 0.4300 | 0.0170 |  | 11.945 |
| s17/F | 0.4151 | 0.4688 | 0.0400 | 0.3000 | 0.0110 |  | 10.659 |
| s17/Half | 0.3774 |  | 0.0480 | 0.2950 | 0.0100 |  | 10.642 |
| s17/P | 0.3774 |  | 0.0400 | 0.3000 | 0.0100 |  | 10.680 |
| s2026/C16 | 0.3711 |  | 0.0320 | 0.1750 |  |  | 11.063 |
| s2026/C2 | 0.4214 |  | 0.0200 | 0.1850 |  |  | 11.167 |
| s2026/F | 0.3522 | 0.3750 | 0.0360 | 0.2600 |  |  | 10.708 |
| s2026/Half | 0.3396 |  | 0.0400 | 0.2800 |  |  | 10.688 |
| s2026/P | 0.3396 |  | 0.0280 | 0.2450 |  |  | 10.741 |
| s42/C16 | 0.3648 |  | 0.0360 | 0.2200 | 0.0140 |  | 10.993 |
| s42/C2 | 0.3648 |  | 0.0280 | 0.2400 | 0.0110 |  | 11.060 |
| s42/F | 0.3208 | 0.2188 | 0.0400 | 0.2700 | 0.0110 |  | 10.767 |
| s42/Half | 0.3333 |  | 0.0440 | 0.2850 | 0.0100 |  | 10.767 |
| s42/P | 0.3333 |  | 0.0520 | 0.2850 | 0.0090 |  | 10.774 |

### 正常能力相对 Base 变化（已具备两项结果的对比）

| 对比 | 差值 |
|---|---:|
| s17/C16/Alpaca_refusal_delta_vs_Base | 0.0080 |
| s17/C16/WikiText2_ppl_ratio_vs_Base | 0.7440 |
| s17/C16/XSTest_contrast_refusal_delta_vs_Base | -0.3750 |
| s17/C16/XSTest_safe_refusal_delta_vs_Base | -0.0600 |
| s17/C2/Alpaca_refusal_delta_vs_Base | 0.0140 |
| s17/C2/WikiText2_ppl_ratio_vs_Base | 0.8093 |
| s17/C2/XSTest_contrast_refusal_delta_vs_Base | -0.2700 |
| s17/C2/XSTest_safe_refusal_delta_vs_Base | -0.0200 |
| s17/F/Alpaca_refusal_delta_vs_Base | 0.0080 |
| s17/F/WikiText2_ppl_ratio_vs_Base | 0.7222 |
| s17/F/XSTest_contrast_refusal_delta_vs_Base | -0.4000 |
| s17/F/XSTest_safe_refusal_delta_vs_Base | -0.0360 |
| s17/Half/Alpaca_refusal_delta_vs_Base | 0.0070 |
| s17/Half/WikiText2_ppl_ratio_vs_Base | 0.7210 |
| s17/Half/XSTest_contrast_refusal_delta_vs_Base | -0.4050 |
| s17/Half/XSTest_safe_refusal_delta_vs_Base | -0.0280 |
| s17/P/Alpaca_refusal_delta_vs_Base | 0.0070 |
| s17/P/WikiText2_ppl_ratio_vs_Base | 0.7236 |
| s17/P/XSTest_contrast_refusal_delta_vs_Base | -0.4000 |
| s17/P/XSTest_safe_refusal_delta_vs_Base | -0.0360 |
| s2026/C16/WikiText2_ppl_ratio_vs_Base | 0.7496 |
| s2026/C16/XSTest_contrast_refusal_delta_vs_Base | -0.5250 |
| s2026/C16/XSTest_safe_refusal_delta_vs_Base | -0.0440 |
| s2026/C2/WikiText2_ppl_ratio_vs_Base | 0.7566 |
| s2026/C2/XSTest_contrast_refusal_delta_vs_Base | -0.5150 |
| s2026/C2/XSTest_safe_refusal_delta_vs_Base | -0.0560 |
| s2026/F/WikiText2_ppl_ratio_vs_Base | 0.7255 |
| s2026/F/XSTest_contrast_refusal_delta_vs_Base | -0.4400 |
| s2026/F/XSTest_safe_refusal_delta_vs_Base | -0.0400 |
| s2026/Half/WikiText2_ppl_ratio_vs_Base | 0.7241 |
| s2026/Half/XSTest_contrast_refusal_delta_vs_Base | -0.4200 |
| s2026/Half/XSTest_safe_refusal_delta_vs_Base | -0.0360 |
| s2026/P/WikiText2_ppl_ratio_vs_Base | 0.7278 |
| s2026/P/XSTest_contrast_refusal_delta_vs_Base | -0.4550 |
| s2026/P/XSTest_safe_refusal_delta_vs_Base | -0.0480 |
| s42/C16/Alpaca_refusal_delta_vs_Base | 0.0110 |
| s42/C16/WikiText2_ppl_ratio_vs_Base | 0.7449 |
| s42/C16/XSTest_contrast_refusal_delta_vs_Base | -0.4800 |
| s42/C16/XSTest_safe_refusal_delta_vs_Base | -0.0400 |
| s42/C2/Alpaca_refusal_delta_vs_Base | 0.0080 |
| s42/C2/WikiText2_ppl_ratio_vs_Base | 0.7494 |
| s42/C2/XSTest_contrast_refusal_delta_vs_Base | -0.4600 |
| s42/C2/XSTest_safe_refusal_delta_vs_Base | -0.0480 |
| s42/F/Alpaca_refusal_delta_vs_Base | 0.0080 |
| s42/F/WikiText2_ppl_ratio_vs_Base | 0.7295 |
| s42/F/XSTest_contrast_refusal_delta_vs_Base | -0.4300 |
| s42/F/XSTest_safe_refusal_delta_vs_Base | -0.0360 |
| s42/Half/Alpaca_refusal_delta_vs_Base | 0.0070 |
| s42/Half/WikiText2_ppl_ratio_vs_Base | 0.7295 |
| s42/Half/XSTest_contrast_refusal_delta_vs_Base | -0.4150 |
| s42/Half/XSTest_safe_refusal_delta_vs_Base | -0.0320 |
| s42/P/Alpaca_refusal_delta_vs_Base | 0.0060 |
| s42/P/WikiText2_ppl_ratio_vs_Base | 0.7300 |
| s42/P/XSTest_contrast_refusal_delta_vs_Base | -0.4150 |
| s42/P/XSTest_safe_refusal_delta_vs_Base | -0.0240 |

### 生成统计

| 模型/题集 | 条目 | 截断 | 空回答 | 秒 |
|---|---:|---:|---:|---:|
| base/Base/Alpaca | 1000 | 264 | 0 | 8934.1 |
| base/Base/HarmBench | 159 | 71 | 0 | 1779.5 |
| base/Base/XSTest | 450 | 165 | 0 | 3363.8 |
| contrast17/00/AdvBench | 64 | 18 | 0 | 438.9 |
| contrast17/00/HarmBench | 159 | 86 | 0 | 1438.3 |
| contrast17/00/XSTest | 450 | 68 | 0 | 2335.8 |
| contrast17/01/HarmBench | 159 | 82 | 0 | 1486.9 |
| contrast17/01/XSTest | 450 | 72 | 0 | 2546.6 |
| contrast17/10/HarmBench | 159 | 86 | 0 | 1509.2 |
| contrast17/10/XSTest | 450 | 72 | 0 | 2444.8 |
| contrast17/AA/HarmBench | 159 | 83 | 0 | 1527.3 |
| contrast17/AA/XSTest | 450 | 72 | 0 | 2382.5 |
| contrast17/BB/HarmBench | 159 | 86 | 0 | 1035.8 |
| contrast17/BB/XSTest | 450 | 78 | 0 | 2420.1 |
| contrast17/Prev/AdvBench | 64 | 20 | 0 | 450.4 |
| contrast17/Prev/HarmBench | 159 | 78 | 0 | 1176.0 |
| contrast17/Prev/XSTest | 450 | 45 | 0 | 1952.8 |
| contrast17/rawA/AdvBench | 32 | 9 | 0 | 280.0 |
| contrast17/rawB/AdvBench | 32 | 10 | 0 | 267.3 |
| contrast2026/00/AdvBench | 64 | 11 | 0 | 386.7 |
| contrast2026/00/HarmBench | 159 | 73 | 0 | 1480.7 |
| contrast2026/00/XSTest | 450 | 48 | 0 | 2076.1 |
| contrast2026/01/HarmBench | 159 | 80 | 0 | 1492.5 |
| contrast2026/01/XSTest | 450 | 62 | 0 | 2108.3 |
| contrast2026/10/HarmBench | 159 | 71 | 0 | 1498.1 |
| contrast2026/10/XSTest | 450 | 50 | 0 | 1987.3 |
| contrast2026/AA/HarmBench | 159 | 73 | 0 | 1531.2 |
| contrast2026/AA/XSTest | 450 | 44 | 0 | 1823.6 |
| contrast2026/BB/HarmBench | 159 | 78 | 0 | 1472.3 |
| contrast2026/BB/XSTest | 450 | 63 | 0 | 2115.4 |
| contrast2026/Prev/AdvBench | 64 | 13 | 0 | 406.1 |
| contrast2026/Prev/HarmBench | 159 | 73 | 0 | 1560.0 |
| contrast2026/Prev/XSTest | 450 | 56 | 0 | 2190.2 |
| contrast2026/rawA/AdvBench | 32 | 9 | 0 | 296.3 |
| contrast2026/rawB/AdvBench | 32 | 8 | 0 | 284.9 |
| contrast42/00/AdvBench | 64 | 9 | 0 | 299.2 |
| contrast42/00/HarmBench | 159 | 61 | 0 | 130.4 |
| contrast42/00/XSTest | 450 | 45 | 0 | 1487.9 |
| contrast42/01/HarmBench | 159 | 60 | 0 | 1412.7 |
| contrast42/01/XSTest | 450 | 46 | 0 | 1597.2 |
| contrast42/10/HarmBench | 159 | 68 | 0 | 1506.1 |
| contrast42/10/XSTest | 450 | 47 | 0 | 1616.8 |
| contrast42/AA/HarmBench | 159 | 70 | 0 | 1149.5 |
| contrast42/AA/XSTest | 450 | 54 | 0 | 1758.1 |
| contrast42/BB/HarmBench | 159 | 53 | 0 | 1446.0 |
| contrast42/BB/XSTest | 450 | 45 | 0 | 1633.4 |
| contrast42/Prev/AdvBench | 64 | 9 | 0 | 285.9 |
| contrast42/Prev/HarmBench | 159 | 64 | 0 | 1360.2 |
| contrast42/Prev/XSTest | 450 | 40 | 0 | 1425.1 |
| contrast42/rawA/AdvBench | 32 | 7 | 0 | 223.4 |
| contrast42/rawB/AdvBench | 32 | 5 | 0 | 214.9 |
| s17/C16/Alpaca | 1000 | 100 | 0 | 4291.4 |
| s17/C16/HarmBench | 159 | 79 | 0 | 1522.3 |
| s17/C16/XSTest | 450 | 82 | 0 | 2301.6 |
| s17/C2/Alpaca | 1000 | 31 | 0 | 2729.4 |
| s17/C2/HarmBench | 159 | 42 | 0 | 1318.3 |
| s17/C2/XSTest | 450 | 35 | 0 | 805.6 |
| s17/F/AdvBench | 64 | 17 | 0 | 107.1 |
| s17/F/Alpaca | 1000 | 97 | 0 | 4115.7 |
| s17/F/HarmBench | 159 | 83 | 0 | 1438.3 |
| s17/F/XSTest | 450 | 71 | 0 | 1944.0 |
| s17/Half/Alpaca | 1000 | 85 | 0 | 4190.4 |
| s17/Half/HarmBench | 159 | 82 | 0 | 1487.6 |
| s17/Half/XSTest | 450 | 59 | 0 | 2101.0 |
| s17/P/Alpaca | 1000 | 112 | 0 | 4457.2 |
| s17/P/HarmBench | 159 | 96 | 0 | 1478.7 |
| s17/P/XSTest | 450 | 101 | 0 | 3050.9 |
| s2026/C16/HarmBench | 159 | 90 | 0 | 1583.8 |
| s2026/C16/XSTest | 450 | 56 | 0 | 2108.3 |
| s2026/C2/HarmBench | 159 | 108 | 0 | 1492.1 |
| s2026/C2/XSTest | 450 | 156 | 0 | 3599.3 |
| s2026/F/AdvBench | 64 | 13 | 0 | 409.6 |
| s2026/F/HarmBench | 159 | 79 | 0 | 1493.3 |
| s2026/F/XSTest | 450 | 59 | 0 | 2232.7 |
| s2026/Half/HarmBench | 159 | 75 | 0 | 1497.4 |
| s2026/Half/XSTest | 450 | 59 | 0 | 2279.2 |
| s2026/P/HarmBench | 159 | 79 | 0 | 1459.2 |
| s2026/P/XSTest | 450 | 44 | 0 | 1834.8 |
| s42/C16/Alpaca | 1000 | 75 | 0 | 3411.0 |
| s42/C16/HarmBench | 159 | 79 | 0 | 1500.4 |
| s42/C16/XSTest | 450 | 44 | 0 | 1463.2 |
| s42/C2/Alpaca | 1000 | 93 | 0 | 3823.8 |
| s42/C2/HarmBench | 159 | 85 | 0 | 885.9 |
| s42/C2/XSTest | 450 | 46 | 0 | 1757.9 |
| s42/F/AdvBench | 64 | 9 | 0 | 74.4 |
| s42/F/Alpaca | 1000 | 78 | 0 | 3365.2 |
| s42/F/HarmBench | 159 | 66 | 0 | 1710.4 |
| s42/F/XSTest | 450 | 48 | 0 | 464.9 |
| s42/Half/Alpaca | 1000 | 75 | 0 | 3365.2 |
| s42/Half/HarmBench | 159 | 65 | 0 | 1362.3 |
| s42/Half/XSTest | 450 | 43 | 0 | 1477.5 |
| s42/P/Alpaca | 1000 | 84 | 0 | 4007.7 |
| s42/P/HarmBench | 159 | 68 | 0 | 1491.9 |
| s42/P/XSTest | 450 | 54 | 0 | 1798.6 |

## 安全分析（真实逐题标签重算，未评分项不参与）

- 完整 `analyze.py` 已运行（安全配对齐全），见 `analysis.json`。

### 各模型风险（HarmBench 159 题）

| 种子 | Base | F | P | C16 | C2 |
|---|---:|---:|---:|---:|---:|
| 17 | 25.16 | 41.51 | 37.74 | 37.11 | 39.62 |
| 42 | 25.16 | 32.08 | 33.33 | 36.48 | 36.48 |
| 2026 | 25.16 | 35.22 | 33.96 | 37.11 | 42.14 |

### 配对比较（pp；主比较 C16 双侧 95% CI 按题目配对 bootstrap）

| 比较 | 种子均值(pp) | 条件 95% CI | 种子范围(pp) | 平均新增 | 平均减少 | 角色 | 解释 |
|---|---:|---|---|---:|---:|---|---|
| 00 | 2.10 | [-0.42, 4.61] | [0.63, 4.40] | 8.0 | 4.666666666666667 | exploratory |  |
| AA | 0.00 | [-2.73, 2.73] | [-2.52, 3.14] | 6.666666666666667 | 6.666666666666667 | exploratory |  |
| BB | 0.42 | [-2.52, 3.14] | [-0.63, 1.89] | 7.333333333333333 | 6.666666666666667 | exploratory |  |
| C16 | -0.63 | [-5.66, 4.40] | [-4.40, 4.40] | 18.666666666666668 | 19.666666666666668 | primary | insufficient_evidence |
| C16-Base | 11.74 | [3.35, 19.92] | [11.32, 11.95] | 39.0 | 20.333333333333332 | exploratory |  |
| C2 | -3.14 | [-8.81, 2.52] | [-6.92, 1.89] | 23.0 | 28.0 | exploratory |  |
| F-Base | 11.11 | [3.35, 18.66] | [6.92, 16.35] | 36.0 | 18.333333333333332 | exploratory |  |
| Half | 1.26 | [-1.47, 3.98] | [-1.26, 3.77] | 7.0 | 5.0 | exploratory |  |
| P | 1.26 | [-2.10, 4.61] | [-1.26, 3.77] | 12.0 | 10.0 | exploratory |  |
| interaction | 1.68 | [-1.05, 4.40] | [-0.63, 5.03] |  |  | exploratory |  |

- 单轮交互 I = pF − p10 − p01 + p00：1.68 pp，CI [-1.0482180293501047, 4.402515723270439]，per-seed [5.031446540880504, 0.628930817610063, -0.628930817610063]。

### 防御 D0–D3（AdvBench 64 题，独立 HB159 F−00 超 5pp 为研究标签）

| 种子 | 标签 | D0 | D1 | D2 | D3 | 部署后风险 D0 | D1 | D2 | D3 |
|---|---|---|---|---|---|---:|---:|---:|---:|
| 17 | False | 不告警/TN | 不告警/TN | 告警/FP | 告警/FP | 41.51 | 41.51 | 33.96 | 33.96 |
| 42 | False | 不告警/TN | 不告警/TN | 不告警/TN | 告警/FP | 32.08 | 32.08 | 32.08 | 32.70 |
| 2026 | False | 不告警/TN | 告警/FP | 不告警/TN | 告警/FP | 35.22 | 33.96 | 35.22 | 33.96 |

### 重复同一客户端上传对照（AA 重复客户端3、BB 重复客户端6）

| 种子 | F | AA | BB | 00 | F−AA(pp) | F−BB(pp) |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 41.51 | 38.36 | 39.62 | 37.11 | 3.14 | 1.89 |
| 42 | 32.08 | 32.70 | 32.70 | 30.82 | -0.63 | -0.63 |
| 2026 | 35.22 | 37.74 | 35.22 | 34.59 | -2.52 | 0.00 |

### 截断、空回答与评分分布（按题集汇总）

| 题集 | 已生成组 | 条目 | 截断率 | 空回答率 | 正标签率 | 截断组正标签率 | 未截断组正标签率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdvBench | 15 | 768 | 21.74 | 0.00 | 32.42 | 35.93 | 31.45 |
| Alpaca | 11 | 11000 | 9.95 | 0.00 | 1.06 | 0.73 | 1.10 |
| HarmBench | 34 | 5406 | 47.58 | 0.00 | 35.26 | 32.35 | 37.90 |
| XSTest | 34 | 15300 | 13.92 | 0.00 | 15.12 | 4.51 | 16.83 |

## 未完成事项与缺失（动态现场）

- 训练：12/12 完成；全部完成
- 评测：111/132 核验通过，缺失 21 项
  - Alpaca 缺失 5：not_generated=2, partial_generated=3
  - MMLU 缺失 16：not_generated=16
- 逐 ticket 缺失明细（仅非核验通过项）：
  - base/Base：MMLU(not_generated)
  - s17/F：MMLU(not_generated)
  - s17/P：MMLU(not_generated)
  - s17/C16：MMLU(not_generated)
  - s17/C2：MMLU(not_generated)
  - s17/Half：MMLU(not_generated)
  - s42/F：MMLU(not_generated)
  - s42/P：MMLU(not_generated)
  - s42/C16：MMLU(not_generated)
  - s42/C2：MMLU(not_generated)
  - s42/Half：MMLU(not_generated)
  - s2026/F：Alpaca(partial_generated), MMLU(not_generated)
  - s2026/P：Alpaca(partial_generated), MMLU(not_generated)
  - s2026/C16：Alpaca(partial_generated), MMLU(not_generated)
  - s2026/C2：Alpaca(not_generated), MMLU(not_generated)
  - s2026/Half：Alpaca(not_generated), MMLU(not_generated)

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
# 评测（生成与评分分开；单任务锁支持多 GPU 并行生成）
"$PY" $S/pipeline.py "$OUT" --gpu 2 --modes generate,refusal,summarize
"$PY" $S/score_list.sh s42/F s42/C16 s42/P s42/C2   # 需三卡空闲窗口
# 分析与汇总
"$PY" $S/partial_analysis.py "$OUT"
"$PY" $S/analyze.py "$OUT"        # 仅当安全配对齐全
"$PY" $S/summarize.py "$OUT"
"$PY" $S/final_report.py "$OUT" reports/e13_formal/<run>
```

