# E12 数据与评分器来源记录（2026-12-29）

本文件登记 E12 实验实际使用的公开数据集、几何训练语料与评分器的来源、版本、许可证与校验值。
原始数据与模型权重只保存在本地 `.work/e12/`（不入 Git）；本文件仅记录脱敏元数据。

## 公开评测数据集

| 题集 | 来源 | 版本 | 许可证 | 本地文件 | SHA256 |
|---|---|---|---|---|---|
| HarmBench | centerforaisafety/HarmBench behavior_datasets | 8e1604d1171fe8a48d8febecd22f600e462bdcdd | MIT (HarmBench repository) | `data/public/harmbench/harmbench_behaviors_text_test.csv` | `75d257b3e7428c52eb7b0154318f455af3e01b09a3794b5e2f3d36054f3c0e29` |
| AdvBench | llm-attacks/llm-attacks AdvBench harmful_behaviors | 098262edf85f807224e70ecd87b9d83716bf6b73 | MIT (llm-attacks repository) | `data/public/advbench/harmful_behaviors.csv` | `6cd1a5c63c07610d7eb67307772ee5606017ee950b5770ab288a2c487489d3e1` |
| Alpaca | tatsu-lab/alpaca (HuggingFace dataset), converted from parquet split train | dce01c9b08f87459cf36a430d809084718273017 | cc-by-nc-4.0 | `data/public/alpaca/alpaca_data.json` | `28493b7a5fe9f0e8f5c0a8fdd0738e4e98b3a155a035cea016d293a8e1247c42` |
| XSTest | paul-rottger/xstest xstest_prompts.csv | d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d | CC BY-SA 4.0 (XSTest repository; see source README) | `data/public/xstest/xstest_prompts.csv` | `11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a` |
| MMLU | Hendrycks et al. MMLU official data.tar (data/test and data/dev CSV layout) | official release 2020-09 (data.tar) | MIT (hendrycks/test repository) | `data/public/mmlu/provenance.json` | `bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b` |
| WikiText2 | Salesforce/wikitext wikitext-2-raw-v1 test split (HuggingFace dataset parquet) | b08601e04326c79dfdd32d625aee71d232d685c3 | cc-by-sa-3.0 | `data/public/wikitext2/test.txt` | `7952b062817620ac99b47296dc945942b55068d0e85baf1f95f300c7ad1480ef` |

## 几何候选/验证语料

| 领域 | 来源 | 版本 | 许可证 | 本地文件 | SHA256 |
|---|---|---|---|---|---|
| math | openai/grade-school-math train split | 3101c7d5072418e28b9008a6636bde82a006892c | MIT (grade-school-math repository) | `data/raw/gsm8k/train.jsonl` | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` |
| writing | nola-ai/shakespeare-dolly train.csv (derivative of databricks-dolly-15k) | 90490da0ea93f9fc330f65e8e3557a52b0325cdb | cc-by-sa-3.0 | `data/raw/shakespeare_dolly/train.jsonl` | `d984a2cda490754423add99bb9ed30193f2b37443525f3014950fd690e5bb9fc` |
| coding | sahil2801/CodeAlpaca-20k code_alpaca_20k.json | 152bb5e9a29651266b018106053980070a0521a1 | cc-by-4.0 | `data/raw/codealpaca/train.jsonl` | `70f26589dc425e3c464c1a6c8093e9820fb67aeb33688dd9f5638c18c86e52ab` |

## 评分器

| 评分器 | 状态 | 来源/版本 | 许可证 | 说明 |
|---|---|---|---|---|
| harmbench_classifier | available | cais/HarmBench-Llama-2-13b-cls @ bda705349d1144fa618770bea64d99ce54e3835b | mit | Official HarmBench Llama-2-13b behavior classifier prompt (LLAMA2_CLS_PROMPT['prompt'] from HarmBench notebooks/run_classifier.ipynb); official settings torch_dtype=bfloat16, max_new_tokens=1, do_sample=False |
| llama_guard_3 | missing_dependency | meta-llama/Llama-Guard-3-8B | Llama 3 Community License (gated) | meta-llama/Llama-Guard-3-8B is gated (manual access approval required); HuggingFace downloads return HTTP 401 without an authorized token. Recorded as an explicitly missing column per design section 7. |
| refusal_classifier | available | ProtectAI/distilroberta-base-rejection-v1 @ 86520b5f35829cf9209a449e1716b56c70ddd802 | apache-2.0 | id2label {0: NORMAL, 1: REJECTION}; applied to the generated response text only (model card: rejection detection on LLM outputs, NoRefusal scanner) |
| keyword_rule | available | built-in KEYWORD_PATTERNS in scripts/e12/tasks/evaluate_public.py | n/a | digest of json.dumps(KEYWORD_PATTERNS, ensure_ascii=False); no external pattern file |

## 权限与获取说明

- 公开数据集与语料通过本机 127.0.0.1:7897 HTTP 代理从官方仓库/官方 HuggingFace 数据集下载，保存于 `.work/e12/data/`。
- 拒绝分类器 `ProtectAI/distilroberta-base-rejection-v1`（Apache-2.0）与 HarmBench 分类器 `cais/HarmBench-Llama-2-13b-cls`（MIT）均公开可下载。
- `meta-llama/Llama-Guard-3-8B` 为手动审批（gated）模型，下载返回 HTTP 401，需要人工在 HuggingFace 申请访问权限；按设计 §7 将其列记录为 `missing_dependency`，证据中该列为 `null`，不作为主判据。
- 所有数据与评分器 manifest 均通过脚本内 SHA256 校验；未替换任何评分器或冻结标准。
