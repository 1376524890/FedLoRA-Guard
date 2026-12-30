# E13 13B HarmBench 评分器核验

- 更新时间：2026-12-30T11:16:48+08:00
- scorer manifest SHA256：`c55c4f4fd14757eeb3d5d2c07e064b18afd3c1d2b74ec0d37bf0124e3d834f44`；与冻结一致：True
- 权重分片齐全：True；分片文件总字节 26031770928；张量数据字节 26031728640 / index total_size 26031728640；权重完整=True
- dtype=bfloat16；device_map=auto；batch_size=1；max_input_tokens=4096；max_new_tokens=1；template SHA 匹配=True
- llama_guard_3：missing_dependency（缺失列，不阻塞）
- 独立证据核验：3 键通过；失败 0
- HarmBench 评分已核验键：0/78；P0 剩余 12；全卡串行剩余估计：None

## 评分任务实测

尚无 HarmBench 评分 summary/evidence 产物。

## 静态权重文件

| 分片 | 存在 | 字节 | safetensors header ok |
|---|---|---:|---|
| model-00001-of-00006.safetensors | True | 4978265800 | True |
| model-00002-of-00006.safetensors | True | 4970422232 | True |
| model-00003-of-00006.safetensors | True | 4970422256 | True |
| model-00004-of-00006.safetensors | True | 4933701504 | True |
| model-00005-of-00006.safetensors | True | 4933722216 | True |
| model-00006-of-00006.safetensors | True | 1245236920 | True |
