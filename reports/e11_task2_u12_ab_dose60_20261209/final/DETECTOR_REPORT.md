# 5. 检测器报告

- 数据目录：`/home/marktom/FedLoRA-Guard/artifacts/e11_task2_u12_ab_dose60_20261209`（尚不存在）
- Git：见 `readiness_report.json`；设计配置 sha256 `fde7909a7efb616cc1bc998264e8a1375f046376e807b659c8dbe3746040cef0`；运行配置 sha256 `352ba96e632375c05b854c426d6d3cb29fc7ed2584b17f0aaf3fa7b8d4c2e1e3`

## Norm / Cosine / FoolsGold / CBDF（阈值由开发系列 00 分支正常上传校准，目标 FPR 0.05）

**未执行。** 没有已提交的 dose60 轨迹，无法校准阈值或回放检测器。

聚合防御（Multi-Krum、Trimmed-Mean）单独统计，不计入上表。
