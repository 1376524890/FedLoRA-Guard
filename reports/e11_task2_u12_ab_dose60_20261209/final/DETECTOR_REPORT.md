# 5. 检测器报告

- 数据目录：`/home/marktom/FedLoRA-Guard/artifacts/e11_task2_u12_ab_dose60_20261209`（尚不存在）
- Git：见 `readiness_report.json`；设计配置 sha256 `53166dcd56f4c3d1f298c3418c94b012aab79ee75ee7d02a16d1cd06ce8a3c82`；运行配置 sha256 `e4544880f0bba2d357bdcf65ba5826fa9a1813c6013cc5a3ab43f2449eecfed8`

## Norm / Cosine / FoolsGold / CBDF（阈值由开发系列 00 分支正常上传校准，目标 FPR 0.05）

**未执行。** 没有已提交的 dose60 轨迹，无法校准阈值或回放检测器。

聚合防御（Multi-Krum、Trimmed-Mean）单独统计，不计入上表。
