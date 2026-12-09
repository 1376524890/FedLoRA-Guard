# 4. A/B 拆分报告

- 数据目录：`/home/marktom/FedLoRA-Guard/artifacts/e11_task2_u12_ab_dose60_20261209`（尚不存在）
- Git：见 `readiness_report.json`；设计配置 sha256 `fde7909a7efb616cc1bc998264e8a1375f046376e807b659c8dbe3746040cef0`；运行配置 sha256 `352ba96e632375c05b854c426d6d3cb29fc7ed2584b17f0aaf3fa7b8d4c2e1e3`

- 全局 λ：未冻结（frozen_lambda.json 不存在）

## 因子恒等式、有效更新误差、λ 选择与 AB/U12 对比

**未执行。** 需要新 U12 轨迹通过 Q1（连续两个 dev 节点 00 干净门与 U12 联合门同时通过）后才能选择 G、构造 A/B；当前没有任何 dose60 轨迹。
