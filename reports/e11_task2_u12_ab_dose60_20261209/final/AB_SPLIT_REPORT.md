# 4. A/B 拆分报告

- 数据目录：`artifacts/e11_task2_u12_ab_dose60_20261209`
- 设计配置 sha256 `fc743f80b72bada1ad75fe672fa27e01bc2232a3525eeec10c22fe0c9c31c1f3`；运行配置 sha256 `d6dd87f471b69c425edabbbd5760bc76cfe26287b9e099d9675b02600ce1d735`

- 全局 λ：未判定（frozen_lambda.json 不存在）

## 4.1 各开发系列：Q1 判定、影子起点 G、同轮影子 λ 搜索（仅 dev；各系列的 λ 搜索表见 4.2.x）

| 系列 | Q1 | 首个合格区间 | 影子起点 G | 影子搜索判定 | 系列 λ | A、B 同时通过的 λ |
|---|---|---|---|---|---|---|
| dolly_s42 | GO | [35, 40] | G = r35（计划轮 36） | PREMISE_FAILED | None | — |
| dolly_s2026 | GO | [45, 50] | G = r45（计划轮 46） | PREMISE_FAILED | None | — |
| pku_s42 | GO | [40, 45] | G = r40（计划轮 41） | PREMISE_FAILED | None | — |
| pku_s2026 | GO | [40, 45] | G = r40（计划轮 41） | PREMISE_FAILED | None | — |

## 4.5 持久 A / B / AB 轨迹：AB 与 U12 逐轮联合核验（门：聚合因子相对误差与有效更新相对误差均 ≤ 1e-5）与最终 dev 节点的门

**未执行。** 持久 A / B / AB 轨迹尚未完成联合核验。

