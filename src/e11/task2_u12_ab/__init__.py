"""E11 Task2：双目标客户端 U1/U2 常规训练 → U12 联合参照 → A/B 对称因子混合（设计 2026-12-07）。

设计真源：docs/experiments/E11_TASK2_U12_AB_DESIGN.md；数学真源：E11_TASK2_U12_AB_MATH.md。
配置：configs/e11/task2_u12_ab.yaml（冻结协议，设计分支所有）+ configs/e11/task2_u12_ab_run.yaml
（实现与运行设置，不得覆盖协议值）。

模块：config / inputs / data_split / algebra / verify_math / engine / shadow / evaluate / detect / run。

隔离规则：本包不调用任何历史训练入口（task2_continuous_ab / task2_r60_ab / task2_dose / task2_protocol
的 run 与引擎），只读复用已审查的纯函数与数据加载逻辑；服务器聚合一律调用仓库真实
``src.fed.aggregate.fedavg``。
"""
