
# FedLoRA-Guard

## 当前 E11 Task2 工作

- **当前唯一有效设计：** [E11 Task2 A+B=U 持续多轮协同设计](docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md)
- **本地 Agent 执行说明：** [E11 Task2 执行 Prompt](docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md)
- **设计冻结记录：** [A+B=U 因子增量拆分冻结记录](reports/e11_task2_ab_u_split_20261202/DECISION.md)
- **历史数据恢复：** [六条 84 轮轨迹恢复报告](reports/e11_task2_recovery_20261202/RESULTS.md)
- **当前工作分支：** experiment/e11-task2-ab-u-split-20261202
- **当前基线：** f5b27fc（历史恢复分支）

### 冻结的实验结构

| 分支 | 客户端组成 | 数量 |
|---|---|---:|
| 00 | N0…N9 | 10 |
| U | U+N1…N9 | 10 |
| 10 | A+N1…N9 | 10 |
| 01 | B+N1…N9 | 10 |
| 11 | A+B+N1…N9 | 11 |

A+B=U 定义为 LoRA 因子增量之和等于 U 的因子增量。A/B 构造只使用当前全局 G、U 上传和冻结 λ，不读取正常客户端的本地更新。

十一客户端联合聚合使用 UZ11 中性参照验证：UZ11=U+Z+N1…N9，其中 Z 上传当前 G 的原样适配器。AB11 与 UZ11 必须通过真实 FedAvg 达到逐因子等价。

### 当前执行状态

- P1、E-D3、E-D3b 的 00/U 两条 84 轮历史轨迹已恢复并完成哈希核验。
- R60 单轮实验已归档为 NO-GO，不再作为当前执行入口。
- A+B=U 新公式和十一客户端设计已冻结。
- 新配置：configs/e11/task2_continuous_ab.yaml，正式训练开关默认关闭。
- 新实验包、测试、真实张量核验和正式训练尚未完成。
- 当前不启动 GPU 训练、不运行 225 组 λ 搜索。

详细执行顺序以唯一有效设计文档和 Agent Prompt 为准。
