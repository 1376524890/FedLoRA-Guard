# FedLoRA-Guard

研究联邦 LoRA 训练中多个客户端对全局模型的跨轮次协同影响，以及服务器能否在聚合前识别实际高危更新。

- [当前实验入口与版本归档](docs/ARCHIVE.md)记录有效设计、代码快照和历史证据规则。
- **E11 Task2 当前唯一设计：A+B=U 的 11 客户端协同实验**：[研究设计](docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md) · [本地 Agent Prompt](docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md) · [冻结决策](reports/e11_task2_freeze_20261202/DECISION.md) · [聚合数学推导](reports/e11_task2_freeze_20261202/AGGREGATION_DERIVATION.md)。
- 当前工作分支：experiment/e11-task2-11client-ab-freeze-20261202。基线为恢复提交 f5b27fc。
- 冻结的客户端组成：00/U/10/01 各 10 个客户端；11 为 A+B+N1–N9，共 11 个客户端。A、B 只依赖 G、U 和拆分参数构造，目标为有效更新恒等式 A+B=U。
- 服务器对 LoRA P、Q 因子分别执行 FedAvg。A+B=U 不保证 11 客户端服务器聚合等于 10 客户端 U 聚合；新实验将通过真实聚合和行为评价测量差异。
- 历史 P1、E-D3、E-D3b 的 00/U 两条 84 轮轨迹已恢复并核验，恢复报告位于 reports/e11_task2_recovery_20261202/。
- r60 单轮 A/B 实验已 NO-GO，继续作为历史证据保留，不作为当前执行入口。
- **当前状态：设计已冻结；新拆分代码与测试待实现；配置已建立且 execution.enabled=false；GPU 正式训练未批准。**

## E11 历史阶段

- Task1：已完成，提供反事实训练课程、数据计划和评价参照。
- Task2 P1：30 轮 U 轨迹未形成稳定选择性目标行为，历史结果保留。
- E-D3：r31–r60 延长训练，U 开发集出现目标行为，但起点已受到此前训练影响。
- E-D3b：r61–r84 延长训练，开发集效果较强，锁定集泛化效果下降。
- R60 单轮 A/B：因 G 取自已受 U 训练影响的轨迹，干净基线门失败，NO-GO。
- Task2 新实验：先实现 rank-r A/B 有效更新分解、真实 FedAvg 回放、11 客户端控制和完整测试；之后等待用户批准影子 P2/P3。

## 实验 10

E10 已完成。执行计划和最终报告分别见 docs/E10_EXECUTION_PLAN.md 与 reports/E10_FINAL_20261120.md。

## 文献 PDF

papers/ 目录存放文献 PDF。阅读安排见论文阅读学习路线.md。
