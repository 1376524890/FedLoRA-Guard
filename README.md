# FedLoRA-Guard

研究联邦 LoRA 训练中恶意客户端及群体对全局模型的跨轮次影响，以及服务器能否在聚合前识别实际高危更新。

- [当前实验入口与版本归档](docs/ARCHIVE.md)记录研究设计、代码快照及新实验的证据使用规则。
- **E11 Task2 当前工作：基于 E-D3 r60 的 A/B 同轮拆分实验**：[研究设计](docs/experiments/E11_TASK2_R60_AB_SPLIT.md) · [配置](configs/e11/task2_r60_ab.yaml) · [本地 Agent Prompt](docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md)。
- 当前活跃分支：experiment/e11-task2-r60-ab-20261201。当前只登记设计和执行任务，GPU 训练开关关闭。
- E-D3 r60 的 U 客户端上传来源为 traj_U_ed3/round_060/uploads/U.safetensors；global_060.safetensors 是 U 与九个正常客户端聚合后的全局模型。
- E-D3b r61–84 及其逐样本、模板族分析保留为历史研究证据，不再作为当前 Task2 训练入口。
- 旧 Task2 P1/V2/V3 方案和执行说明已停止；历史代码、配置、结果保留用于追溯，不能作为当前 r60 A/B 实验的执行入口。
- 当前工程入口为 [src/cli.py](src/cli.py)，生效配置位于 [configs/](configs/)，工程记录位于 [reports/](reports/)。

## E11 实验状态

- **Task1（已完成）**：隔离训练下反事实微调目标可实现，并提供任务数据、训练顺序和评价参照。
- **Task2 P1（已停止）**：旧十客户端 30 轮 U 轨迹未达到强行为门，停止原因和机制分析保留在 reports/e11_task2_protocol/ 与 reports/e11_task2_mechanism/。
- **E-D2 / E-D3（已完成）**：剂量实验中，E-D3 U 在 r60 开发集达到强行为门；锁定确认集华宇放行率 95.7%，普通仓库误放为 0，正常品准确率 90.6%。
- **E-D3b（已完成）**：r61–84 延长训练、锁定集差异分析和模板族特征分析已归档。73 条放行转暂缓样本全部来自 f9 模板族；该结果作为持续训练的历史证据。
- **当前 Task2 下一步**：固定 E-D3 r60 的真实 U 上传，建立同一起点 00/U/10/01/11 五分支单轮对照，验证 A/B 数学拆分、单支弱效应、联合恢复和聚合前检测。设计与执行要求见当前 Task2 研究设计。

## 实验 10

E10 已全部完成（P0–P10，2026-11-20）：V4 场景（Qwen3-1.7B，r=8）下 ε-分裂协同攻击攻陷因子 FedAvg（90/90 轮）但被 Multi-Krum/Trimmed-Mean 行为层防御；Cosine 全检出（误报 0.4%），FoolsGold 冷启动全盲；新增 E_ij 组合特征检测。[执行计划](docs/E10_EXECUTION_PLAN.md) · [最终报告](reports/E10_FINAL_20261120.md)

## 文献 PDF

papers/ 目录存放文献 PDF。阅读安排见 论文阅读学习路线.md。
