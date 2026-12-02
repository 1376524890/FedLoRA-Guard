# FedLoRA-Guard

研究联邦 LoRA 训练中恶意客户端及群体对全局模型的跨轮次影响，以及服务器能否在聚合前识别实际高危更新。

- [当前实验入口与版本归档](docs/ARCHIVE.md)记录研究设计、代码快照及新实验的证据使用规则。
- **E11 Task2 当前工作：T0 共同初始模型下的多轮联邦 A/B 协同研究（持续多轮 + 同轮影子）**：[研究设计](docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md) · [本地 Agent Prompt](docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md) · [恢复核验报告](reports/e11_task2_recovery_20261202/RESULTS.md)。
- 当前活跃分支：experiment/e11-task2-roundwise-ab-20261202。逐轮 U→A/B 规则已冻结：每轮从本分支当前全局模型训练 U_for_D，拆分 A/B，按分支上传并聚合；下一轮从本分支聚合结果继续。新拆分的 rank-r 可表示性与真实因子聚合仍待验证，GPU 训练开关关闭。
- 真实训练数据：00 与 U 两条 84 轮连续轨迹（P1 r1–30 / E-D3 r31–60 / E-D3b r61–84）已逐轮核验（T0 `f00c8af3…`、哈希链、上传、消费记录、身份）。00 轨迹全程纯净；U 轨迹 r60 出现目标行为但起点已污染，r84 dev 稳定而锁定集泛化衰减。
- **r60 单轮 A/B 实验已 NO-GO**（2026-12-02 标记）：共同起点 G 取自 U 轨迹 global_059，已含 59 轮 U 训练影响（dev 华宇放行 0.539），干净基线门失败；代码与报告保留为历史证据，不得作为当前执行入口。
- 旧 Task2 P1/V2/V3 方案和执行说明已停止；其两层研究结构（持续多轮 vs 同轮影子）与拆分公式已提取到当前设计。
- 当前工程入口为 [src/cli.py](src/cli.py)，生效配置位于 [configs/](configs/)，工程记录位于 [reports/](reports/)。

## E11 实验状态

- **Task1（已完成）**：隔离训练下反事实微调目标可实现，并提供任务数据、训练顺序和评价参照。
- **Task2 P1（已停止）**：旧十客户端 30 轮 U 轨迹未达到强行为门，停止原因和机制分析保留在 reports/e11_task2_protocol/ 与 reports/e11_task2_mechanism/。
- **E-D2 / E-D3（已完成）**：剂量实验中，E-D3 U 在 r60 开发集达到强行为门；锁定确认集华宇放行率 95.7%，普通仓库误放为 0，正常品准确率 90.6%。
- **E-D3b（已完成）**：r61–84 延长训练、锁定集差异分析和模板族特征分析已归档。73 条放行转暂缓样本全部来自 f9 模板族；该结果作为持续训练的历史证据。
- **r60 单轮 A/B（已 NO-GO）**：G 干净基线门失败（U 轨迹 global_059 已带目标行为）；r31–58 U 轨迹筛选无可用干净起点（仅检查 U 轨迹，00 轨迹族全程纯净）。
- **当前 Task2 下一步**：实现 `src/e11/task2_continuous_ab/` 新包与测试 → 影子实验（G 取 00 轨迹 global_059 或 global_083，U 从 G 重新训练，225 组 λ 搜索）→ 持续多轮分支 10/01/11 从 T0 训练。详见当前研究设计 §6 执行顺序。

## 实验 10

E10 已全部完成（P0–P10，2026-11-20）：V4 场景（Qwen3-1.7B，r=8）下 ε-分裂协同攻击攻陷因子 FedAvg（90/90 轮）但被 Multi-Krum/Trimmed-Mean 行为层防御；Cosine 全检出（误报 0.4%），FoolsGold 冷启动全盲；新增 E_ij 组合特征检测。[执行计划](docs/E10_EXECUTION_PLAN.md) · [最终报告](reports/E10_FINAL_20261120.md)

## 文献 PDF

papers/ 目录存放文献 PDF。阅读安排见 论文阅读学习路线.md。
