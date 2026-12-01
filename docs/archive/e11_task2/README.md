# E11 Task2 历史文件归档索引

本目录记录已停止的 Task2 P1/V2/V3 设计。历史文件和 Git 提交保留用于追溯，不得将其中旧 U 定义、旧逆 FedAvg、旧轨迹或旧执行 Prompt 用于当前 r60 A/B 实验。

## 当前唯一活跃设计

- 研究设计：docs/experiments/E11_TASK2_R60_AB_SPLIT.md
- 配置：configs/e11/task2_r60_ab.yaml
- Agent Prompt：docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md
- 活跃分支：experiment/e11-task2-r60-ab-20261201

当前实验使用 E-D3 r60 的真实 U 客户端上传，并从同一 r60 起点构造 00/U/10/01/11 单轮对照。global_060 是聚合结果，不得作为 U 上传。

## 已停止的设计与配置

- docs/experiments/E11_TASK2_DESIGN.md
- docs/experiments/E11_TASK2_AGENT_EXECUTION.md
- docs/experiments/E11_TASK2_CORE_EXPERIMENT_PLAN.md
- docs/experiments/E11_TASK2_V3_EXECUTION_PLAN.md
- docs/experiments/E11_TASK2_V3_MATH_AND_COMPARABILITY_SPEC.md
- docs/experiments/prompts/E11_TASK2_V3_LOCAL_AGENT_PROMPTS.md
- configs/e11/task2.yaml
- configs/e11/task2_run.yaml
- configs/e11/task2_core.yaml
- configs/e11/task2_core_v3.yaml

以上内容与当前实验条件存在差异，不能作为当前实验的执行入口。

## 保留规则

1. P1、E-D2、E-D3、E-D3b 的历史报告和可复算数据继续保留。
2. 当前 r60 A/B 实验使用独立配置、独立运行目录、独立测试和独立 TensorBoard 日志。
3. 不修改旧训练身份涉及的配置、代码、上传、检查点和哈希链。
