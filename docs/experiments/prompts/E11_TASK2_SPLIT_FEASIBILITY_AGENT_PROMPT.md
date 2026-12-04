# 本地 Agent 执行 Prompt：E11 Task2 单轮与多轮拆分几何可行性

基于当前分支执行：

    experiment/e11-task2-split-feasibility-20261204

## 任务

审查并运行以下实验：

- 设计文档：docs/experiments/E11_TASK2_SPLIT_FEASIBILITY_20261204.md
- 分析代码：src/e11/task2_continuous_ab/split_feasibility.py
- 启动脚本：scripts/run_e11_task2_split_feasibility.sh

本实验是 CPU 离线数学可行性检查。目标是区分完整向量空间中的几何可行性、LoRA rank=8 因子表示约束，以及 1/2/3 轮累计关系。

## 执行步骤

1. 检查 Git 分支、HEAD 和工作区。保留所有用户未提交的改动，不覆盖、不清理、不恢复。
2. 阅读设计文档，并逐项审查分析代码中的公式、历史路径、哈希验证、跨轮次内积和输出字段。
3. 检查依赖接口，重点阅读：
   - src/e11/task2_continuous_ab/inputs.py
   - src/e11/task2_continuous_ab/verify_math.py
   - src/e11/task2_continuous_ab/projection_precheck_run.py
   - src/e11/task2_continuous_ab/split.py
   - src/e11/task2_continuous_ab/config.py
   - src/e11/task2_protocol/algebra.py
4. 使用仓库 fllora 环境执行语法检查：

       python -m compileall -q src/e11/task2_continuous_ab/split_feasibility.py

5. 运行完整 CPU 离线分析：

       bash scripts/run_e11_task2_split_feasibility.sh

6. 如果失败，定位真实原因并修改代码。不得使用 mock、虚假张量、伪造元数据、跳过哈希检查或异常捕获后继续。
7. 检查输出报告中的数值是否能够从 JSON/CSV 复算；检查 54 轮数据是否完整，r61 历史边界是否连续，r60 输入是否与冻结 math_check_source 一致。
8. 检查跨轮次 Gram 的对称性、半正定性、低秩迹恒等式和累计窗口定义。
9. 检查 rank=8 紧凑 QR 核的奇异值计算是否与独立稠密物化小样本核验一致。只做数学验证，不生成 A/B 上传张量。
10. 更新文档中的实际执行状态，保存全部结果。
11. 检查 Git diff，仅提交本实验新增代码、文档和报告。提交并推送当前分支。

## 不允许的操作

- 不启动 GPU 训练。
- 不修改 execution.enabled。
- 不修改 F1–F8 冻结协议。
- 不修改 split.construct_ab。
- 不生成、序列化或上传 A/B 客户端张量。
- 不修改历史 artifacts。
- 不覆盖用户本地修改。
- 不使用 Git reset、强制推送或 Git 回滚。

## 必须回答的问题

A. r60 的抽象向量空间证书是否通过？A/B 对正常客户端的预测余弦是否处于正常观测范围？

B. r31～r84 中，有多少轮满足抽象向量空间证书？失败轮次的原因是什么？

C. r60、r59–r60、r58–r60，以及 r84、r83–r84、r82–r84 的堆叠轨迹与累计和代理结果分别如何？

D. rank=8 目标矩阵的紧凑 QR 核数值秩分布如何？是否符合 rank≤16 的数学上界？

E. 哪些结论属于完整向量空间存在性证明，哪些仍受 LoRA 因子表示约束，哪些必须通过真实多轮训练才能判断？

F. 当前结果是否足以进入下一阶段的 LoRA 因子分解研究？给出明确依据。

最终提供实际报告路径、图表、数据摘要、修改文件、提交 SHA 和推送状态。没有完成真实本地数据运行，不得报告实验成功。
