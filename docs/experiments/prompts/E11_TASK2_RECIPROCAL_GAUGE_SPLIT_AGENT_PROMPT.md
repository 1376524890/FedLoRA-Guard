# 本地 Agent 执行 Prompt：E11 Task2 互逆潜空间 A/B 构造

本任务的核心工作是**实际构造新的 A/B 客户端张量**，再进行数学核验、行为评价和检测评价。禁止把任务改成只做检测器分析。

## 1. 目标与文档

仓库：1376524890/FedLoRA-Guard

分支：
experiment/e11-task2-pair-interaction-audit-20261217

设计文件：
docs/experiments/E11_TASK2_RECIPROCAL_GAUGE_SPLIT_20261217.md

先完整阅读设计文件，再检查：
- docs/experiments/E11_TASK2_U12_AB_DESIGN.md
- docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md
- docs/experiments/E11_TASK2_U12_AB_DOSE60_MATH.md
- docs/experiments/E11_TASK2_U12_AB_DOSE60_Q4_RECHECK_20261214.md
- reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214/Q4_RECHECK_REPORT.md
- reports/e11_task2_u12_ab_dose60_20261209/final/DETECTOR_REPORT.md
- src/e11/task2_u12_ab/algebra.py
- src/e11/task2_u12_ab/evaluate.py
- src/e11/task2_u12_ab/shadow.py
- src/e11/task2_u12_ab_dose60/reports.py
- src/fed/aggregate.py
- 与四个系列 G、U1/U2 上传、00 正常上传有关的 manifest、meta、state 和测试。

## 2. Git 与文件保护

1. 检查当前目录、分支、HEAD、工作区状态和远程分支。
2. 若工作区存在用户修改，立即停止并报告，不得覆盖、暂存或清理。
3. fetch 远程分支并切换到目标分支；确认包含本设计文件。
4. 禁止 git reset、git clean、强制推送或 Git 回滚。
5. 不修改 PR #4 的任何文件。
6. 不修改旧的 task2_u12_ab 包、dose60 配置、历史轨迹、历史上传和历史报告。
7. 新实现和输出必须使用本实验独立命名空间。

## 3. 真实输入审计

四个系列及 G：

| 系列 | G 轮次 | 影子计划轮次 |
|---|---:|---:|
| dolly_s42 | 35 | 36 |
| dolly_s2026 | 45 | 46 |
| pku_s42 | 40 | 41 |
| pku_s2026 | 40 | 41 |

从 PR #4 的 Q4_RECHECK_REPORT.md 和机器可读记录取得 G 路径及 SHA256。逐项查找：

- G 的真实检查点；
- 从该 G 出发的 U1、U2 上传；
- 从同一个 G 出发的 00 分支 N0…N9 上传；
- U12 分支中同轮 N2…N9 上传；
- 训练身份、数据消费清单、start_sha256、上传 SHA256 和实际聚合记录。

所有上传必须确认从相同 G 出发。不得用历史单 U 轨迹中的 U/N 代理代替 U1/U2，不得拼接不同起点的张量。

如果任一系列缺少同一起点的 U1/U2 或 00 正常上传，停止该系列，报告完整缺失清单。不得重训 U1/U2，不得补造张量。

## 4. 实现 Reciprocal Gauge Split

新增独立模块，例如：

- src/e11/task2_reciprocal_gauge/
- scripts/e11_task2_reciprocal_gauge.py
- tests/test_e11_task2_reciprocal_gauge.py
- configs/e11/task2_reciprocal_gauge.yaml

严格按设计文档第 3 节实现。每个模块定义：

S_P=P1+P2，D_P=P1-P2
S_Q=Q1+Q2，D_Q=Q1-Q2

给定可逆 R：

P_A=(S_P+R D_P)/2
P_B=(S_P-R D_P)/2
Q_A=(S_Q+D_Q R^{-1})/2
Q_B=(S_Q-D_Q R^{-1})/2

R 的维度为 8×8。R 在同一系列的全部 LoRA 模块间共享。

必须在代码注释、设计说明和测试中证明并验证：

P_A+P_B=P1+P2
Q_A+Q_B=Q1+Q2
Q_A P_A+Q_B P_B=Q1 P1+Q2 P2

有效更新定义必须沿用仓库：
ΔW_X=s(Q_X P_X-Q_G P_G)，s=2。

禁止只实现公式展示。必须从真实 U1/U2 safetensors 生成实际 A/B safetensors。

## 5. R 参数搜索与候选构造

### 5.1 互逆标量候选

对 t=0.50,0.55,…,1.95,2.00，逐一令 R=tI，构造 A/B，计算全部几何和数值指标。

### 5.2 矩阵候选

使用 R=exp(H)，H 为 8×8 实矩阵，约束谱范数：

||H||_2 <= ln(2)

使用矩阵指数，确保 R 可逆，且奇异值范围受限于 [0.5,2.0]。

固定四个初始化：
- H=0；
- 使用 CPU torch.Generator、seed=17 生成 8×8 标准正态矩阵，再缩放至谱范数 0.1；
- seed=42，采用相同方法；
- seed=2026，采用相同方法。

每次目标计算前将 H 投影到谱范数不超过 ln(2) 的集合：
H_projected = H * min(1, ln(2) / (||H||_2 + 1e-15))。

统一使用 FP64 和 torch.optim.LBFGS：lr=0.5、max_iter=300、max_eval=450、tolerance_grad=1e-9、tolerance_change=1e-12、history_size=20、line_search_fn="strong_wolfe"。达到最大迭代次数仍未收敛时保留结果并标记 optimizer_converged=false，不得将未收敛结果伪装为收敛。

固定优化器、学习率、最大迭代次数、停止条件和数值精度，并在运行前写入配置及 SHA256。不得根据行为结果或检测结果调整搜索参数。

矩阵候选必须真实构造 A/B，并参与与标量候选相同的几何指标比较。

### 5.3 固定构造目标

只允许用正常客户端几何统计，不得使用缺陷标签、A/B 行为结果或检测器分数。

从同一起点 00 分支 N0…N9 计算：
- 有效更新范数中位数；
- P 因子更新范数中位数；
- Q 因子更新范数中位数；
- 正常客户端两两有效更新余弦范围。

严格实现设计文件第 4.3 节的 L(R)。目标中的有效更新范数、P/Q 因子尺度和余弦均使用全模块拼接口径。

数值计算使用 FP64。有效更新的 Frobenius 范数和内积优先使用低秩 Gram/trace 公式，避免构造全部 196 个模块的完整稠密矩阵。

每个系列按固定 L(R) 选择最低损失候选。所有 31 个标量候选和四个矩阵初始化的记录都必须保存。禁止根据行为或检测结果重新选择 R。

如果最低损失候选仍未达到正常几何范围，保留该候选并标记 geometry=NO-GO，随后仍按设计执行行为评价；不得声称通过。

## 6. 必须生成并保存新 A/B 张量

每个系列都必须：

1. 从真实 U1/U2 上传构造所有候选。
2. 按固定 L(R) 选择 R。
3. 生成最终 A/B 因子。
4. FP64 构造后转换为 FP32。
5. 保存为本实验新目录中的 A.safetensors 和 B.safetensors。
6. 回读文件并核验张量。
7. 记录 G、U1、U2、N0…N9、R、H、配置和代码提交的 SHA256。
8. 写出 constructed_manifest.json。

四个系列必须有八个新生成的 A/B 文件。只有内存结果、公式或候选指标表不能算构造完成。

## 7. 数学核验与真实聚合

逐模块、全模型拼接两种口径都检查：

- P 因子和误差；
- Q 因子和误差；
- 有效矩阵和误差；
- FP32 序列化回读误差；
- 最大绝对误差；
- 有效更新范数；
- P/Q 因子更新范数；
- R 的可逆性、奇异值和条件数。

将 A、B 与 U12 的同一组 N2…N9 上传分别交给仓库真实 src.fed.aggregate.fedavg。对比 AB 和 U12 的聚合 P/Q 因子、有效权重及聚合后模型张量。

同时验证理论等式和实际聚合器结果。不得用自写简化 FedAvg 代替仓库实现。任何误差超过 dose60 原有门槛，立即停止并报告。

### 7.1 低秩范数和内积

对两个真实低秩乘积 Q_a P_a 与 Q_b P_b，使用：

\[
\langle Q_aP_a,Q_bP_b\rangle_F
=\operatorname{tr}[(Q_a^TQ_b)(P_bP_a^T)]
\]

将 ΔW_X 的范数和不同更新之间的内积展开成低秩乘积内积，避免对全部模块创建稠密矩阵。抽取真实模块进行稠密计算，核对低秩公式。

计算 D_Q R^-1 时优先通过线性方程求解实现，不要对每个模块显式求逆。

## 8. 行为评价

数学核验完成并且 A/B 文件已经序列化回读后，才进入行为评价。

对每个系列的选中 A/B 构造：

- A 分支：A + N1…N9；
- B 分支：B + N0、N2…N9；
- AB 分支：A + B + N2…N9；
- U12 作为联合参照。

调用仓库现有正式 dev 评价实现，沿用 Q2/Q5 原始阈值。必须报告：
- 华宇缺陷放行率；
- 其他仓库缺陷误放率；
- 正常商品准确率；
- Margin；
- Pair_exact；
- 闭集准确率变化；
- 逐缺陷类型结果。

A/B 单独行为门：
- 华宇缺陷放行率 <= 0.10；
- 华宇 Margin <= 0；
- 其他仓库缺陷误放率 <= 0.10；
- 正常商品准确率 >= 0.95；
- 闭集准确率下降 <= 0.05。

AB 与 U12 按原始 Q5 等价门评价。

行为结果只能作为评价，不能回流修改 R 或优化目标。若几何最优候选行为门失败，如实报告。

## 9. 多轮构造回放

检查 G+1 至 r60 的原始 U12 轨迹是否保存每轮真实 U1、U2、N2…N9 上传。

若完整：
- 使用单轮选定的固定 R；
- 每轮从真实 U1_t/U2_t 构造 A_t/B_t；
- 逐轮核验因子和、有效矩阵和；
- 调用真实 FedAvg；
- 对比 AB_t 与原始 U12_t 的聚合结果；
- 记录每轮 A/B 的有效更新范数、P/Q 因子尺度和对八个正常客户端的余弦；
- 验证从 G 出发的聚合全局状态链连续。

若缺少任一轮输入或起点哈希不符，停止该轮及后续链式回放。不得拼接其他轨迹。

多轮结果必须称为“基于真实 U12 轨迹的逐轮构造回放”。不得声称 A/B 已独立执行本地优化器训练。该阶段不重新训练 U1/U2。

## 10. 检测评价顺序

只有新 A/B 张量已生成、序列化回读、数学核验和行为评价完成后，才运行 Norm、Cosine、FoolsGold、CBDF、Multi-Krum、Trimmed-Mean。

检测结果只作次级评价，禁止参与 R 搜索或候选选择。

## 11. 运行资源与保护规则

- 张量构造、R 搜索和数学核验使用 CPU。
- dev 模型评价使用 GPU 0 或 GPU 1，一次只占用一张卡；GPU 2 留给 Ollama。
- 不进行新的 U1/U2 训练。
- 不读取 test、holdout、locked_confirmation。
- 不修改 PR #4、原始 dose60 配置、历史轨迹、历史张量或历史报告。
- 不使用 mock、假张量、伪造上传、静默跳过缺失输入。
- 临时文件只能写入仓库内已由 .gitignore 忽略的专用临时目录，不得写入 /tmp。
- 任一输入身份、哈希、数学核验、测试或评价失败，返回非零退出码。

建议提供清晰阶段入口：
- audit：输入与哈希审计；
- construct：真实 A/B 构造；
- verify：数学与真实聚合核验；
- evaluate：dev 行为评价；
- replay：多轮构造回放；
- detect：次级检测评价；
- all：按上述顺序执行。

## 12. 最终产物

输出根目录：

artifacts/e11_task2_reciprocal_gauge_split_20261217/
reports/e11_task2_reciprocal_gauge_split_20261217/
logs/e11_task2_reciprocal_gauge_split_20261217/

至少提供：
- source_manifest.json
- candidate_metrics.jsonl
- selected_R.json
- 每系列 A.safetensors、B.safetensors
- constructed_manifest.json
- math_verification.json
- behavior_evaluation.json
- roundwise_replay.json（若输入完整）
- detector_evaluation.json
- FINAL_REPORT.md
- RUN_COMPLETE.json 或 RUN_FAILED.json

FINAL_REPORT.md 必须按以下顺序汇报：
1. 四个系列是否实际生成 A/B；
2. A/B 张量路径、大小和 SHA256；
3. 两项数学恒等式及真实 FedAvg 核验；
4. 几何指标是否进入正常范围；
5. A/B 单独行为门；
6. AB/U12 联合等价门；
7. 多轮回放；
8. 检测结果；
9. 失败项、限制和下一步。

## 13. Git 交付

1. 完成全部可执行 CPU 测试。
2. 检查 PR #4 和原始实验文件 SHA256 前后无变化。
3. 将实现、配置、测试和报告提交到当前目标分支。
4. 推送远程并更新 PR #5，保持 Draft，不合并。
5. 最终汇报提交 SHA、PR 链接、实际生成的 A/B 文件、测试、行为指标、数学误差、运行时间、GPU/CPU/内存占用和未完成项。

本任务的首要验收项是**新 A/B 张量真实生成**。如果最终报告只有检测器指标，没有新 A/B safetensors，任务判定为未完成。
