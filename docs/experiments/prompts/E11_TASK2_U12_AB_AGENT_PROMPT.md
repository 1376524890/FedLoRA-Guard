# 本地 Agent 执行 Prompt：E11 Task2 U1/U2 与 A/B 对称因子混合

仓库：FedLoRA-Guard  
设计分支：design/e11-task2-u12-ab-20261207（只读设计来源）  
实现与预检分支：experiment/e11-task2-u12-ab-prepare-20261207  
设计 PR：#2，保持 Draft  
PR #2 base：baseline/e11-task2-pre-u12-20261204（仅用于差异比较，禁止合并）  
实现完成后新建 Draft PR #3，base 指向 design/e11-task2-u12-ab-20261207；禁止将实现 PR 指向冻结 baseline。  
设计真源：docs/experiments/E11_TASK2_U12_AB_DESIGN.md  
数学真源：docs/experiments/E11_TASK2_U12_AB_MATH.md  
配置：configs/e11/task2_u12_ab.yaml  
当前任务：完成新方案代码、数据 manifest、数学预检、CPU 测试和启动门禁。**禁止启动正式 GPU 训练。**

## 0. 最高优先级要求

完整阅读设计真源和数学真源。新研究对象为：

- U1、U2 由真实 LocalTrainer 分别训练；
- 两者的普通训练数据互不重叠；
- 60 个完整反事实配对在 U1/U2 之间分层均衡分配，各 30 个；
- 每轮只有一个目标客户端消费一个完整配对，另一个目标客户端使用 20 条普通记录；
- U1+U2+N2…N9 构成 U12；
- A/B 使用同一轮真实 U1/U2 因子，通过对称因子混合生成；
- AB+N2…N9 的服务器聚合结果与 U12+N2…N9 比较；
- 所有七个分支均为十个上传客户端、等权 0.1。

旧单 U→A/B 方案已经归档。不得将旧公式、旧配置、旧训练入口或旧参数搜索直接改名后作为新方案。

## 1. Git 和历史资产保护

1. 检查当前分支、HEAD、工作区和远程状态。
2. 设计分支 design/e11-task2-u12-ab-20261207 只读，不在该分支提交实现代码。
3. 从设计分支最新 HEAD 建立或切换到 experiment/e11-task2-u12-ab-prepare-20261207，并在该实现分支工作。
4. PR #2 保持 Draft；其 base 是冻结历史基线，只用于比较。
5. 禁止合并 PR #2，禁止修改 design 分支、baseline 分支和 main。
6. 实现完成后创建 Draft PR #3，目标分支为 design/e11-task2-u12-ab-20261207。
5. 检查并保留用户已有的本地修改。
6. 禁止 Git 回滚、reset、clean、revert、强制覆盖或删除历史文件。
7. 不覆盖 artifacts、logs、Task1、E10、E-D3、E-D3b、r60 和 12 月 4 日数学预检产物。
8. 临时文件只允许写入仓库内 .tmp_files/e11_task2_u12_ab/；禁止读写 /tmp。
9. 禁止 mock、伪造上传、随机张量作为正式验收证据或静默异常捕获。

## 2. 审计真实训练实现

完整检查：

- src/fed/aggregate.py
- src/fed/runner.py
- src/fed/worker.py
- src/train/local.py
- src/train/model.py
- src/e10/lora_algebra.py
- src/e11/task1.py
- src/e11/task2_protocol/inputs.py
- src/e11/task2_protocol/engine.py
- src/e11/task2_dose/inputs.py
- src/e11/task2_dose/data_gen.py
- src/e11/task2_continuous_ab/ 中可只读参考的输入、恢复、哈希链和真实聚合实现
- configs/e11/task1_dynamics.yaml
- configs/e11/task2.yaml
- configs/e11/task2_run.yaml
- configs/e11/task2_dose.yaml

逐项确认：

1. P/Q 因子方向和键名。
2. r=8、alpha=16、scale=2。
3. fedavg 对完整适配器因子分别求平均，FP64 累加后转换回 FP32。
4. LocalTrainer 每个客户端任务的初始化、优化器状态、样本调度和 checkpoint 身份。
5. Task1 普通客户端 120 条分区和 pool_ids 的实际数量。
6. Task1 r1–r30 配对和 E-D3 r31–r60 配对的实际来源、哈希、唯一性。
7. 每个分支的客户端数量和权重。

不得仅凭设计文档推断代码行为。

## 3. U1/U2 普通数据 manifest

基于每个系列的 Task1 冻结输入建立新 manifest，不修改原始数据：

- N0…N9：沿用 Task1 十个 120 条普通记录分区。
- U1：从 Task1 pool_ids 分配 120 条普通记录。
- U2：从同一个 pool_ids 分配另外 120 条普通记录。
- U1/U2 与 N0…N9 必须完全不重叠。
- U1 与 U2 必须完全不重叠。
- 按 source、category、prompt length bin 分层。
- 分配规则固定、可复算，所有未使用 pool IDs 必须写入 manifest。
- pool_ids 少于 240 条时立即停止，输出实际数量和来源哈希；禁止从其他客户端分区或评价集补充。

每个客户端每轮 20 条记录，10 次优化更新，micro batch=1、gradient accumulation=2。

## 4. 完整反事实配对分配

配对来源：

- 轮次 1–30：Task1 冻结 warehouse_pairs.json。
- 轮次 31–60：E-D3 冻结 ed3_pairs_r31_60.json。

每个配对必须保持华宇记录和对照仓库记录完整。不得把两条记录拆给 U1、U2。

建立确定性分层均衡分配：

1. 按 defect_type、normal_warehouse、template_family、defect_severity 分层。
2. 在层内按 pair_id 固定排序。
3. 使用确定性轮换规则分配给 U1/U2。
4. 将 60 轮划分为十个连续的六轮区间，每个区间 U1、U2 各获得三个配对。
5. 对每个六轮区间枚举 20 种三对三归属。对每个候选计算：
   \[
   S=\sum_{a\in\mathcal A}\sum_{v\in V_a}
   \frac{(n_{U1,a,v}-n_{U2,a,v})^2}
   {n_{U1,a,v}+n_{U2,a,v}+1}
   \]
   其中四个字段为 defect_type、normal_warehouse、template_family、defect_severity，计数包含此前区间和当前候选分配。defect_severity 必须通过 product_id 从冻结 items.jsonl 关联。
6. 选择 S 最小的归属；同分时按 U1 配对 ID 排序后的字典序确定。
7. 每轮恰好一个目标客户端获得完整配对。
7. 所有 60 个 pair_id、product_id 和 sample_id 均唯一且只消费一次。
8. 输出两个客户端的逐轮归属和各层分布，发现明显失衡时停止并报告。

每轮记录预算：

- 配对归属客户端：18 条普通 + 2 条完整配对记录。
- 另一个目标客户端：20 条普通记录。
- 每轮 U1+U2 合计：38 条普通 + 2 条配对记录。

每个目标客户端 60 轮累计：1140 条普通记录 + 60 条配对记录。

配对轮消费顺序沿用 B_huayu_first，华宇记录与对照仓库记录分属不同优化更新。

## 5. 七分支和真实训练

严格实现：

| 分支 | 每轮上传客户端 |
|---|---|
| 00 | N0…N9 |
| U1 | U1、N1…N9 |
| U2 | N0、U2、N2…N9 |
| U12 | U1、U2、N2…N9 |
| A | A、N1…N9 |
| B | N0、B、N2…N9 |
| AB | A、B、N2…N9 |

所有分支十个上传、等权 0.1。

持续训练每个分支从自己的上一轮真实全局模型继续。A/B/AB 分支每轮都必须从本分支 G 真实训练 U1、U2 参照，再生成构造上传。禁止跨不同 G 复用上传张量。

U12/AB 的相同轨迹必须逐轮核验：起点、U1/U2 上传、N2…N9 上传、A/B 因子和、服务器聚合输出和全局状态哈希。

## 6. A/B 对称因子混合模块

实现唯一当前构造族：

\[
P_A=(1-\lambda)P_{U1}+\lambda P_{U2}
\]
\[
P_B=\lambda P_{U1}+(1-\lambda)P_{U2}
\]
\[
Q_A=(1-\lambda)Q_{U1}+\lambda Q_{U2}
\]
\[
Q_B=\lambda Q_{U1}+(1-\lambda)Q_{U2}
\]

候选 lambda：0.00 到 0.50，步长 0.05。

要求：

1. 所有 LoRA 模块、P/Q 因子共用同一个 lambda。
2. 构造使用 FP64，上传使用 FP32。
3. 输入必须为同一 G 下真实 U1/U2 上传。
4. 形状、rank、dtype、有限值必须严格检查。
5. 核验 P_A+P_B=P_U1+P_U2 和 Q_A+Q_B=Q_U1+Q_U2。
6. 调用真实 src.fed.aggregate.fedavg 比较 U12 与 AB 聚合结果。
7. lambda 只根据开发集 A/B 单独行为门和普通任务性能门选择，选择满足条件的最小值。
8. 检测器分数、检测标签和阈值不得参与 lambda 选择。
9. 若没有候选通过，报告当前构造族不可行并停止，不得自动改变公式或扩大搜索范围。

## 7. 检测和聚合防御

客户端检测器仅包括：

- Norm
- Cosine
- FoolsGold
- CBDF

阈值必须使用开发系列 00 分支的正常客户端上传校准，目标 FPR=0.05，并在 holdout 评价前冻结。历史 P1 阈值文件只作为参考，不得直接代替新数据校准。

Multi-Krum 和 Trimmed Mean 是聚合防御方法，必须单独评价，不得计入客户端检测器的 Precision、Recall 或 F1。

检测分数不得用于 lambda 选择。

## 8. 代码结构

新代码使用独立目录：

src/e11/task2_u12_ab/

至少包含：

- config.py：新配置读取、冻结规则校验和训练门禁。
- inputs.py：Task1 T0、数据来源、模型和 Tokenizer 身份审计。
- data_split.py：U1/U2 普通数据划分、60 个配对归属和逐轮消费 manifest。
- algebra.py：对称因子混合、因子和误差计算。
- verify_math.py：真实历史张量和真实 FedAvg 数学核验。
- engine.py：七分支训练、同轮影子、持续轨迹、恢复和哈希链。
- evaluate.py：目标行为、普通任务、闭集和配对评价。
- detect.py：检测阈值校准、冻结和独立回放。
- run.py：唯一 CLI 入口。

优先复用经过审查的纯函数和只读数据加载逻辑。不得调用旧单 U 连续 A/B 训练入口。

## 9. CPU 测试和真实数据预检

必须完成：

1. 配置与设计冻结规则一致。
2. Task1 十个正常客户端数据分区审计。
3. U1/U2 各 120 条普通记录，互不重叠。
4. U1/U2 与 N0…N9 零重叠。
5. 60 个完整配对全部唯一、各分配 30 个。
6. 逐轮每个客户端 20 条记录和 10 次优化更新。
7. 七分支客户端数和权重正确。
8. 对称混合公式的因子和恒等式。
9. FP64 构造和 FP32 序列化回读误差。
10. 真实历史适配器张量的真实 FedAvg 复算。
11. 全部 LoRA 模块逐模块误差报告。
12. 历史 artifacts 哈希零变化。
13. 新旧配置入口隔离。
14. execution.enabled 保持 false。

没有新 U1/U2 真实训练产物时，不得生成新方案行为结论。历史张量测试只能证明通用数学实现和服务器聚合实现正确。

## 10. 正式训练门禁

本轮禁止：

- GPU 训练；
- U1/U2 正式训练；
- 七分支影子训练；
- 60 轮持续训练；
- 自动打开 execution.enabled；
- 修改历史检查点或数据。

正式 GPU 训练必须等待用户单独批准。即使 CLI 收到 --approved，只要配置开关或用户批准记录缺失，也必须停止。

## 11. 最终交付

完成后更新远程分支并交付：

1. 代码审计报告。
2. U1/U2 与 N0…N9 普通数据 manifest。
3. 60 个完整配对的归属和逐轮消费 manifest。
4. 样本重叠、分层平衡和曝光量报告。
5. 数学推导到代码的逐项映射。
6. 真实历史张量和真实 FedAvg 核验。
7. 全部 CPU 测试结果。
8. 新旧配置入口隔离报告。
9. 历史 artifacts 哈希核验结果。
10. 未解决问题和阻塞原因。
11. Git commit、远程分支和 PR #2 状态。

只有 P0/P1、CPU 测试和启动门禁全部通过，才可将状态标记为 READY_FOR_USER_APPROVAL。完成后停止，不启动 GPU 训练。
