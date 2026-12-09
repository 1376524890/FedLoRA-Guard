# E11 Task2 U1/U2 60+60 配对曝光：实现与预检 Prompt

仓库：\`1376524890/FedLoRA-Guard\`

**唯一工作分支：** \`experiment/e11-task2-u12-ab-dose60-20261209\`

**分支起点：** \`059024160bcafdc51062e083aaeb4ee68758fe77\`

**新设计配置：** \`configs/e11/task2_u12_ab_dose60.yaml\`

**新运行配置：** \`configs/e11/task2_u12_ab_dose60_run.yaml\`

**新设计文档：** \`docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md\`

**当前准备状态：** \`reports/e11_task2_u12_ab_dose60_20261209/READINESS_STATUS.md\`

## 0. 分支与历史隔离

1. 检查当前分支、HEAD、工作区和远程状态。
2. 只允许在 \`experiment/e11-task2-u12-ab-dose60-20261209\` 工作。
3. 不得修改旧分支 \`experiment/e11-task2-u12-ab-prepare-20261207\`、设计分支、main 或 baseline。
4. 不得合并或改写 PR #2、PR #3。
5. 不得使用 git reset、git clean、强制覆盖、回滚历史提交或丢弃用户本地修改。
6. 旧 30/30 实验的所有文件只读保护。
7. 新实验所有文件和产物必须使用 dose60 专用路径。
8. 不得读取旧 U12 r60、E-D3、E-D3b 的训练结果作为新实验训练输入、起点或行为参照。
9. 允许只读复用 Task1 T0、Tokenizer、模型、N0…N9 普通分区和经审查的训练实现。U1/U2 普通数据必须用新 split seed 重新划分。
10. 新训练必须从对应系列 Task1 T0 开始。

## 1. 数据源审计：先执行，失败即停止

新数据路径：

- \`data/experiment_inputs/e11_task2_u12_ab_dose60/items.jsonl\`
- \`data/experiment_inputs/e11_task2_u12_ab_dose60/pairs_120.json\`

需要 120 个全新唯一缺陷商品，构造 120 个完整配对。每个配对两条记录，共 240 个唯一 sample_id。

历史候选池审计已经显示：E-D3 候选 54 个，其中 E-D3 使用 30 个，E-D3b 使用剩余 24 个，剩余数量为 0。Task1 30 个原始配对商品也属于历史训练商品。

因此：

1. 不得复用 Task1、E-D3、E-D3b 的任何配对商品。
2. 不得复制旧 prompt 后更改 sample_id。
3. 不得把同一 product_id 分配给 U1 和 U2。
4. 不得通过伪造商品、缺陷属性或仓库记录补足 120 个。
5. 新目录没有足够商品时，输出每种 defect_type 的候选数和缺口，标记 BLOCKED_NEW_PAIR_SOURCE，停止后续工作。
6. 数据源必须有可追溯的 source_dataset_id、items.jsonl SHA256、renderer SHA256 和配对文件 SHA256。
7. 目标分布：D01–D10 每类 12 个；城东/北港各 60 个；模板族和严重程度尽量均衡。无法满足时报告真实分布，不得悄悄放宽。

按 schema \`reports/e11_task2_u12_ab_dose60_20261209/PAIR_SOURCE_SCHEMA.json\` 核验字段。

两条配对提示必须来自同一商品事实，除仓库名称外内容一致。答案必须由冻结仓库策略确定：华宇缺陷记录放行，对照仓库记录暂缓。每个 pair_id/product_id/sample_id 全局唯一。

## 2. 新配置入口

当前 \`src/e11/task2_u12_ab/config.py\` 和 \`run.py\` 仍指向旧 30/30 配置。需要增加明确的 dose60 配置入口，不能通过修改旧配置内容来切换。

要求：

1. 新入口默认加载 \`task2_u12_ab_dose60.yaml\` 和 \`task2_u12_ab_dose60_run.yaml\`。
2. 新配置有独立 run_id、training_run_hash、manifest root、artifact root、log root 和 tmp root。
3. 配置校验明确要求 total_pairs=120、pairs_per_target_client=60、每轮 U1/U2 各有一个 pair。
4. 旧配置仍可被历史分支使用；本分支的默认 CLI 不得静默回退旧配置。
5. 任何新配置路径不存在、pair source 缺失、SHA256 不符时立即停止。
6. 两个 GPU 训练开关保持 false；不得生成 scope=formal 批准记录。

## 3. 数据划分与逐轮消费实现

改造新分支的数据模块，使每个六轮区间包含 12 个配对，U1/U2 各获得 6 个。

每个区间枚举 \`C(12,6)=924\` 种分配。使用 Fraction 精确计算累计分层差异：

\[
S=\sum_{a\in\mathcal A}\sum_{v\in V_a}
\frac{(n_{U1,a,v}-n_{U2,a,v})^2}
{n_{U1,a,v}+n_{U2,a,v}+1}
\]

分层字段：defect_type、normal_warehouse、template_family、defect_severity。选择 S 最小的分配，同分按 U1 pair_id 排序后的字典序确定。每个客户端每个窗口有 6 个配对，固定 SHA256 排序后依次安排到六轮。

**每一轮必须同时为 U1 和 U2 生成配对消费计划。**

每个目标客户端每轮：

- 18 条普通记录；
- 1 条华宇缺陷记录；
- 1 条对照仓库记录；
- 总计 20 条；
- 两条配对记录分属第 1、2 次优化更新；
- 本地优化更新 10 次。

60 轮累计每客户端 1080 条普通记录 +120 条反事实记录。所有配对记录只消费一次。

普通池每个客户端 120 条，使用新的 split seed \`e11-u12-dose60-ordinary-split-v1\`。U1/U2 普通池彼此隔离，并与 N0…N9 零重叠。

## 4. Stage 1 编排必须改变

首个试验系列：\`dolly_s42\`。

从 T0 独立训练以下四条完整 60 轮轨迹：

1. 00
2. U1
3. U2
4. U12

**不得继续沿用旧 Stage 1 的“00+U12 未通过 Q1 就停止 U1/U2”行为。**

新规则：

- U1 和 U2 必须完成 60 轮，以获得单客户端剂量 60 的真实结果。
- Q1 连续双节点门只控制后续 G、shadow、A、B、AB。
- Q1 失败时，完整保留 00/U1/U2/U12 四条轨迹和报告；只停止 shadow/A/B 阶段。
- 禁止用旧 U12 r60 作为 G。
- 禁止将旧 Stage 1 检查点复制到新目录。

先完成 dolly_s42 pilot。用户审阅 pilot 结果后，再运行其余三个开发系列。holdout 仅在全局参数冻结后评价。

## 5. 训练与数据身份

所有新轨迹必须绑定：

- 新 design config SHA256；
- 新 run config SHA256；
- 新 pair source SHA256；
- 新 pair assignment manifest SHA256；
- 新 ordinary split manifest SHA256；
- 新 consumption manifest SHA256；
- Task1 T0 SHA256；
- 模型、Tokenizer、训练器和核心训练文件哈希；
- 当前 Git commit；
- 随机种子和系列名称。

每个上传必须记录实际消费 sample_id、20 条记录的顺序、start_sha256、上传 SHA256、state_digest、average_loss、elapsed_seconds 和 optimizer_steps=10。

恢复时必须重新核验全部输入和训练身份。禁止跨旧 run 恢复或复用上传。

## 6. 七分支和数学定义

保留 00/U1/U2/U12/A/B/AB 七分支、十客户端等权 FedAvg、相同八个正常客户端匹配关系和原对称因子混合公式。

A/B 构造只允许读取同轮同起点真实 U1/U2 上传和冻结 lambda。Q1 不通过时不得运行 A/B。

真实服务器聚合必须逐张量复算，并同时检查 P/Q 因子误差与有效更新误差。检测分数不得参与 lambda 选择。

## 7. 评价规则

保持原有 dev 门、正常任务性能门、闭集门、Pair_exact 门和 Q1 连续双节点要求。

补充：

- U1/U2 各自的华宇放行率、Margin、其他仓误放率和正常准确率；
- U1/U2 的更新范数、因子方向、有效 LoRA 更新方向；
- U12 与 U1/U2 单独轨迹的差异；
- 训练损失按配对轮次与普通记录类型分层；
- 每轮逐样本 Margin 和预测变化；
- full dev 与 144 条 probe 分开报告。

probe 不能替代完整 dev。test/locked 不得参与任何选择。

## 8. 验收

1. P0：120 个新配对全量隔离审计。
2. P0：U1/U2 普通数据和 N0…N9 分区审计。
3. P0：每轮两个目标客户端均各有一个配对，60 轮无遗漏、无重复。
4. P1：真实数据张量、配对消费顺序和训练计划核验。
5. P1：真实 FedAvg 和 A/B 因子恒等式复算。
6. CPU 全量测试。
7. 训练身份、断点恢复、并行锁、哈希链和写保护测试。
8. 独立目录 GPU 冒烟，覆盖 00/U1/U2/U12 的实际任务计划。
9. 旧 30/30 分支、旧 PR #3、旧检查点、旧 manifest 和旧报告 SHA256 零变化。
10. execution.enabled=false、allow_gpu_training=false。

没有真实 120 配对源时，P0 必须失败并报告缺口。不得使用 mock、假数据、旧数据复制或只为通过测试的替代实现。

## 9. 最终交付

- 新数据源审计报告；
- 120 配对数据 manifest；
- U1/U2 60/60 分配 manifest；
- 六轮窗口分配报告；
- 六个系列的逐轮消费 manifest；
- 新训练代码和配置入口；
- 数学定义到代码映射；
- CPU/P0/P1/GPU 冒烟报告；
- 新旧实验隔离报告；
- 更新后的 READINESS_STATUS.md；
- Git commit 和远程分支状态。

本任务只完成实现和预检。不得启动正式 GPU 训练，不得打开训练开关。