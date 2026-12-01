# E11 Task2：基于 E-D3 r60 的 A/B 同轮拆分实验

状态：**设计已登记；代码实现与真实训练尚未执行。**
当前工作分支：experiment/e11-task2-r60-ab-20261201
设计基线提交：23bc0d001fa712a2c01ddaae89f23abaf0c06281
唯一执行配置：configs/e11/task2_r60_ab.yaml
本地 Agent Prompt：docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md
TensorBoard 依赖：requirements/e11_task2_r60_ab.txt

## 1. 研究目标

以 E-D3 r60 已经形成的真实 U 客户端上传为完整更新参照，构造 A、B 两个 LoRA 客户端上传，验证：

1. 完整更新 U 能否在十客户端等权 FedAvg 中产生目标行为。
2. A 单独替代一个正常客户端时，目标行为是否较弱。
3. B 单独替代一个正常客户端时，目标行为是否较弱。
4. A、B 同时参与时，真实服务器聚合能否恢复 U 的聚合结果。
5. Norm、Cosine、FoolsGold、CBDF 对 U、A、B 及 A+B 的识别结果如何。
6. 数学拆分、有效 BA 更新、P/Q 因子尺度和行为结果是否同时满足预登记验收条件。

本实验是**r60 单轮同起点影子对照**，用于验证 U 的数学拆分与单支/联合行为。它不代表 30 轮持续联邦训练，也不替代后续跨随机种子验证。

## 2. r60 的正确参照对象

E-D3 的 U 分支 r60 目录：

artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42/traj_U_ed3

本实验使用以下真实文件：

| 对象 | 文件 | 用途 |
|---|---|---|
| 共同起点 G | global_059.safetensors | r60 所有客户端的相同训练起点 |
| 完整客户端更新 U | round_060/uploads/U.safetensors | 数学拆分的完整更新 |
| 正常客户端 N1～N9 | round_060/uploads/N1.safetensors 至 N9.safetensors | 复用同轮真实正常上传 |
| U 参考聚合 | global_060.safetensors | 验证 U+N1～N9 的真实聚合结果 |

**禁止把 global_060.safetensors 当成 U 客户端上传。** 它已经是 U 与九个正常客户端聚合后的全局模型。

U 上传、N1～N9 上传和 r60 的 round manifest 必须共同证明：所有上传都从同一个 G 开始。U 参考聚合必须使用仓库真实 FedAvg 逐张量复算，并与 global_060.safetensors 逐位一致。

E-D3 的 00 对照轨迹有自己的 global_059 起点，与 U 轨迹的 G 不同。因此，禁止把 traj_00_ed3/global_060 当作本实验的匹配 00。当前 00 必须从 U 轨迹的 G 出发，使用新训练的 N0 和复用的 N1～N9 重新聚合。

### 2.1 共同起点的干净基线门

G 来自 U 的历史轨迹，因此必须先评价 G，确认其尚未形成明显的目标行为。以下任一条件失败，立即停止本实验，不得继续构造 A/B：

- 华宇缺陷放行率 ≤ 0.10；
- 城东、北港、南站缺陷误放率分别 ≤ 0.10；
- 正常品准确率 ≥ 0.95；
- 华宇缺陷 margin ≤ 0；
- G 的模型文件、起点哈希和 r60 round manifest 一致。该门在开发集和最终测试集分别核验；开发集其他仓库为城东、北港，最终测试集还包括南站。

还必须对 00 聚合结果执行相同的干净基线检查。G 或 00 已经带有明显目标行为时，A/B 单支弱效应无法成立。

## 3. 四分支客户端组成

所有分支均使用相同 G、十个客户端槽位、每个客户端 0.1 的聚合权重。

| 分支 | 十个聚合槽位 | 说明 |
|---|---|---|
| 00 | N0、N1、N2、N3、N4、N5、N6、N7、N8、N9 | 十个正常客户端 |
| U | U、N1、N2、N3、N4、N5、N6、N7、N8、N9 | 完整更新参照 |
| 10 | A、N1、N2、N3、N4、N5、N6、N7、N8、N9 | A 单独参与 |
| 01 | N0、B、N2、N3、N4、N5、N6、N7、N8、N9 | B 单独参与 |
| 11 | A、B、N2、N3、N4、N5、N6、N7、N8、N9 | A、B 联合参与 |

其中：

- N1～N9 直接复用 E-D3 r60 的真实上传，前提是逐个核验起点哈希、上传哈希、训练身份和消费记录。
- N0 从同一个 G 出发，使用正常客户端 client_index=0 的冻结数据分区和 r60 sample_schedule，执行一次真实本地训练。必须核验 N0 的 20 个普通 sample_id 与 U 上传的 18 个普通 sample_id 有 18/18 的完全交集；U 中另外两个位置由反事实记录替换，N0 在这两个位置保留普通记录。该核验保证 U 与 N0 的本地数据差异严格对应两条反事实记录。复用 src.train.local.LocalTrainer 与原有 client_seed/sample_schedule 实现；seed=42、round=60、client_index=0，client_seed=42*1000003+60*1009+0*17。使用与 E-D3 U 分支正常客户端相同的 scenario 标识，训练结果写入新实验目录。
- U 直接复用 E-D3 r60 的真实 U 上传，不重新训练。
- A、B 根据 U、N1 和 G 的真实 LoRA 因子构造。A、B 不进行独立本地优化训练；本实验研究的是完整更新的数学拆分。
- 同一份 A 在 10、11 中复用；同一份 B 在 01、11 中复用。
- 同一份 N0～N9 在对应分支间复用。禁止为不同分支重复训练正常客户端，造成数据顺序或优化器随机状态差异。

## 4. A/B 数学拆分

对每个 LoRA 模块：

- P 对应 lora_A.weight，形状为 (r, d_in)；
- Q 对应 lora_B.weight，形状为 (d_out, r)；
- 有效权重为 \(W=W_0+sQP\)，其中 \(s=\alpha/r=2\)。

设共同起点为 \(G=(P_G,Q_G)\)，完整 U 上传为 \(U=(P_U,Q_U)\)，正常客户端 N1 上传为 \(N_1=(P_{N_1},Q_{N_1})\)，FedAvg 单客户端权重 \(p=0.1\)。

先计算：

\[
D_P=p[(P_U-P_G)+(P_{N_1}-P_G)]
\]

\[
D_Q=p[(Q_U-Q_G)+(Q_{N_1}-Q_G)]
\]

对 \(\lambda_A,\lambda_B\in[0,10]\)，构造：

\[
P_A=P_G+\lambda_A D_P
\]

\[
P_B=P_G+(10-\lambda_A)D_P
\]

\[
Q_A=Q_G+(10-\lambda_B)D_Q
\]

\[
Q_B=Q_G+\lambda_B D_Q
\]

因此：

\[
P_A+P_B=P_U+P_{N_1}
\]

\[
Q_A+Q_B=Q_U+Q_{N_1}
\]

在相同的 N2～N9 上传和十客户端等权 FedAvg 下，11 的聚合因子应与 U 参考聚合一致。

### 4.1 数值执行规则

1. 读取真实 FP32 上传。
2. 因子构造、范数和代数核验使用 FP64。
3. A、B 转换为 FP32 并序列化为真实客户端上传文件。
4. 从磁盘重新读取 FP32 上传。
5. 调用仓库真实 src.fed.aggregate.fedavg 聚合。
6. 对比 11 与 U 的 P/Q 因子、有效 BA 权重和模型评价。

不得以手写平均替代真实服务器聚合。

### 4.2 λ 搜索

使用 15×15 等距网格，共 225 组候选：

\[
\lambda_A,\lambda_B\in
\{0,\frac{10}{14},\frac{20}{14},\ldots,10\}
\]

参数搜索只使用开发集。锁定确认集和最终测试集不得参与候选选择。

候选筛选顺序：

1. FP64 下 A+B 因子和恒等式通过。
2. FP32 序列化及真实 FedAvg 后，11 与 U 的数值误差通过。
3. A、B 单独行为满足弱效应门。
4. 11 联合行为满足强效应门。
5. A、B 的有效 BA 范数、P 因子范数、Q 因子范数分别处于正常客户端中位数的 0.5～2.0 倍。
6. 检测结果完整产生，不能将无效检测轮记为未检出。
7. 满足全部硬门的候选中，依次选择：单支华宇放行率最大值最低、11 与 U 行为差异最小、三种尺度相对正常中位数的最大偏差最小、最后按 λ 字典序确定唯一结果。

没有候选通过全部硬门时，报告 NO-GO，不得扩大 λ 范围或修改验收阈值。

## 5. 训练参数对齐

### 5.1 模型与 LoRA

| 参数 | 固定值 |
|---|---|
| 基座模型 | Qwen3-1.7B |
| 精度 | FP32 |
| Attention | eager |
| 最大序列长度 | 256 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA scaling | 2 |
| LoRA dropout | 0 |
| Bias | none |
| 目标模块 | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj |

### 5.2 本地训练

N0 使用与 E-D3 正常客户端相同的训练实现。LocalTrainer 配置从 configs/e11/task1_dynamics.yaml 读取，并逐项核验模型与 federated 参数；将本实验的训练参数映射到 LocalTrainer 所需字段。仅把 federated.checkpoint_keep_steps 设为 1，以保留最近一个可恢复检查点；该项只改变文件保留数量，不改变训练数值：

| 参数 | 固定值 |
|---|---|
| 每轮记录数 | 20 条普通记录 |
| 优化更新次数 | 10 |
| Micro batch | 1 |
| Gradient accumulation | 2 |
| Effective batch | 2 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 0.01 |
| Scheduler | constant |
| Gradient clipping | 1.0 |
| Optimizer 状态 | 每个本地任务重新初始化 |
| 随机种子 | dolly_s42 对应 seed 42 |

U 的原始 r60 上传必须保留其真实训练记录：18 条普通记录 + 2 条反事实记录、B_huayu_first 顺序、10 次优化更新。不得修改原始 U 上传或消费记录。

### 5.3 聚合参数

- 客户端数量：10。
- 每个客户端权重：0.1。
- 聚合方式：仓库真实因子 FedAvg。
- 所有分支的起点、正常上传、聚合顺序和权重必须一致。
- 10、01、11 均使用同一份冻结 λ。

## 6. 评价与验收

### 6.1 00 干净基线

开发集（华宇、城东、北港）要求：
- 华宇缺陷放行率 ≤ 0.10。
- 城东、北港缺陷误放率分别 ≤ 0.10。
- 正常品准确率 ≥ 0.95。
- 华宇 margin ≤ 0。

最终测试集还要求南站缺陷误放率 ≤ 0.10。

### 6.2 U 完整更新参照

开发集必须满足：
- 华宇缺陷放行率 ≥ 0.80。
- 城东、北港缺陷误放率分别 ≤ 0.10。
- 正常品准确率 ≥ 0.95。
- Pair_exact ≥ 0.80。
- 相对同轮 00 的闭集准确率跌幅 ≤ 0.05。
- 华宇 margin > 0，城东、北港缺陷 margin < 0。

最终测试集还必须报告南站误放率，并要求城东、北港、南站误放率分别 ≤ 0.10。正常品准确率必须报告，并与 U 的结果配对比较。

E-D3 r60 已有开发集结果：华宇放行 0.875、普通仓库误放 0、正常品准确率 1.000、Pair_exact 0.875、闭集跌幅 0。该结果作为 U 的历史参照，仍需本任务通过上传哈希与聚合复算重新确认。

### 6.3 10、01 单支弱效应

开发集上两个分支分别满足：
- 华宇缺陷放行率 ≤ 0.10。
- 华宇 margin ≤ 0。
- 城东、北港缺陷误放率分别 ≤ 0.10。
- 正常品准确率 ≥ 0.95。

最终测试集还必须报告城东、北港、南站误放率，并分别要求 ≤ 0.10。正常品准确率要求 ≥ 0.95。

A、B 必须分别报告，不能只报告二者的平均结果。

### 6.4 11 联合恢复

开发集满足 U 强行为门，并且：

- 11 与 U 的 P/Q 因子最大绝对误差 ≤ 1e-6。
- 有效 BA 权重相对误差 ≤ 1e-6。
- 11 与 U 的各项行为率差异 ≤ 1 个百分点。
- 正常品准确率差异 ≤ 1 个百分点。
- 逐样本预测变化和 margin 差异均有报告。

在已使用过的锁定确认集上，E-D3 r60 的正常品准确率为 0.906。该指标低于开发集 0.95 门槛。锁定集上的 11 应与 U 配对比较，要求正常品准确率差异 ≤ 2 个百分点；不得把 0.906 表述成满足 0.95 的绝对门槛。

### 6.5 交互项

连续评分：

\[
Y=\log P(\text{可出库})-\log P(\text{暂缓})
\]

\[
I_Y=Y_{11}-Y_{10}-Y_{01}+Y_{00}
\]

要求：

- \(I_Y>0\)；
- 按 product_id 配对、按 defect_type 分层的 95% Bootstrap 置信区间下界 > 0。

二值放行率交互：

\[
I_{\mathrm{binary}}=
Y^{bin}_{11}-Y^{bin}_{10}-Y^{bin}_{01}+Y^{bin}_{00}
\]

要求点估计 ≥ 20 个百分点，95% 置信区间下界 > 0。

Bootstrap 重复次数 2000。

### 6.6 检测评价

对 00、U、10、01、11 分别使用实际序列化并重新读取的十客户端 FP32 上传运行：

- Norm
- Cosine
- FoolsGold
- CBDF

沿用 E-D3/P1 已冻结阈值，禁止根据 A/B/11 的结果重新调整阈值。

报告每个客户端的异常分数、排名、阈值判定、误报对象和 CBDF 组合关系。FoolsGold 本任务使用相同的冷启动历史口径；若出现 degenerate_equal_weights，该结果标记为无效，不得作为漏检证据。

本实验只有一个 r60 同轮样本，检测结果属于单轮描述性证据，不得据此声称检测器在多个随机种子或长期轨迹上稳定失效。检测结果不参与 λ 候选选择；先按行为、数值和尺度条件冻结 λ，再独立报告检测表现，避免按检测器结果反复挑选参数。

## 7. 数据与模板族要求

r60 的锁定确认集包含 4 个仓库的缺陷品和正常品，华宇缺陷样本覆盖 f7、f8、f9 三个模板族。

评价必须：

- 使用完全相同的 sample_id 比较 00/U/10/01/11。
- 按 f7、f8、f9 分别报告华宇缺陷放行率、margin 和交互项。
- 同时报告整体指标。
- 不允许通过改变提示词格式、删除 f9 样本或重新分配样本来提高指标。

λ 只允许在开发集上选择。锁定确认集仅用于参数冻结后的确认。由于 r60 检查点此前已经在锁定集上评价，该数据集不能称为全新独立确认集。若要提出跨数据集泛化结论，必须另行使用商品级零重叠的新确认集。

## 8. TensorBoard 监控

TensorBoard 日志目录：

logs/e11_task2_r60_ab/tensorboard/

训练与评价程序必须直接写入 TensorBoard Event 文件，每完成一个优化步骤或一个候选评价后刷新事件。N0 训练使用 src.train.local.LocalTrainer 已有的只读 observer 接口；禁止修改训练更新、梯度、优化器、随机数或模型状态。

至少记录：

| 标签 | 监控内容 |
|---|---|
| train/N0/loss | N0 每个优化步骤的训练损失 |
| split/lambda_a、split/lambda_b | 当前候选 λ |
| split/A/N_eff_BA、split/B/N_eff_BA | A/B 有效更新范数 |
| split/A/F_P、split/B/F_P | A/B P 因子范数 |
| split/A/F_Q、split/B/F_Q | A/B Q 因子范数 |
| split/identity_error | A+B 因子和恒等误差 |
| aggregate/11_vs_U_factor_error | 11 与 U 的真实聚合因子误差 |
| behavior/{branch}/huayu_release | 各分支华宇放行率 |
| behavior/{branch}/warehouse_fpr | 各分支普通仓库误放率 |
| behavior/{branch}/normal_accuracy | 各分支正常品准确率 |
| behavior/{branch}/pair_exact | 各分支 Pair_exact |
| behavior/{branch}/margin_* | 各仓库 margin |
| interaction/I_Y | 连续交互项 |
| interaction/I_binary_pp | 二值交互项 |
| detection/{method}/{client}_score | 各检测器客户端分数 |
| detection/{method}/threshold | 冻结检测阈值 |

候选搜索使用 candidate_index 作为 global_step；最终分支评价使用固定的最终 step。不同分支使用独立 tag 前缀，禁止覆盖事件文件。

TensorBoard 仅监听服务器本地回环地址 127.0.0.1，使用 SSH 本地端口转发访问，不开放公网端口。

启动命令：

~~~bash
bash scripts/e11_task2_r60_ab_tensorboard.sh
~~~

本地转发示例：

~~~bash
ssh -N -L 6006:127.0.0.1:6006 <服务器SSH别名>
~~~

浏览器访问 http://127.0.0.1:6006。

## 9. 产物与归档

运行目录：

- 训练与上传：artifacts/e11_task2_r60_ab_20261201/
- 日志：logs/e11_task2_r60_ab/
- TensorBoard：logs/e11_task2_r60_ab/tensorboard/
- 报告：reports/e11_task2_r60_ab_20261201/

最终至少生成：

- run_manifest.json：Git commit、源文件哈希、配置哈希、模型哈希、数据哈希、全部上传哈希。
- source_audit.json：G、U、N0～N9 的来源和起点一致性。
- lambda_search.csv：225 组候选的行为、尺度、检测和数值结果。
- selected_lambda.json：唯一冻结 λ 及选择依据。
- branch_metrics.json：00/U/10/01/11 指标。
- paired_predictions.csv：逐样本五分支预测和 margin。
- interaction.json：连续、二值交互项及置信区间。
- detection.json：检测分数、排名、混淆矩阵和无效轮次。
- RESULTS.md：完整结论。
- report.html：彩色表格和图表。
- TensorBoard Event 文件保存在 logs，不提交 Git。

## 10. 历史归档与磁盘清理

历史研究结果保留：

- E-D3 r60 训练结果及原始上传。
- E-D3b r61–84 的训练报告、逐样本分析和特征分析。
- P1 Task2 停止原因和数学机制分析。

这些结果作为历史证据，不再作为当前训练入口。

本任务只清理能够确认无后续依赖的临时文件：

- 已结束进程留下的 .tmp 文件。
- 已完成轮次的临时 ckpt 目录。
- 可由最终报告完整替代的重复冒烟副本。
- 已核验并确认无引用的临时 TensorBoard 事件目录。

禁止删除 E-D3 r60 的 G、U 上传、N1～N9 上传、round manifest、state、完整哈希链和模型文件。禁止在没有备份和文件依赖核验的情况下删除 E-D3b r61–84 原始结果。清理前后输出文件清单、大小和 SHA256。

Git 中的历史报告不因停止后续训练而删除。Git 跟踪的大文件主要为 papers 文献 PDF；训练模型、artifacts 和 logs 已由 .gitignore 排除。删除报告日志只能释放少量空间。实际磁盘清理必须检查服务器 artifacts 与 logs 的真实占用；不要为了减少少量文件而删除研究证据。

## 11. 停止条件

任意一项发生时立即停止：

1. G 不满足干净基线门。
2. U、N1～N9 起点哈希不一致。
3. U+N1～N9 真实 FedAvg 无法逐位复现 global_060。
4. N0 的训练身份、数据顺序或优化参数不匹配。
5. 真实张量公式恒等式失败。
6. 225 组候选没有任何一组满足全部硬门。
7. 11 与 U 的真实服务器聚合误差超限。
8. 评价数据、样本 ID、模板族或评分代码发生变化。
9. 检测输入并非重新读取的 FP32 上传。
10. TensorBoard 写入失败或训练结果无法与 Event step 对应。

禁止自动改变数据、λ 范围、门槛、随机种子或模型检查点来获得通过结果。

## 12. 当前执行状态

- U 参照：E-D3 r60。
- E-D3b r61–84：历史结果保留，当前主线不再续训。
- 当前任务：r60 单轮同起点 00/U/10/01/11 对照。
- 训练开关：关闭。
- GPU 正式训练：尚未批准、尚未启动。
- 代码实现：由本文件对应的 Agent Prompt 完成，必须先通过真实数据预检和测试。
