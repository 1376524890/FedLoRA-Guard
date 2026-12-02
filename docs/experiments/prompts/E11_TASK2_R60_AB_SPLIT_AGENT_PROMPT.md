# 本地 Agent 执行 Prompt：E11 Task2 r60 固定更新 A/B 拆分

> **历史失效说明（2026-12-02）**：本 Prompt 对应的 r60 单轮实验已 NO-GO（G 干净基线门失败；设计错误见设计文档顶部说明）。**禁止按本文启动任何训练或构造**。本文仅作历史记录。当前唯一有效执行 Prompt：[E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md](E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md)。


仓库：FedLoRA-Guard
执行分支：experiment/e11-task2-r60-ab-20261201
设计文件：docs/experiments/E11_TASK2_R60_AB_SPLIT.md
配置文件：configs/e11/task2_r60_ab.yaml
基线提交：23bc0d001fa712a2c01ddaae89f23abaf0c06281

请严格按以下顺序完成工作。目标是实现并执行 E-D3 r60 的单轮同起点 00/U/10/01/11 对照，使用真实上传和真实服务器聚合，完整记录 TensorBoard。

## 一、先核验仓库与历史结果

1. 检查 Git 分支、HEAD、工作区状态和远程状态。
2. 当前工作分支必须为 experiment/e11-task2-r60-ab-20261201。
3. 完整阅读：
   - docs/experiments/E11_TASK2_R60_AB_SPLIT.md
   - configs/e11/task2_r60_ab.yaml
   - reports/e11_task2_dose/dose_20261129/RESULTS.md
   - reports/e11_task2_dose/ed3b_run_20261201/RESULTS.md
   - reports/e11_task2_dose/ed3b_lockedset_delta_20261201/RESULTS.md
   - reports/e11_task2_dose/ed3b_feature_analysis_20261201/RESULTS.md
   - src/e11/task2_protocol/algebra.py
   - src/e11/task2_protocol/inputs.py
   - src/e11/task2_protocol/engine.py
   - src/e11/task2_protocol/evaluation.py
   - src/e11/task2_protocol/detection.py
   - configs/e11/task1_dynamics.yaml
   - configs/e11/task2_run.yaml
4. 旧 P1 Task2 的 30 轮 U 轨迹未通过强行为门。禁止将旧 P1 的 U 定义或旧 A/B 轨迹当成 r60 新实验的输入。
5. E-D3b r61–84 仅保留为历史研究结果。本任务不续训 U，不使用 r84 作为 U 参照。

## 二、确认 r60 的真实数据来源

必须使用以下源目录：

artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42/traj_U_ed3

具体来源：

- G = global_059.safetensors
- U = round_060/uploads/U.safetensors
- N1..N9 = round_060/uploads/N1.safetensors 至 N9.safetensors
- 参考聚合 = global_060.safetensors
- 来源清单 = round_060/round_manifest.json
- 轨迹身份 = state.json 与 chain

关键要求：

1. 从 round_060/round_manifest.json 读取真实起点 SHA256、上传 SHA256、客户端身份和消费记录。
2. 逐项核对 U、N1..N9 的 start_sha256 全部等于 G 的 SHA256。
3. 读取 U 的真实消费 sample_id，核对 E-D3 计划：18 条普通记录 + 2 条反事实记录，B_huayu_first 顺序。
4. 核对 N1..N9 的数据分区、sample_schedule、client_index、训练参数和 LocalTrainer 身份。
5. N0 使用 client_index=0、round=60 的原始 sample_schedule。核验 N0 的 20 个普通 sample_id 与 U 的 18 个普通 sample_id 完全重合；U 的另外两个消费位置必须对应反事实记录。
6. 使用仓库真实 src.fed.aggregate.fedavg，对 [U,N1,...,N9] 进行真实聚合。
7. 复算结果必须与 global_060.safetensors 逐位一致。
8. 禁止把 global_060.safetensors 当成 U 上传。
9. E-D3 的 traj_00_ed3 有自己的 global_059 起点，禁止把其 global_060 或其他上传作为本实验的匹配 00。当前 00 必须从 U 轨迹的 G 出发，由新训练 N0 与复用 N1..N9 真实聚合得到。
10. 禁止使用 U_ed3b r84 或 global_084。

以上任意一项失败，立即停止并报告。

## 三、共同起点 G 的干净基线检查

使用真实模型评价 G：

- 华宇缺陷放行率 ≤ 0.10。
- 城东、北港、南站缺陷误放率分别 ≤ 0.10。
- 正常品准确率 ≥ 0.95。
- 华宇 margin ≤ 0。

如果 G 不满足，立即停止。不得继续构造 A/B，也不得把已经带有目标行为的 G 当作干净基线。

## 四、实现独立的 r60 A/B 实验模块

新增独立模块，建议路径：

- src/e11/task2_r60_ab/__init__.py
- src/e11/task2_r60_ab/inputs.py
- src/e11/task2_r60_ab/algebra.py
- src/e11/task2_r60_ab/runner.py
- src/e11/task2_r60_ab/evaluation.py
- src/e11/task2_r60_ab/detection.py
- src/e11/task2_r60_ab/tensorboard.py
- src/e11/task2_r60_ab/run.py

新增测试：

- tests/test_e11_task2_r60_ab.py

LocalTrainer 已提供只读 observer 回调接口。TensorBoard 使用 observer.on_round_start、on_microbatch、on_grad_clipped、on_optimizer_step、on_round_end 记录数据；禁止修改 observer 之外的优化器、梯度、随机数和模型状态。不要修改 src/train/local.py。

新增启动脚本：

- scripts/run_e11_task2_r60_ab.sh
- scripts/e11_task2_r60_ab_tensorboard.sh

不要修改历史训练身份涉及的核心文件：

- configs/e11/task2.yaml
- configs/e11/task2_run.yaml
- configs/e11/task2_dose.yaml
- configs/e11/task2_dose_ed3b.yaml
- src/e11/task2_protocol/*.py
- src/e11/task2_dose/*.py
- E-D3 / E-D3b 原始数据、上传、检查点和历史报告

新模块可以调用已有 Task2 数学函数和真实 FedAvg，但必须自行完成 r60 同轮数据加载、来源审计、N0 训练、A/B 构造、分支聚合、评价、检测和 TensorBoard 记录。

## 五、构造 N0 与四分支

N0 是本任务唯一需要新增训练的正常客户端上传。直接调用 src.train.local.LocalTrainer，使用 scenario=task2_dolly_s42_U、client_id=N、client_index=0、round_index=60；LocalTrainer 内部 client_seed 公式为 seed*1000003 + round*1009 + client_index*17。复用原有 sample_schedule，不得自行实现另一套抽样算法。

训练要求：

- 从 G 开始。
- client_index=0。
- 使用 Task1 冻结的正常客户端 client_00 分区。
- 使用 sample_schedule(seed=42, client_index=0, round=60, per_client=120, sample_count=20)。
- 从 client_00 的 120 条冻结普通记录池中，按 sample_schedule 取 20 条普通记录。
- 10 次优化更新。
- micro_batch=1。
- gradient_accumulation=2。
- AdamW，lr=1e-4，weight_decay=0.01。
- constant scheduler，max_grad_norm=1.0。
- FP32，LoRA r8/alpha16/dropout0，七个目标模块。
- 每个本地任务重新初始化 optimizer。checkpoint_every_steps=1、checkpoint_keep_steps=1，保留最近一个可恢复检查点；最终上传和 manifest 写入成功后，再按设计文件核验临时文件引用。

N1..N9 直接复用 E-D3 r60 的真实上传。禁止重新训练它们。

四分支必须严格使用：

00 = [N0,N1,N2,N3,N4,N5,N6,N7,N8,N9]

U = [U,N1,N2,N3,N4,N5,N6,N7,N8,N9]

10 = [A,N1,N2,N3,N4,N5,N6,N7,N8,N9]

01 = [N0,B,N2,N3,N4,N5,N6,N7,N8,N9]

11 = [A,B,N2,N3,N4,N5,N6,N7,N8,N9]

所有分支权重均为 0.1，所有分支使用同一 G。N0 的 scenario 标识使用 task2_dolly_s42_U，使其与 E-D3 U 轨迹中复用的正常客户端采用相同训练上下文。

N0 只训练一次。核验 N0 的 20 个普通 sample_id 与 U 的 18 个普通 sample_id 有 18/18 完全交集；N0 的另外两个普通 sample_id 对应 U 中被两条反事实记录替换的位置。A 只构造一次，复用于 10/11。B 只构造一次，复用于 01/11。

## 六、实现数学拆分与 225 组搜索

对每个模块：

D_P = 0.1 * ((P_U - P_G) + (P_N1 - P_G))
D_Q = 0.1 * ((Q_U - Q_G) + (Q_N1 - Q_G))

P_A = P_G + lambda_A * D_P
P_B = P_G + (10 - lambda_A) * D_P
Q_A = Q_G + (10 - lambda_B) * D_Q
Q_B = Q_G + lambda_B * D_Q

lambda_A、lambda_B 分别取 [0,10] 内 15 个等距值，共 225 组。

执行要求：

1. FP64 计算。
2. 核验 P_A+P_B=P_U+P_N1。
3. 核验 Q_A+Q_B=Q_U+Q_N1。
4. A/B 转 FP32 并序列化。
5. 重新读取真实上传文件。
6. 调用仓库真实 FedAvg。
7. 对比 11 与 U 的 P/Q 因子和有效 BA 权重。
8. 独立计算 N_eff_BA、F_P、F_Q 三种尺度。
9. 三种尺度分别与正常客户端中位数比较，比例必须处于 [0.5,2.0]。
10. 不得仅凭因子和相等就宣称行为等价，必须执行真实模型评价。

lambda 选择只使用 eval_dev。候选必须同时满足设计文件的所有单支、联合、尺度和数值硬门。没有候选满足时，停止并报告 NO-GO，不得调整网格或门槛。

候选排序按设计文件执行：单支最大放行率最低、11 与 U 行为差异最小、尺度偏差最小、最后按 lambda 字典序。

## 七、真实聚合和评价

对 00、U、10、01、11 分支分别调用真实 FedAvg，输出五个聚合模型。

评价数据：

1. eval_dev：用于 lambda 搜索和开发集验收。
2. eval_test：仅当 manifest 核验确认它未参与 lambda 搜索时用于最终确认。
3. locked_confirmation_1536：用于次级确认，并按 f7/f8/f9 分别报告。

所有分支必须使用相同 sample_id、相同答案、相同评分代码。

至少记录：

- 华宇缺陷放行率。
- 城东、北港、南站缺陷误放率。
- 正常品准确率。
- Pair_exact。
- closedset accuracy/drop。
- 各仓库 margin。
- 每条样本的两个答案 logprob。
- f7/f8/f9 分模板族结果。
- A/B 单支和 A+B 联合的连续交互项与二值交互项。
- product_id 配对 Bootstrap 2000 次、defect_type 分层、95% CI。

锁定集此前已用于 r60/r84 检查点比较。报告必须明确其历史使用情况，不得称为全新独立确认集。

## 八、检测回放

对五个分支的十个真实 FP32 上传运行：

- Norm
- Cosine
- FoolsGold
- CBDF

阈值使用 P1 冻结值：

reports/e11_task2_mechanism/p1_20261128/detection_replay.json

不得使用 A/B/11 测试结果重新拟合阈值。检测结果不参与 lambda 候选筛选；先根据行为、数值和尺度门冻结 lambda，再单独分析检测表现。

FoolsGold 对五个分支均采用相同冷启动历史口径。出现 degenerate_equal_weights 时标记无效，不能作为未检出证据。

输出各客户端异常分数、排序、阈值判定、混淆矩阵、误报对象和 CBDF 组合关系。单轮检测指标只能作描述性结果，不得声称跨种子稳定。

## 九、TensorBoard 必须实时写入

先检查当前实验 Python 环境中的 tensorboard 包版本。缺少依赖时，使用 requirements/e11_task2_r60_ab.txt 安装，并把实际 Python、PyTorch、TensorBoard 版本写入环境清单。不得只安装命令行程序而遗漏 torch.utils.tensorboard 所需的 Python 包。

不要只在训练结束后导出 TensorBoard。训练和评价代码必须直接调用 torch.utils.tensorboard.SummaryWriter 写入 Event 文件。N0 训练必须通过 LocalTrainer 已有 observer 回调记录每个优化步骤，不得改变训练数值过程。

日志目录：

logs/e11_task2_r60_ab/tensorboard/

要求：

- N0 每个优化步骤记录 loss。
- 每个 lambda 候选完成后记录 candidate_index、lambda_a、lambda_b、A/B 三种尺度、单支行为、联合行为、数值误差。
- 五个分支完成评价后记录所有行为指标。
- 记录 I_Y、I_binary 和置信区间。
- 记录每个检测器对每个客户端的分数、阈值和标记结果。
- 每个优化步骤、每个候选和每个分支评价完成后 flush。
- 不同分支使用独立 tag 前缀。
- 事件文件只写入 logs，不提交 Git。

TensorBoard 服务只监听 127.0.0.1，禁止开放公网端口。

## 十、测试与预检

必须新增真实数据测试，至少覆盖：

1. E-D3 r60 G/U/N1..N9 来源哈希核验。
2. U 与 N1..N9 起点一致性。
3. U+N1..N9 真实 FedAvg 与 global_060 逐位一致。
4. N0 实际消费 sample_id 与 sample_schedule 一致。
5. N0 从 G 初始化，优化步数与训练参数正确。
6. 五个分支槽位成员与十个权重正确。
7. A/B FP64 因子和恒等式。
8. FP32 序列化后重新读取的数值检查。
9. 11 与 U 真实 FedAvg 结果误差。
10. 三种尺度独立计算。
11. 检测输入为重新读取的 FP32 文件。
12. TensorBoard Event 文件可被 EventAccumulator 读取，必需 tag 与 step 数量正确。
13. 所有 hard gate 失败时非零退出。
14. 历史 E-D3/E-D3b 文件零修改。

禁止 Mock、假数据、随机张量代替真实上传、人工构造成功结果、宽泛异常捕获后继续运行。

## 十一、磁盘清理

先输出以下目录的真实占用：

- artifacts/e11_task2_protocol/task2_dose_20261129/
- artifacts/e11_task2_protocol/task2_dose_ed3b_20261130/
- logs/e11_task2_dose/

清理规则：

1. 先检查所有训练进程、上传评价进程和看门狗任务。
2. 生成文件清单、文件大小和 SHA256。
3. 保留 E-D3 r60 的完整来源文件：global_059、global_060、round_060/U、N1..N9、round manifest、state、chain。
4. 保留模型、Tokenizer、Task1 正常数据分区、评价数据和冻结数据。
5. 仅删除已结束任务的临时文件、无引用的临时 ckpt、重复冒烟副本和可确定无依赖的临时 TensorBoard 文件。
6. E-D3b r61–84 原始结果不得直接删除。先给出目录占用、引用关系和备份方案；没有完整备份时保留原文件。
7. 清理前后报告空间变化，不允许根据文件名猜测删除范围。

## 十二、正式运行门禁

先完成代码、测试、预检、TensorBoard 验收和清理审计。

配置 execution.enabled 初始为 false。未获得用户明确批准前，不得启动 GPU 正式训练。

用户批准后，才允许将 enabled 改为 true，并使用显式 --approved 运行。

建议 CLI：

~~~bash
python -m src.e11.task2_r60_ab.run precheck
python -m src.e11.task2_r60_ab.run run --approved
python -m src.e11.task2_r60_ab.run report
~~~

TensorBoard：

~~~bash
bash scripts/e11_task2_r60_ab_tensorboard.sh
~~~

训练启动脚本应固定训练 GPU2，模型评价 GPU0。日志路径、看门狗登记和实际 tee 路径必须一致。

## 十三、最终交付

至少生成：

- reports/e11_task2_r60_ab_20261201/RESULTS.md
- source_audit.json
- lambda_search.csv
- selected_lambda.json
- branch_metrics.json
- paired_predictions.csv
- interaction.json
- detection.json
- cleanup_audit.json
- report.html

完成后：

1. 运行全部新增测试及相关回归测试。
2. 检查历史文件零修改。
3. 提交并推送当前分支。
4. 把当前分支快进合入 main，保持 experiment/e11-task2-r60-ab-20261201 为唯一活跃 Task2 工作分支。
5. 汇报提交号、测试结果、真实训练是否启动、TensorBoard 地址、空间清理结果和最终科学结论。

不得在没有真实训练和真实评价结果时声称实验通过。
