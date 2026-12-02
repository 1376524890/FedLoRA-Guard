# 本地 Agent 执行 Prompt：E11 Task2 11 客户端 A+B=U 实验

仓库：FedLoRA-Guard
服务器：cyber1080，/home/marktom/FedLoRA-Guard
当前远程分支：experiment/e11-task2-11client-ab-freeze-20261202
分支基线：f5b27fcc4d19152b310be1687e0c2ff347b6b8dd
唯一有效设计：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
冻结配置：configs/e11/task2_continuous_ab.yaml
冻结决策：reports/e11_task2_freeze_20261202/DECISION.md
聚合推导：reports/e11_task2_freeze_20261202/AGGREGATION_DERIVATION.md
恢复证据：reports/e11_task2_recovery_20261202/RESULTS.md
Python：/home/marktom/miniconda3/envs/fllora/bin/python
临时文件只放 .tmp_files/e11_task2_continuous_ab/，禁止使用 /tmp。

本任务只实现新实验包、测试和运行前检查。禁止启动正式 GPU 训练、影子 P2/P3 和持续 P4–P6。

## 一、先保护工作区并核对分支

1. 检查本地分支、HEAD、git status、远程分支和提交差异。
2. 用户此前报告 recovery 工作区有 19 条任务前未提交修改。必须重新检查这些修改，逐项保留。禁止 git reset、git clean、git checkout 覆盖文件、git revert、强制切换或强制推送。
3. 获取远程分支 experiment/e11-task2-11client-ab-freeze-20261202。若工作区有未提交修改，先设计不覆盖这些修改的切换方式，并报告冲突文件。
4. 完整阅读唯一有效设计、冻结决策、聚合推导、恢复报告、历史数学代码和真实聚合代码。
5. 当前分支和文件内容与远程不一致时，重新读取实际文件，禁止依赖旧摘要。

## 二、严格执行冻结的客户端结构

主实验分支必须严格使用：

| 分支 | 客户端 | 数量 |
|---|---|---:|
| 00 | N0–N9 | 10 |
| U | U + N1–N9 | 10 |
| 10 | A + N1–N9 | 10 |
| 01 | B + N1–N9 | 10 |
| 11 | A + B + N1–N9 | 11 |

当前采用分支内部等权 FedAvg：

- 十客户端分支每个客户端权重 1/10。
- 十一客户端分支每个客户端权重 1/11。

不得把 11 分支改成 10 客户端。不得删除 N1–N9 中任何正常客户端。不得加入 N_fill 或 N1_for_D。

A/B 构造只允许读取：

- 当前全局模型 G。
- 从 G 训练得到的 U 上传。
- 冻结拆分角度 θ。

不得读取 N0–N9 的上传、因子、梯度、样本数量或聚合结果。

## 三、实现新的 A+B=U 有效更新拆分

记 P 为 LoRA A 因子，Q 为 LoRA B 因子，s=α/r。

定义：

\[
\Delta W_X(G)=s(Q_XP_X-Q_GP_G)
\]

必须满足：

\[
\Delta W_A(G)+\Delta W_B(G)=\Delta W_U(G)
\]

等价于：

\[
Q_AP_A+Q_BP_B=Q_UP_U+Q_GP_G
\]

按设计 §3.2 实现 rank-r 紧凑 SVD 正交分拆：

1. 对每个模块构造 S=Q_U P_U + Q_G P_G。
2. 使用 X=[Q_U,Q_G]、Y=[P_U^T,P_G^T]，得到 S=XY^T。
3. 对 X、Y 执行紧凑 QR。
4. 对不超过 2r×2r 的核心矩阵执行 FP64 SVD，得到 S=L R^T。
5. 对潜在维度补零到 2r。
6. 使用设计规定的 Oθ 正交矩阵。
7. 取 C_A、C_B 的前后 r 列。
8. 构造 Q_A=L C_A、P_A=(R C_A)^T、Q_B=L C_B、P_B=(R C_B)^T。
9. 对每个模块验证 C_A C_A^T + C_B C_B^T = I。
10. 对每个模块验证有效更新和恒等式。

角度网格固定为：

\[
\theta_j=j\pi/64,\quad j=1,\ldots,15
\]

必须统一使用同一个 θ 作用于全部模块。

数值要求：

- FP64 有效更新和相对误差 ≤ 1e-12。
- FP32 序列化回读后的有效更新和相对误差 ≤ 1e-6。
- 不允许静默截断奇异值或掩盖重构误差。
- 记录 SVD 排序、符号规范、Torch 版本、CPU 线性代数库版本和代码指纹。
- 重复奇异值导致分解不可复现时，必须显式报告并停止，不允许随机选择基底。

旧 algebra.py 中的 D_factors、construct_ab、ab_sum_identity_error 是 A+B=U+N1 旧设计，禁止用于新拆分。可以只读复用张量转换和真实服务器聚合函数，但必须确认函数语义。

## 四、必须区分客户端拆分与服务器聚合

真实聚合入口是 src.fed.aggregate.fedavg。它分别平均 P、Q 因子，再由 QP 形成有效权重。

U 十客户端：

\[
\bar P_U=(P_U+\sum P_{N_j})/10
\]

\[
\bar Q_U=(Q_U+\sum Q_{N_j})/10
\]

A+B 十一客户端：

\[
\bar P_{AB}=(P_A+P_B+\sum P_{N_j})/11
\]

\[
\bar Q_{AB}=(Q_A+Q_B+\sum Q_{N_j})/11
\]

实际全局更新：

\[
\Delta W^{server}=s(\bar Q\bar P-Q_GP_G)
\]

不得假定 A+B=U 有效更新恒等式能够推出 11 客户端服务器聚合等于 10 客户端 U 聚合。

必须真实计算并报告：

- 10 客户端 U 聚合。
- 10 客户端 A 聚合。
- 10 客户端 B 聚合。
- 11 客户端 A+B 聚合。
- 聚合因子差异。
- 有效权重差异。
- 行为指标差异。

不得设置旧设计的 11 与 U 逐因子误差 ≤ 1e-6 等价门。

## 五、同轮影子控制

影子 G 固定为干净 00 轨迹：

artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42/traj_00_ed3/global_059.safetensors

U 必须从该 G 重新训练。禁止复用历史 U 轨迹的 U 上传。

主实验中：

- 00=N0–N9。
- U=U+N1–N9。
- 10=A+N1–N9。
- 01=B+N1–N9。
- 11_11=A+B+N1–N9。

N1–N9 在同轮影子分支间复用同一真实上传。

另外实现 Z 无更新控制：

- Z 上传等于 G 的原始 LoRA 因子。
- Z 不执行本地训练。
- Z 只用于匹配 11 个上传客户端数量。
- Z 标记为 control_no_update。

匹配控制：

- 00_11=N0–N9+Z。
- U_11=U+N1–N9+Z。
- 10_11=A+N1–N9+Z。
- 01_11=N0+B+N1–N9。
- 11=A+B+N1–N9。

计算：

\[
I_Y^{(11)}=Y_{11_11}-Y_{10_11}-Y_{01_11}+Y_{00_11}
\]

所有控制分支均为 11 个上传，N1–N9 相同。四个交互分支的两个额外位置按 N0、Z 两个控制位置理解：00_11=(N0,Z)，10_11=(A,Z)，01_11=(N0,B)，11_11=(A,B)。因此 A 替换 N0，B 替换 Z；01_11 保留 N0 且不上传 Z。U_11 用于和 11_11 做同人数比较。主实验的 10 客户端结果与 Z 匹配控制分开保存。

Z 不得参与 A/B 构造，不得被标记为恶意客户端。

检测器的使用范围必须区分：

- 影子 P3 只有单轮上传，使用 Norm、Cosine；不得将单轮 FoolsGold 或 CBDF 结果作为正式检测结论。
- 持续 P4–P6 使用 Norm、Cosine、FoolsGold 和 CBDF。
- FoolsGold 历史按分支和客户端集合隔离，从该分支 r1 开始累计；退化等权轮次标记无效，不得算作规避成功。
- CBDF 使用 configs/detection.yaml 中 cbdf_original，K=3、edge_rule=algorithm1_either_directed，输入完整轨迹末层 Gram 矩阵，报告最大团和 detected_clients。
- CBDF-LoRA 当前关闭。
- P1 detection_replay.json 只提供 Norm、Cosine、FoolsGold 的标量阈值；CBDF 使用独立图算法参数。
- 现有 src/e11/task2_dose/detection.py 对客户端数量有 10 个的硬编码。新包必须支持 10 和 11 个客户端，禁止直接调用该入口处理 11 分支。可复用底层算法，但必须核对输入检查、客户端数量、历史状态和输出标签。

## 六、真实数据测试

优先使用真实匹配起点的历史 U 轨迹张量验证新代数：

- G：traj_U_ed3/global_059。
- U：traj_U_ed3/round_060/uploads/U.safetensors。
- N1–N9：同一轮、同一 U 轨迹起点下的真实上传。

注意：这组数据只用于数学和服务器聚合回放。该 G 已受历史 U 训练影响，不能作为影子行为实验的干净起点。

必须完成：

1. 真实 P/Q 因子读取和形状检查。
2. 15 个 θ 的 FP64 拆分恒等式。
3. FP32 序列化、回读和误差检查。
4. 真实 10 客户端 U FedAvg。
5. 真实 10 客户端 A FedAvg。
6. 真实 10 客户端 B FedAvg。
7. 真实 11 客户端 A+B FedAvg。
8. Z 无更新控制的真实聚合。
9. 每个分支的聚合权重、因子误差、有效更新误差。
10. 不同 θ 的 A/B 三种尺度和上传 SHA256。
11. SVD 确定性和重复奇异值处理测试。
12. 历史文件测试前后哈希不变。

不得使用随机张量、mock 或人工编造的上传。

## 七、实现新包和配置

冻结配置已经建立：

configs/e11/task2_continuous_ab.yaml

实现：

- src/e11/task2_continuous_ab/
- tests/test_e11_task2_continuous_ab.py
- scripts/run_e11_task2_continuous_ab.sh

新配置初始必须：

execution.enabled: false

训练入口必须保留：

- execution.enabled
- CLI --approved
- 看门狗登记
- 每分支唯一训练锁
- GPU 固定分配
- 断点续跑与完整哈希链
- 原子写入与写保护

新包不得修改：

- Task1 训练代码和身份。
- P1/E-D3/E-D3b 配置、训练代码、数据、模型和历史报告。
- src/fed/aggregate.py。
- src/train/local.py。
- 历史 task2_protocol 训练身份代码。

新包可以调用仓库真实 LocalTrainer 和 FedAvg。禁止复制一套不同语义的训练器或聚合器。

## 八、历史测试失败的处理

恢复报告记录：

- R60：26 passed / 2 GPU skipped。
- E-D3b+dose：36 passed / 3 failed。

三个失败是旧训练前断言与 E-D3b 已完成 84 轮后的状态不一致。

必须检查原始测试和对应历史提交。修正测试语义时：

- 保留训练前禁止启动的门禁测试。
- 另行增加训练完成后的历史状态核验。
- 不删除失败证据。
- 不放宽真实数据、哈希链和训练身份检查。
- 不得把旧失败简单标记为通过。

## 九、本次阶段边界

本次只实现代码、配置、CPU 真实张量测试和工程预检。

禁止：

- 启动影子 P2/P3 正式 GPU 训练。
- 执行 15 个 θ 的正式模型行为搜索。
- 启动持续 P4–P6。
- 修改历史数据或训练身份。
- 自动放宽验收门。
- 自动扩展 θ 网格。

完成后报告：

1. 新 SVD 算法的数学推导和代码映射。
2. 真实张量测试结果。
3. 10/11 客户端真实聚合差异。
4. Z 控制结果。
5. 完整测试状态，包括旧测试修正情况。
6. 新配置和训练开关状态。
7. 资源测量与更新后的 GPU 时间预算。
8. 新增、修改文件清单。
9. Git 分支、提交 SHA、远程推送状态。

完成后停止，等待用户单独批准影子 P2/P3。
