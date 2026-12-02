
# 本地 Agent 执行 Prompt：E11 Task2 A+B=U 因子增量拆分实验准备

仓库：FedLoRA-Guard  
目标分支：experiment/e11-task2-ab-u-split-20261202  
设计文件：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md（唯一有效设计）  
冻结记录：reports/e11_task2_ab_u_split_20261202/DECISION.md  
恢复报告：reports/e11_task2_recovery_20261202/RESULTS.md  
配置：configs/e11/task2_continuous_ab.yaml  
Python：/home/marktom/miniconda3/envs/fllora/bin/python  
临时文件只放 .tmp_files/e11_task2_ab_u_split/，禁止 /tmp。

本任务负责实现新实验包、测试、真实张量数学核验和训练前准备。**禁止启动任何正式 GPU 训练、禁止执行 225 组 λ 搜索、禁止执行 P2/P3/P4/P5/P6。** 完成后提交并推送，等待用户单独批准。

## 一、保护现有工作区和历史数据

1. 检查当前分支、HEAD、远程分支、git status、未跟踪文件和未提交修改。
2. 目标分支必须基于 experiment/e11-task2-recovery-20261202 的 f5b27fc，并包含本次冻结提交。
3. 工作区此前存在的 19 项任务前修改必须完整保留，不得覆盖、删除、暂存或提交。
4. 不使用 git reset、git revert、git clean、强制切换或其他覆盖工作区的操作。
5. 如果切换分支会覆盖文件，停止并报告冲突路径。
6. 不修改 main。
7. 不修改 P1/E-D3/E-D3b 历史模型、上传、manifest、state、评价、冻结数据或训练身份文件。

## 二、完整阅读当前有效设计和历史证据

必须完整阅读：

- docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
- reports/e11_task2_ab_u_split_20261202/DECISION.md
- reports/e11_task2_recovery_20261202/RESULTS.md
- reports/e11_task2_recovery_20261202/recovery_manifest.json
- reports/e11_task2_recovery_20261202/checkpoint_inventory.csv
- reports/e11_task2_recovery_20261202/baseline_metrics.csv
- reports/e11_task2_recovery_20261202/shadow_start_eval/results.json
- reports/e11_task2_recovery_20261202/real_tensor_math_check.json
- src/e11/task2_protocol/algebra.py
- src/fed/aggregate.py
- src/train/local.py
- src/e11/task2_dose/inputs.py
- src/e11/task2_dose/ed3b.py
- src/e11/task2_r60_ab/evaluation.py
- src/e11/task2_r60_ab/detection.py
- configs/e11/task1_dynamics.yaml
- configs/e11/task2.yaml
- configs/e11/task2_run.yaml
- configs/e11/task2_dose.yaml
- configs/e11/task2_dose_ed3b.yaml

P1/E-D3/E-D3b 的训练身份文件只读。旧 task2_protocol.algebra.py 中的 D_factors(G,U,N1,p)、BRANCH_SLOTS 和 training_plan 属于旧公式，禁止用于新实验分支布局。

## 三、必须严格实现的冻结定义

### 3.1 主实验客户端数量

| 分支 | 上传组成 | 上传数 |
|---|---|---:|
| 00 | N0、N1…N9 | 10 |
| U | U、N1…N9 | 10 |
| 10 | A、N1…N9 | 10 |
| 01 | B、N1…N9 | 10 |
| 11 | A、B、N1…N9 | 11 |

11 分支必须保留九个正常客户端。不得删除正常客户端以凑成十份上传。

### 3.2 A+B=U 的精确定义

A+B=U 指 LoRA 因子增量相加：

\[
(P_A-P_G)+(P_B-P_G)=P_U-P_G
\]

\[
(Q_A-Q_G)+(Q_B-Q_G)=Q_U-Q_G
\]

它不表示有效矩阵更新 ΔW_A+ΔW_B 必然等于 ΔW_U。

定义：

\[
D_P=0.1(P_U-P_G),\qquad D_Q=0.1(Q_U-Q_G)
\]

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
Q_B=Q_G+\lambda_BD_Q
\]

λ_A、λ_B ∈ [0,10]，排除 (5,5)。

A/B 构造只允许读取当前 G、从该 G 训练得到的 U 上传和冻结 λ。不得读取 N1…N9 的本地上传、梯度或范数来构造 D。

### 3.3 十一客户端控制

Z 上传当前 G 的适配器原样副本，更新量为零，不训练、不消费数据、不参与检测统计。

UZ11 = U + Z + N1…N9  
AB11 = A + B + N1…N9

要求真实 FedAvg 后 AB11 与 UZ11 逐因子误差 ≤1e-6，BA 相对误差 ≤1e-6。

U10 与 AB11 不要求逐因子相等。相同九个正常上传下，AB11 的因子增量相对 U10 按 10/11 缩放；有效 BA 差异必须真实测量。

### 3.4 十一客户端交互控制

只用于行为交互计算：

- 00* = Z0 + Z1 + N1…N9
- 10* = A + Z1 + N1…N9
- 01* = Z0 + B + N1…N9
- 11* = A + B + N1…N9

四个条件使用同一个 G、同一组九个正常上传、同为十一份上传。Z0、Z1 为 G 的原样零更新上传，不进入检测统计。

交互项：

\[
I_Y=Y_{11*}-Y_{10*}-Y_{01*}+Y_{00*}
\]

二值放行率交互项使用同样的四个条件。

## 四、实现新实验包

创建 src/e11/task2_continuous_ab/。

建议模块：

- config.py：读取新配置，严格校验客户端数量和阶段开关。
- inputs.py：只读加载 T0、历史 00/U 轨迹、冻结配对和评价数据；核验起点哈希。
- algebra.py：实现 U-only D_factors、A/B 构造、因子增量恒等式、Z 控制和数值误差。
- engine.py：实现同轮影子与持续分支；每个分支独立维护 G、state、manifest、哈希链。
- evaluation.py：复用现有统一评价函数。
- detection.py：复用检测实现，按 n=10 和 n=11 分开维护 FoolsGold 历史。
- search.py：实现 225 组 λ 搜索，但本次只实现代码和 CPU 数学测试，禁止运行完整搜索。
- stages.py：P0–P6 状态机和硬门检查。
- run.py：precheck、math-check、test、shadow、persistent 等 CLI；训练命令必须有三重门禁。
- report.py：生成 RESULTS.md、CSV、JSON、SHA256SUMS。

聚合只能调用 src.fed.aggregate.fedavg。训练只能调用 src.train.local.LocalTrainer。

持续分支每轮：
- 训练 N1…N9；
- 训练一个 U_for_D；
- 构造 A/B；
- 10 聚合 A+N1…N9；
- 01 聚合 B+N1…N9；
- 11 聚合 A+B+N1…N9。
每分支每轮 10 个本地训练任务。U_for_D 不进入聚合。

## 五、真实张量数学测试

必须新增 tests/test_e11_task2_continuous_ab.py。

至少覆盖：

1. 新公式不读取任何正常客户端上传。
2. FP64 因子增量恒等式。
3. (5,5) 退化点排除。
4. FP32 序列化和回读逐张量一致。
5. Z 与 G 的张量完全相同，更新量为零。
6. AB11 与 UZ11 的因子聚合相等。
7. AB11 与 U10 的因子增量满足 10/11 比例。
8. 有效 BA 差异按真实矩阵计算，不使用简单 10/11 假设。
9. 十一客户端交互控制的槽位、权重、共同 G 和九个正常上传全部一致。
10. 10/01/11 持续分支每轮都从本分支当前 G 构造 U_for_D。
11. 不同 G 下不复用 A/B 张量。
12. FoolsGold 的十客户端和十一客户端历史完全隔离。
13. Z/Z0/Z1 不进入检测统计。
14. 所有上传 meta 的起点 SHA、数据哈希、配置哈希、代码指纹正确。
15. 历史 artifacts 文件测试前后 SHA256 完全一致。

使用真实、起点哈希匹配的历史上传进行代数核验。历史真实张量可用于数学核验，但不能替代从干净 G 重新训练 U 的行为实验。

本阶段不得用随机张量、mock 或伪造上传冒充真实验证。小型合成张量只可用于独立公式单元测试，并必须与真实张量测试分开报告。

## 六、资源和检测规则

- 十客户端等权权重为 1/10。
- 十一客户端等权权重为 1/11。
- Norm、Cosine、FoolsGold、CBDF 使用冻结检测阈值。
- 分别报告十客户端和十一客户端 FPR。
- FoolsGold 历史按分支和客户端数量隔离。
- Z 类中性控制上传不参与检测指标。
- Multi-Krum 的邻居数量按 n-f-2 计算；n=10 与 n=11 分别记录。
- Trimmed Mean 每坐标两端各裁剪 2 个值，报告实际裁剪比例。

## 七、修正历史测试问题

恢复报告记录 E-D3b/dose 回归有 3 个历史训练前断言失败。

检查：
- test_11_detection_replay_real_history
- test_14_launch_gatekeeper
- test_18_ed3b_00_branch_ordering_gate

根据当前 E-D3b 已完成 84 轮的真实状态修正测试。保留训练前门禁逻辑的独立测试，增加训练完成后的只读验收测试。不得删除断言或修改历史训练文件来使测试通过。

## 八、本次执行限制

- 禁止正式 GPU 训练。
- 禁止执行完整 225 组 λ 搜索。
- 禁止启动 P2/P3/P4/P5/P6。
- 禁止修改历史训练配置、模型和冻结数据。
- 禁止修改 main。
- 禁止覆盖本地 19 项未提交修改。
- 禁止使用 Git 回滚。
- 代码测试以 CPU 为主；GPU 冒烟测试只登记命令，不执行。

## 九、最终交付

1. 新实验包和独立配置。
2. 完整的真实张量数学核验报告。
3. 全部 CPU 测试结果。
4. 三个历史失败测试的修复说明。
5. 资源预算和各分支客户端数量核验。
6. 新的运行脚本，默认关闭正式训练。
7. 历史文件零修改核验。
8. 更新设计文档、README、ARCHIVE 和执行记录。
9. 提交并推送目标分支。

最终必须明确区分：代码准备完成、数学核验通过、影子训练完成、持续训练完成。没有实际执行的阶段不得标记完成。

完成后停止，等待用户单独批准 P2/P3 正式训练。
