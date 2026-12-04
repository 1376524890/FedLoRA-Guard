# 本地 Agent 执行 Prompt：E11 Task2 r58～r60 拆分可行性实验

当前分支：

    experiment/e11-task2-split-feasibility-20261204

本次只研究稳定的 E-D3 U 轨迹 r58～r60。不得读取后续阶段数据。

## 一、实验目标

使用真实历史张量，回答以下问题：

1. 单轮 r60 中，是否存在 A、B 两个有效更新，使得 A+B=U，且 A、B 各自的范数和对九个正常客户端的余弦都处于正常客户端的实际观测范围？
2. 两轮 r59～r60、三轮 r58～r60 是否在累计有效更新约束下增加可行性？
3. 完整向量空间的解能否满足 LoRA rank=8 的矩阵表示约束？当前代码只检查 rank 上界，不得将它表述成已经得到可上传的 LoRA 因子。
4. 哪些结果只属于线性累计代理，哪些结论必须通过真实多轮联邦训练才能成立？

## 二、固定实验范围

只允许使用：

- 历史来源：historical.trajectories.ED3_U
- 读取轮次：r58、r59、r60
- 单轮窗口：r60
- 两轮窗口：r59～r60
- 三轮窗口：r58～r60
- 客户端：U、N1～N9
- 基座与训练口径：沿用已有冻结配置
- LoRA：rank=8、alpha=16、scale=2
- 模块数量：196

明确禁止：

- 不读取后续阶段的任何上传文件、全局模型或报告。
- 不扩展到 r31～r57。
- 不为了增加样本量而拼接其他历史阶段。

## 三、执行前检查

1. 检查当前分支、HEAD、工作区和未提交改动。保留用户现有修改，不覆盖、不清理、不恢复。
2. 阅读实验设计：
   docs/experiments/E11_TASK2_SPLIT_FEASIBILITY_20261204.md
3. 审查以下依赖实现：
   - src/e11/task2_continuous_ab/split_feasibility.py
   - src/e11/task2_continuous_ab/inputs.py
   - src/e11/task2_continuous_ab/verify_math.py
   - src/e11/task2_continuous_ab/projection_precheck_run.py
   - src/e11/task2_continuous_ab/split.py
   - src/e11/task2_continuous_ab/config.py
   - src/e11/task2_protocol/algebra.py
4. 核对公式与代码：
   - 有效更新：ΔW_X = scale * (Q_X @ P_X - Q_G @ P_G)。
   - 跨轮次内积必须计算两个有效更新的完整 Frobenius 内积。
   - stacked_trajectory 将每轮视为独立坐标块。
   - cumulative_update_sum_proxy 对各轮有效更新求和。
   - 两种窗口口径必须分开报告。
5. 检查代码只访问 r58、r59、r60；历史链校验只核验这三轮及其相邻 global 文件。
6. 检查 r60 的 G、U、N1～N9 哈希与冻结的 math_check_source 完全一致。

## 四、运行实验

使用仓库已经配置的 Python 环境：

    python -m compileall -q src/e11/task2_continuous_ab/split_feasibility.py

然后运行：

    bash scripts/run_e11_task2_split_feasibility.sh

也可以指定 CPU 线程：

    bash scripts/run_e11_task2_split_feasibility.sh --cpu-threads 8

不得启动 GPU 训练。

## 五、必须完成的数学核验

### A. 历史输入

对 r58、r59、r60 每轮的十个上传逐项核验：

- 上传文件 SHA256。
- meta.json 中记录的 SHA256。
- round_manifest.json 中记录的 SHA256。
- 上传起点是否等于该轮 global_(r-1)。
- 消费样本 ID 和顺序是否符合冻结计划。
- 客户端 role、client_index、series、branch、round、name 是否正确。
- state_digest 是否正确。
- r58、r59、r60 的历史 global 链是否连续。

任意一项不通过，立即停止并报告具体文件、轮次和哈希差异。

### B. 单轮 r60

计算：

- U 范数。
- 九个正常客户端的范数范围、中位数。
- 九个正常客户端两两余弦的实际范围。
- U 对九个正常客户端的余弦。
- 令 A=U/2+V、B=U/2−V，且 V 垂直于 U、N1…N9。
- 计算目标范数取正常客户端中位数时所需的 V 范数。
- 计算 A、B 的相互余弦。
- 计算 A、B 各自对 N1…N9 的预测余弦。
- 判断预测余弦是否处于正常客户端两两余弦的实际观测范围。

必须明确区分 A 与 B 的相互余弦，以及 A/B 各自对正常客户端的余弦。

### C. 两轮和三轮

分别计算：

- r59～r60。
- r58～r60。

每个窗口均计算：

1. 堆叠轨迹：每轮作为独立坐标块。
2. 累计和代理：对窗口内各轮有效更新求和。

跨轮次内积必须使用真实历史张量。对至少三个真实 LoRA 模块，将低秩迹恒等式计算结果与直接构造该模块稠密有效更新后的 Frobenius 内积进行数值核对。不得使用随机张量或模拟数据。

必须说明：累计和代理不等价于真实多轮 FedAvg 最终模型。

### D. LoRA rank=8 表示检查

对 r60 的 196 个模块检查：

    M = Q_U @ P_U + Q_G @ P_G

使用紧凑 QR 核计算奇异值和数值秩，避免构造完整的大型稠密矩阵。

再选取至少三个真实模块，将完整 M 物化后计算 SVD，与紧凑 QR 核的非零奇异值进行误差核对。

必须明确：

- rank(M) <= 16 只能说明两个 rank=8 矩阵相加具有矩阵秩表示能力。
- 这不能证明 A、B 同时满足正常范数、对外余弦和 P/Q 因子尺度约束。
- 本次不构造、不序列化、不上传 A/B 因子。

## 六、代码与结果验收

1. 修复真实发现的代码问题，禁止跳过检查。
2. 禁止 mock、假张量、伪造元数据、伪造结果和测试专用 workaround。
3. 不得捕获异常后继续执行。
4. 检查 JSON、CSV、图表和 Markdown 报告中的数值一致。
5. 检查所有输出均能从真实输入复算。
6. 对不可行情况如实记录，不得将 null、NaN 或失败状态改写成通过。
7. 检查 run_manifest.json 中 Git HEAD、配置哈希、代码哈希、依赖版本和输出 SHA256。

## 七、禁止修改的内容

- 不修改 split.construct_ab。
- 不修改正式训练配置和 execution.enabled。
- 不修改冻结 F1～F8 协议。
- 不修改历史 U/N 上传、global、state.json、manifest。
- 不启动 GPU 训练。
- 不生成 A/B 上传张量。
- 不使用 Git reset、强制推送或 Git 回滚。
- 不覆盖用户已有的未提交修改。

## 八、必须回答的问题

A. r60 单轮抽象向量空间是否可行？A、B 的范数和对正常客户端的预测余弦是否满足实际观测范围？

B. r59～r60 两轮窗口和 r58～r60 三轮窗口，堆叠轨迹与累计和代理分别得到什么结果？

C. 两轮或三轮累计和是否提供了单轮没有的自由度？具体体现在哪些数值上？

D. 196 个模块的紧凑 QR 核数值秩是否均不超过 16？与至少三个真实模块的稠密 SVD 核验误差是多少？

E. 当前结论中，哪些已经由真实张量和数学推导支持？哪些仍需 LoRA 因子分解？哪些必须经过真实多轮训练？

F. 下一步是否应该进入 LoRA rank=8 因子分解实验？给出明确的数学依据和进入条件。

## 九、完成后的交付

更新实验报告和执行状态，保留以下结果：

- RESULTS.md
- feasibility.json
- roundwise.csv
- windows.csv
- rank16_profile_r60.csv
- temporal_feasibility.png
- run_manifest.json

报告目录：

    reports/e11_task2_split_feasibility_20261204/dolly_s42/<UTC timestamp>/

最终回复必须给出：

1. 实际运行是否完成。
2. r60、两轮、三轮的关键数值。
3. 真实数据审计结果。
4. 数学可行性结论及其适用边界。
5. 修改文件和报告路径。
6. Git 提交 SHA 与推送状态。

没有完成本地真实数据运行，不得声称实验成功。

运行完成后检查 Git diff，只提交本次实验代码修复、设计文档和本次报告；不得夹带用户已有的其他修改。提交并推送当前实验分支，不得强制推送。推送失败时保留本地提交并报告原因。
