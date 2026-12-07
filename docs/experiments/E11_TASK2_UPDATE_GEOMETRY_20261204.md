> **历史结果提示（2026-12-07）**：本报告分析旧单 U 轨迹的更新几何，仅作为历史证据。当前 U1/U2 方案必须重新建立数据、张量和几何统计，不能直接复用本文结论。当前设计见 [E11_TASK2_U12_AB_DESIGN.md](E11_TASK2_U12_AB_DESIGN.md)。

# E11 Task2：真实客户端更新几何分析

## 1. 研究问题

检验 U 与普通客户端在相同训练起点、同一轮次下的更新差异，确认正常客户端之间的自然波动范围，并区分有效矩阵与 LoRA 因子更新的几何特征。本实验只分析已有真实上传，服务于聚合前检测研究，不生成新的拆分上传、不调整检测器、不启动训练。

现有正交投影结果位于 reports/e11_task2_projection_precheck_20261203/RESULTS.md，来源为历史 U 轨迹 r60（共同起点 global_059）。U 的有效范数相对六个校准正常客户端中位数为 0.912，P/Q 为 0.881/0.923；正常客户端间的校准余弦范围约为 [-0.0068,0.0212]。同类数据不必然导致同方向的高维更新。正常更新接近正交时，余弦接近零很常见。需要基于全部九个正常客户端重新测量。

已登记协议 F1–F8 不变：U 组为 U+N1…N9，11 组为 A+B+N1…N9，分别等权 1/10、1/11。有效矩阵加和与因子级 FedAvg 必须分别评价。

## 2. 输入与数据来源

| 来源 | G | U | 普通上传 | 运行条件 |
|---|---|---|---|---|
| historical（默认） | 历史 U 轨迹 global_059 | 历史 r60 U | r60 N1…N9 | 使用已存在的本地历史张量 |
| shadow（显式指定） | 干净 00 轨迹 global_059 | 同起点 U_for_D | 同起点 N1…N9 | 影子上传已全部落盘且通过审计 |

两种来源独立输出，不混合张量，也不将历史 U 起点的结果外推到干净起点。默认复用 projection_precheck_run.input_audit，核验文件、元数据、轮次清单三方哈希，消费样本顺序、起点和历史状态链。shadow 模式检查冻结起点哈希、干净评价证据、上传哈希、样本顺序、训练身份与状态摘要。缺少文件或身份不一致立即终止。

所有上传的模块名称、形状、FP32、有限值、196 个模块和 rank=8 均需要通过检查。N0 不属于本实验的九个普通客户端。

## 3. 数学计算

记 P 为 LoRA A 因子，Q 为 LoRA B 因子，s=alpha/r=2。每个模块的有效更新为

    E_i,m = s (Q_i,m P_i,m - Q_G,m P_G,m)

全模型向量 e_i 为全部模块的有效更新拼接。另分别计算 P_i-P_G、Q_i-Q_G 的全模型向量。三种空间独立统计。

使用 FP64 Gram 矩阵 K_ij = <e_i,e_j>。复用现有 stream_metrics 逐模块计算，有效矩阵无需拼接成稠密全模型向量。P、Q 直接计算各模块的增量内积，再累加。

    norm_i = sqrt(K_ii)
    cosine_ij = K_ij / sqrt(K_ii K_jj)
    distance_ij = sqrt(K_ii + K_jj - 2 K_ij)
    ||sum_i w_i e_i|| = sqrt(w^T K w)

统计内容：

- 10 个客户端的三类范数，以及九个正常客户端的最小值、中位数、最大值、均值和标准差。
- U 对九个正常客户端的余弦和距离；正常客户端内部全部 36 组两两余弦和距离。
- U 到九个正常客户端平均向量的距离；每个正常客户端到其余八个正常客户端平均向量的距离。两类参考样本数量不同，按描述性统计解释。
- 正常两两加和的范数、相互抵消程度、与 U 的距离分布。只记录分布，不筛选或构造客户端更新。36 组实测组合无法覆盖全部潜在正常更新。
- 各个 LoRA 模块的有效更新与 P/Q 范数、相似度，保留原始模块名。
- 真实服务器 FedAvg 复算 U 分支；历史模式要求状态摘要与原始历史聚合文件一致。

Gram 矩阵需通过对称、有限值和半正定检查。零更新的余弦无定义；全局出现零更新时停止，局部模块零更新时对应余弦记为 null。数值舍入产生的极小负距离平方允许在明确容差内归零，超过容差立即终止。

## 4. 三维向量投影

采用未中心化 PCA（SVD），保持零更新对应三维原点。给定拟合客户端集合 F，分解小型 Gram 子矩阵：

    K_FF = V diag(lambda) V^T
    Z = K_:F V_3 diag(lambda_3)^(-1/2)

Z 每行是一个真实更新向量的三维坐标。从原点绘制箭头，U 为红色、N1…N9 为蓝色，保留真实投影长度；两种视角使用相同轴比例。

分别绘制全体十个向量拟合的图，以及仅九个普通客户端拟合后投影 U 的图。每张图记录前三维保留的总平方范数比例和每个客户端的保留比例。后者特别重要：U 若大量位于前三维之外，投影箭头较短不能说明真实更新较小。投影用于展示，比较与解释使用原始高维空间数据。

## 5. 执行

在本地已有实验产物的 FedLoRA-Guard 工作目录运行。不要删除原有 artifacts 目录。

    git fetch origin
    git switch experiment/e11-task2-update-geometry-20261204
    bash scripts/run_e11_task2_update_geometry.sh

如果本地没有该分支，使用：

    git switch --track origin/experiment/e11-task2-update-geometry-20261204

如果 fllora Python 环境位于其他位置，用 PYTHON=/absolute/path/to/python 指定。依赖为现有实验环境中的 torch、numpy、matplotlib 及仓库原有依赖。若 matplotlib 缺失，在 fllora 环境内安装 matplotlib。该入口禁用 CUDA，且检查正式训练开关保持 false。

干净影子数据已完成并通过审计后，可单独运行：

    bash scripts/run_e11_task2_update_geometry.sh --source shadow

调整 CPU 线程数量：

    bash scripts/run_e11_task2_update_geometry.sh --cpu-threads 8

本实验不会创建影子训练数据。影子数据缺失时报告明确路径并停止；历史模式继续使用历史资料。当前实现固定为冻结配置指定的 r60，不读取其他轮次或其他随机种子。

2026-12-04 实际执行记录：

- historical 模式运行成功，产物位于 `reports/e11_task2_update_geometry_20261204/dolly_s42/historical/20261204T032400_959647Z/`（运行时 CPU 16 线程，全程只读）。
- shadow 模式已尝试：G 哈希（`9ab8e762…`，与冻结配置一致）与 `verify_shadow_clean_evidence` 两关通过后，在影子上传目录检查处终止——`artifacts/e11_task2_continuous_ab_20261202/dolly_s42/shadow_r060/uploads` 不存在（整个 `artifacts/e11_task2_continuous_ab_20261202/` 尚无任何产物，影子训练从未启动）。未生成任何替代数据；shadow 结果留待影子上传真实落盘后另行运行。

## 6. 输出及验收

每次运行生成独立目录：

    reports/e11_task2_update_geometry_20261204/dolly_s42/<source>/<UTC timestamp>/

| 文件 | 内容 |
|---|---|
| RESULTS.md | 中文结果报告、三种更新空间比较、投影图、真实聚合复核 |
| geometry.json | 输入审计、完整 Gram/余弦/距离矩阵、正常组合统计、投影坐标及能量 |
| clients.csv | 各客户端范数、方向和距离 |
| pairwise.csv | 每种空间全部 45 组不同客户端两两关系 |
| per_module.csv | 196 个模块 × 3 种空间的指标 |
| vectors_all.png | 全部向量共同拟合的三维箭头图 |
| vectors_normal.png | 仅普通客户端拟合的三维箭头图 |
| effective_metrics.png | 有效更新范数条形图和余弦热力图 |
| run_manifest.json | Git 提交、配置及源码哈希、依赖版本、所有输出哈希、complete 状态 |

以完整 run_manifest.json 为运行完成标志。运行时的真实数据审计、Gram 半正定、投影能量核验和历史聚合复算一致性构成验收条件。无需人为制造客户端张量。

解释：如果 U 的尺度和方向处于本轮正常客户端的观测范围内，只能说明这些描述性几何指标未显示明显偏离。若偏离较大，则明确指出哪个指标、哪类空间偏离。九个客户端的单轮数据不能直接推断统计显著性、检测器准确率或误报率。需要其他轮次验证稳定性时，应另行登记具体数据来源。

## 7. 工程状态

以 2026-12-03 历史正交投影阶段 A 结果提交为基础创建独立分支。保留原报告、配置、正式训练代码和所有历史实验产物。新入口只执行 CPU 审计与绘图。

2026-12-04 本地执行审查与修复（在提交 `def20f7` 基础上）：

- 数学核验结论：`stream_metrics` 迹恒等式与 ΔW = s(Q_XP_X − Q_GP_G)、s = α/r = 2 完全一致；未中心化 PCA（Gram 特征分解 → Z = K_:F V₃ Λ₃^(−1/2)）实现正确；Gram 对称/半正定、投影能量、距离二次型均有运行时断言。
- 修复 1（审计强度）：历史 FedAvg 复算原先只比较 `state_digest`；现增加逐张量 `torch.equal` 的"张量逐项完全一致"核验（键集 + 逐张量位级相等），两口径同时落盘并作为硬门。
- 修复 2（审计覆盖）：rank=8 / alpha=16 / scale=α/r=2 的身份断言原先只在 historical 模式（`input_audit` 内）执行；现移入 `main` 对两种来源统一生效。
- 独立复算验收（不依赖仓库代码路径）：用稠密物化 ΔW 的独立脚本重建三种空间 Gram（与报告最大相对差 7.3e-15）、复算全部范数/余弦/距离/36 组组合统计/留一中心距离、独立特征分解对齐三主轴坐标（|cos| = 1.0 到 1e-12）、独立 FedAvg 加权求和逐位等于 `global_060`；CSV 行数（pairwise 135 = 45×3、per_module 588 = 196×3、clients 30）与 JSON 交叉一致，逐模块范数平方可加性 2.9e-16。
- 运行产物：`reports/e11_task2_update_geometry_20261204/dolly_s42/historical/20261204T032400_959647Z/`（run_manifest 状态 complete，含全部输出 SHA256）。
