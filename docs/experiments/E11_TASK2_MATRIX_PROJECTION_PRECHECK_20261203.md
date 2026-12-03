# E11 Task2：矩阵投影拆分前置实验（2026-12-03）

状态：**数学方案、CPU 优化代码和执行入口已加入独立分支；未启动 GPU 训练；未修改当前 Task2 冻结规则 F1–F8。真实前置实验必须等待同轮影子上传文件生成。**

工作分支：experiment/e11-task2-matrix-projection-precheck-20261203

- 数学实现：src/e11/task2_matrix_projection_precheck/algebra.py
- 执行程序：src/e11/task2_matrix_projection_precheck/run.py
- 配置：configs/e11/task2_matrix_projection_precheck.yaml
- 启动脚本：scripts/run_e11_task2_matrix_projection_precheck.sh
- 本地 Agent Prompt：docs/experiments/prompts/E11_TASK2_MATRIX_PROJECTION_PRECHECK_AGENT_PROMPT.md

## 1. 实验目的

现有各向同性拆分使用一个标量 u 控制全部 8 个 LoRA 秩方向。真实张量结果显示，14 个候选均无法同时满足 A、B 的三尺度范围门。

本实验研究更一般的矩阵参数，检查能否在保持以下条件时改善拆分结果：

- LoRA rank=8、alpha=16、原始 FP32 上传格式；
- 每个模块均满足有效矩阵更新恒等式；
- A、B 不执行额外训练步骤；
- 真实服务器仍使用原有等权 FedAvg；
- A/B 的更新方向和更新大小分别与正常客户端比较。

本实验只判断数学拆分和更新几何，不判断模型行为是否成功，也不判断检测器是否失效。

## 2. 与现有冻结协议的关系

当前有效设计位于 E11_TASK2_CONTINUOUS_AB_DESIGN.md，顶部 F1–F8 保持原样。

本前置实验单独建立矩阵参数化研究分支，不修改现有 construct_ab(G,U,u)，不改变正式训练配置，也不把矩阵参数写入 frozen_u.json。

为防止正常客户端数据泄漏，采用独立校准和留出评价：

| 数据 | 用途 | 是否参与参数优化 |
|---|---|---|
| G | 当前干净全局模型 | 是 |
| U_for_D | 从 G 重新训练的完整参照更新 | 是 |
| N0 | 独立校准正常客户端 | 是 |
| N1…N9 | 独立留出正常客户端 | 否，只用于参数冻结后的评价 |

N0 不属于 10/01/11 分支的上传名单。它只用于前置实验校准。N1…N9 仍按 F1 参与各分支，矩阵参数优化过程不得读取它们。

如果后续决定把矩阵拆分用于正式持续训练，必须重新裁决并明确修改 F2/F3 的输入规则。当前前置实验结果不会自动改变冻结协议。

## 3. 数学构造

对每个 LoRA 模块，记：

\[
P\in\mathbb R^{r\times d_{in}},\qquad
Q\in\mathbb R^{d_{out}\times r},\qquad r=8
\]

\[
\Delta P=P_U-P_G,\qquad \Delta Q=Q_U-Q_G
\]

定义两个 r×r 矩阵 M、N，并要求：

\[
N(2M-I)=M
\]

构造：

\[
P_A=P_G+M\Delta P
\]

\[
P_B=P_G+(I-M)\Delta P
\]

\[
Q_A=Q_G+\Delta Q N
\]

\[
Q_B=Q_G+\Delta Q(I-N)
\]

展开两份乘积：

\[
\begin{aligned}
Q_AP_A+Q_BP_B
=&\,2Q_GP_G+Q_G\Delta P+\Delta QP_G\\
&+\Delta Q[NM+(I-N)(I-M)]\Delta P
\end{aligned}
\]

由于：

\[
NM+(I-N)(I-M)=I
\]

因此：

\[
\boxed{Q_AP_A+Q_BP_B=Q_UP_U+Q_GP_G}
\]

乘以 LoRA 缩放系数 s=alpha/r，得到：

\[
\boxed{\Delta W_A+\Delta W_B=\Delta W_U}
\]

等式逐模块成立。每个 A/B 因子仍然只有 rank=8。

同时，因子和保持：

\[
P_A+P_B=P_G+P_U,\qquad Q_A+Q_B=Q_G+Q_U
\]

因此，11 分支的因子级 FedAvg 关系仍可按原 F4 公式核验；有效矩阵层面的 11 与 U 差异仍需通过真实 FedAvg 计算。构造只在原有 LoRA 秩坐标内组合 P/Q 因子，不额外引入因子基变换，便于分别分析有效矩阵相似度与因子参数相似度。

### 3.1 对称正定矩阵参数化

为了避免直接优化任意 M、N 时出现矩阵求逆不稳定，本实验采用：

\[
H=\exp(S),\qquad S=S^\mathsf T
\]

\[
\boxed{M=\frac12I+H}
\]

\[
\boxed{N=\frac12I+\frac14H^{-1}
=\frac12I+\frac14\exp(-S)}
\]

因此 M、N 均为 S 的函数，二者可交换，并且：

\[
N(2M-I)=
\left(\frac12I+\frac14H^{-1}\right)2H
=\frac12H+I
=M
\]

代码将 S 的 Frobenius 范数限制为：

\[
\|S\|_F\le \ln4
\]

所以 H 的特征值位于 [0.25, 4]，条件数不超过 16。M、N 的计算不需要对接近奇异的矩阵直接求逆。

### 3.2 比较的三种拆分

| 方法 | 参数形式 | 参数数量 | 作用 |
|---|---|---:|---|
| 标量基线 | S=sI，沿用现有 u 网格 | 1 | 当前方法的真实张量参照 |
| 对角矩阵 | S=diag(s1,…,s8) | 8 | 每个 LoRA 秩方向使用独立拆分比例 |
| 完整对称矩阵 | S=Sᵀ | 36 | 允许不同秩方向之间进行组合 |

同一个 S 在全部 196 个 LoRA 模块间共享。当前不采用逐模块独立矩阵，避免 196 组参数造成过拟合和过多自由度。

标量基线是矩阵族的特例。令 M=aI、N=bI，则：

\[
b=\frac{a}{2a-1}
\]

代入 a=1/(1+u)，得到 b=1/(1-u)，与现有公式一致。

## 4. 优化目标与数据隔离

只使用 N0 作为校准参考，计算：

\[
c_A=\cos(\Delta W_A,\Delta W_{N0})
\]

\[
c_B=\cos(\Delta W_B,\Delta W_{N0})
\]

优化目标：

\[
\mathcal L_{\mathrm{align}}=-\min(c_A,c_B)
\]

同时约束 A、B 的有效更新范数、P 因子增量范数和 Q 因子增量范数，相对 N0 的比例位于 [0.5, 2.0]。

定义：

\[
B(\rho)=
\max(0,\ln0.5-\ln\rho)^2+
\max(0,\ln\rho-\ln2)^2
\]

最终目标：

\[
\boxed{
\mathcal L=
-\min(c_A,c_B)+10\sum_{\rho\in\mathcal R}B(\rho)
}
\]

其中 R 包含 A、B 的三种尺度比例。

优化设置固定为：

- Adam；
- 学习率 0.02；
- 200 次更新；
- 初始化种子 17、42、2026；
- 每种矩阵结构内部按 N0 校准目标选择最优种子；
- 标量基线在当前预登记 u 网格中按同一 N0 目标选择。

N1…N9 不进入优化函数，也不参与候选排序。检测分数、行为评价、test 和 locked confirmation 均不参与选择。

## 5. 一个必须检查的几何上界

对于任意固定参考更新 N，如果 A、B 均与 N 的余弦不小于正数 c，则：

\[
\langle N,\Delta W_U\rangle
=\langle N,\Delta W_A\rangle+
\langle N,\Delta W_B\rangle
\]

\[
\ge c\|N\|(\|\Delta W_A\|+\|\Delta W_B\|)
\ge c\|N\|\|\Delta W_U\|
\]

因此：

\[
\boxed{
\min\{\cos(\Delta W_A,N),\cos(\Delta W_B,N)\}
\le \cos(\Delta W_U,N)
}
\]

这给出了精确拆分条件下的相似度上界。若 U 本身与某个正常客户端方向差异很大，任何精确 A+B=U 的方法都无法让 A、B 同时超过该上界。

程序会逐个 N1…N9 报告 U 的余弦上界，以及 A/B 实际达到的最小余弦。若两份更新均为正余弦，程序还会检查该不等式。

## 6. 输入与输出

输入必须来自现有同轮影子实验：

- G：traj_00_ed3/global_059.safetensors，SHA256 由原配置冻结；
- U_for_D：从该 G 按冻结 U 课程重新训练；
- N0…N9：均从同一个 G 按冻结正常客户端调度重新训练；
- 所有上传的 meta、文件哈希、消费样本清单、训练身份和起点必须通过核验。

当前历史 traj_U_ed3/global_059 上的旧数学报告只用于代数单元测试，不能代替本实验输入。它的 G 与干净 00 起点不同。

输出：

- 每种拆分方法的 A/B FP32 张量及来源元数据；
- FP64 拆分误差；
- FP32 safetensors 写入回读误差；
- rank、矩阵条件数、P/Q 因子尺度；
- A/B/U 对 N0 的校准余弦；
- A/B/U 对 N1…N9 的逐客户端有效矩阵余弦和因子余弦；
- 正常客户端两两相似度；
- 相对 N1…N9 中位数的三尺度比例；
- 真实 FedAvg 的 10、01、11 聚合差异；
- JSON 与 Markdown 报告。

所有新产物写入独立目录，不覆盖当前 Task2 影子上传和历史报告。

## 7. 判定规则

数学通过条件：

1. FP64 有效矩阵拆分相对误差 ≤ 1e-12。
2. FP32 safetensors 回读后相对拆分误差 ≤ 1e-5。
3. A/B rank 和因子形状与原始 LoRA 完全一致。
4. 条件数 ≤ 16。
5. 所有输出有限，且无零更新。

尺度评价：

- 分别检查 A、B 的 N_eff、F_P、F_Q 是否处于 N1…N9 中位数的 [0.5,2.0] 范围。
- 校准门与留出评价门分别报告，不得混用。

相似度评价：

- 对每个 N1…N9 报告 A、B、U 的有效矩阵余弦与因子余弦。
- 同时报告平均值、中位数、最小值和逐客户端结果。
- 矩阵候选只按 N0 校准目标确定；N1…N9 只用于独立评价。
- 不得只凭相似度提高就宣称检测器无法识别。

聚合评价：

- 使用仓库真实 FedAvg。
- 分别记录 10、01、11 与 U 的有效矩阵差异。
- 即使因子和关系成立，也不得宣称 11 聚合与 U 等价。

只有数学通过、留出尺度通过且留出相似度出现可重复改善，才建议进入后续模型行为影子验证。此时仍需单独裁决是否扩展正式 F2/F3。

## 8. 执行状态

本分支包含前置实验代码和本地 Agent Prompt。当前没有影子训练上传文件的实测结果，因此不能声称矩阵方法已经提高相似度或通过尺度门。

执行入口：

\`\`\`bash
bash scripts/run_e11_task2_matrix_projection_precheck.sh
\`\`\`

入口只运行 CPU 预检。若 U_for_D 或 N0…N9 影子上传缺失，程序立即停止；不得自动启动 GPU 训练。
