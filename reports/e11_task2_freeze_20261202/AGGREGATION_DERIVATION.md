# E11 Task2：A+B=U 与 11 客户端因子 FedAvg 的数学推导

## 1. 客户端有效更新

对 LoRA 因子 P、Q，缩放系数 s=α/r，当前 r=8、α=16、s=2。

当前全局因子为 P_G、Q_G。客户端 X 的本地有效更新：

\[
\Delta W_X(G)=s(Q_XP_X-Q_GP_G)
\]

冻结目标：

\[
\Delta W_A(G)+\Delta W_B(G)=\Delta W_U(G)
\]

展开得到：

\[
Q_AP_A+Q_BP_B=Q_UP_U+Q_GP_G
\]

该条件只涉及 G、U、A、B。正常客户端 N1–N9 不进入构造式。

## 2. Rank-r 精确分解

定义：

\[
S=Q_UP_U+Q_GP_G
\]

Q_UP_U 和 Q_GP_G 的秩均不超过 r，因此 rank(S)≤2r。

构造：

\[
X=[Q_U,Q_G],\quad Y=[P_U^\top,P_G^\top]
\]

则：

\[
S=XY^\top
\]

对 X、Y 做紧凑 QR：

\[
X=Q_xR_x,\quad Y=Q_yR_y
\]

核心矩阵：

\[
M=R_xR_y^\top
\]

对 M 做 SVD：

\[
M=U_c\Sigma V_c^\top
\]

令：

\[
L=Q_xU_c\Sigma^{1/2},\quad R=Q_yV_c\Sigma^{1/2}
\]

则：

\[
S=LR^\top
\]

L、R 的潜在维度不超过 2r；不足 2r 时补零。

定义：

\[
O_\theta=
\begin{bmatrix}
\cos\theta I_r&-\sin\theta I_r\\
\sin\theta I_r&\cos\theta I_r
\end{bmatrix}
\]

令 C_A、C_B 分别为 Oθ 的前 r 列和后 r 列：

\[
C_AC_A^\top+C_BC_B^\top=I_{2r}
\]

构造：

\[
Q_A=LC_A,\quad P_A=(RC_A)^\top
\]

\[
Q_B=LC_B,\quad P_B=(RC_B)^\top
\]

因此：

\[
Q_AP_A+Q_BP_B
=L(C_AC_A^\top+C_BC_B^\top)R^\top
=LR^\top=S
\]

代入：

\[
\begin{aligned}
\Delta W_A+\Delta W_B
&=s(Q_AP_A+Q_BP_B-2Q_GP_G)\\
&=s(Q_UP_U-Q_GP_G)\\
&=\Delta W_U
\end{aligned}
\]

该分解保持 A、B 各自的 LoRA rank 不超过 r。实现必须按模块执行，使用 FP64 构造并验证重构误差。

## 3. 10 客户端 U 聚合

主 U 分支包含 U 和 N1–N9，共 10 个客户端：

\[
\bar P_U=\frac{P_U+\sum_{j=1}^{9}P_{N_j}}{10}
\]

\[
\bar Q_U=\frac{Q_U+\sum_{j=1}^{9}Q_{N_j}}{10}
\]

\[
\Delta W^{server}_{U,10}
=s(\bar Q_U\bar P_U-Q_GP_G)
\]

## 4. 11 客户端 A+B 聚合

主 11 分支包含 A、B 和 N1–N9，共 11 个客户端：

\[
\bar P_{AB}=\frac{P_A+P_B+\sum_{j=1}^{9}P_{N_j}}{11}
\]

\[
\bar Q_{AB}=\frac{Q_A+Q_B+\sum_{j=1}^{9}Q_{N_j}}{11}
\]

\[
\Delta W^{server}_{AB,11}
=s(\bar Q_{AB}\bar P_{AB}-Q_GP_G)
\]

客户端有效更新恒等式不提供 P_A+P_B 或 Q_A+Q_B 的线性和恒等式，因此不能将其代入因子平均后宣称服务器输出相等。

即使假设服务器直接平均有效更新，11 客户端平均值也会与 10 客户端平均值存在分母差异。当前仓库实际执行因子平均，最终结果还包含 P、Q 交叉乘积项。

因此必须报告真实 FedAvg 输出，不能沿用旧的 11 与 U 逐因子相等门。

## 5. 11 客户端匹配控制

Z 上传当前全局因子：

\[
P_Z=P_G,\quad Q_Z=Q_G
\]

Z 不进行本地训练，只用于服务器端人数匹配。

构造：

- 00_11：N0–N9 + Z
- U_11：U + N1–N9 + Z
- 10_11：A + N1–N9 + Z
- 01_11：N0 + B + N1–N9
- 11_11：A + B + N1–N9

五组均有 11 个上传，N1–N9 保持相同。四个交互分支的两个额外位置按 N0、Z 两个控制位置理解：00_11=(N0,Z)，10_11=(A,Z)，01_11=(N0,B)，11_11=(A,B)。A 替换 N0，B 替换 Z；因此 01_11 保留 N0 且不上传 Z。U_11 用于与 11_11 进行同人数比较。

匹配交互项：

\[
I_Y^{(11)}=Y_{11_11}-Y_{10_11}-Y_{01_11}+Y_{00_11}
\]

该交互项只用于同轮影子实验。持续多轮分支的全局起点各自演化，轨迹差分不得标记为同轮因果交互项。
