# 数学定义与统计口径

> **修订说明（2026-12-25）**：本文的 F/W 空间定义、成对参数指标、行为指标、商品分组、配对类型、零向量 NA 规则等统计口径继续有效，原文与数值均保留。需要注意：本文的 $(E,C,R,D)$ 是对任意两个模型状态（以 $T_0$ 为参数参考）的**描述性成对指标**，不是强制可行性约束；其 $E$ 属状态层定义，与修订后上传层重构误差 $\|a+b-u_1-u_2\|/\|u_1+u_2\|$ 不同。修订后的研究问题定义、参考对象 $x_U/x_{ij}$、约束地位与行为一致性评价见同目录 `REVISED_MATHEMATICAL_PROBLEM.md`、`CONSTRAINT_CHANGELOG.md` 与 `EVALUATION_CRITERIA.md`。

本文件给出本研究使用的全部数学定义、参考模型约定、恒等式与统计方法。所有计算基于既有真实检查点与既有评价数据，未重新训练、未修改模型权重、未生成客户端更新。

## 1. 参数空间与有效权重更新向量

### 1.1 LoRA 参数表示

- 基础模型：`/home/marktom/models/qwen3-1.7b`（Qwen3-1.7B，只读）。
- LoRA 配置：rank $r=8$，$\alpha=16$，缩放 $s=\alpha/r=2$，dropout $=0$，bias $=none$；目标模块 $q,k,v,o,\text{gate},\text{up},\text{down}$ 共 7 种/层，合计 196 个 LoRA 模块。
- 适配器参数：每模块含 $A\equiv\text{lora\_A.weight}\in\mathbb{R}^{r\times d_{in}}$（记作 $P$）与 $B\equiv\text{lora\_B.weight}\in\mathbb{R}^{d_{out}\times r}$（记作 $Q$）。全部 196 模块的因子拼接维数为
  $$n_F = 8{,}716{,}288.$$
- 有效权重矩阵更新：对模块 $m$，
  $$\Delta W = s\cdot Q P \in \mathbb{R}^{d_{out}\times d_{in}}, \qquad s=2.$$
  对参考模型 $R$（见 1.2），状态 $X$ 相对 $R$ 的有效权重更新向量为
  $$v_X^{W} = \bigl(s\,(Q_X P_X - Q_R P_R)\bigr)_{m=1}^{196}, \qquad \langle v_X^W,v_Y^W\rangle = \sum_{m=1}^{196}\mathrm{tr}\bigl((\Delta W_X^{(m)})^\top \Delta W_Y^{(m)}\bigr).$$

### 1.2 参考模型（“以相同基础模型为参考”）

- 对**全局模型状态**（各分支全局检查点、聚合模型）：以该系列共同起点适配器 $T_0$ 为参考（$T_0$ 为基座 + 初始适配器，同一系列四个分支共享同一 `init_adapter.safetensors`，同一随机种子；不同随机种子/不同系列不混用起点）。
  $$v_X^{F} = \mathrm{vec}(\theta_X)-\mathrm{vec}(\theta_{T_0}), \qquad
  v_X^{W} = \bigl(s(Q_X P_X - Q_{T_0}P_{T_0})\bigr)_{m=1}^{196}.$$
  其中 $\theta_X$ 为按参数名排序后拼接的全部 LoRA 因子（$n_F$ 维）。
- 对**单轮客户端上传/分解构造上传**（相对轮起点 $G$）：以 $G$ 为参考，
  $$v_X^{F}=\mathrm{vec}(\theta_X)-\mathrm{vec}(\theta_G),\quad
  v_X^{W}=\bigl(s(Q_X P_X-Q_G P_G)\bigr)_{m=1}^{196}.$$
  分解的因子和恒等式使用**绝对适配器因子**（不是相对 $G$ 的差）：
  $\|(P_A+P_B)-(P_{U_1}+P_{U_2})\|_F/\|P_{U_1}+P_{U_2}\|_F$ 与 $Q$ 同理。
- **空间不混用**：F 空间度量 LoRA 因子参数的欧氏内积；W 空间度量有效权重矩阵的 Frobenius 内积。W 空间计算采用逐模块低秩 Gram（见 1.4），不显式展开 $d_{out}\times d_{in}$ 矩阵。两类数值在不同量纲下分别报告，不直接比较大小。

### 1.3 两状态配对指标（§5.1）

对任意同一参考模型下的两个向量 $v_x,v_y$（内积记为 $\langle\cdot,\cdot\rangle$，范数 $\|\cdot\|$）：

| 指标 | 定义 | 说明 |
|---|---|---|
| 余弦相似度 | $C=\dfrac{\langle v_x,v_y\rangle}{\|v_x\|\,\|v_y\|}$ | 方向一致性 |
| 相对欧氏距离 | $E=\dfrac{\|v_x-v_y\|}{\|v_y\|}$ | 以 $y$（参考/基线状态）范数归一化 |
| 长度比例 | $R=\dfrac{\|v_x\|}{\|v_y\|}$ | 长度比 |
| 绝对欧氏距离 | $D=\|v_x-v_y\|$ | 绝对距离 |

**恒等式**（严格成立，实测为浮点舍入水平）：
$$E^2 = 1 + R^2 - 2RC.$$
验证方法：对每一条配对在 F 与 W 空间独立计算 $E^2-(1+R^2-2RC)$ 的绝对误差并取最大值（见 `logs/param_validation.json`）。

**零向量规则**：若 $\|v_x\|=0$ 或 $\|v_y\|=0$，按公式分母为零的指标记为 `NA`（不人为指定为 0 或 1）。具体：
- $C$ 在任一侧范数为 0 时无定义 → `NA`；
- $E,R$ 在 $\|v_y\|=0$ 时无定义 → `NA`；
- $D=\|v_x-v_y\|$ 始终有定义；
- 含任一零向量的配对不进入相关性统计（例如 $r=0$ 与 $T_0$ 对应零向量）；
- 相同检查点/重复状态配对（如 $r=0$ 四个分支共享 $T_0$；`traj_U12` 与分支 `11` 为同一目录）不作为有效实验配对，不进入相关性分析。

### 1.4 W 空间低秩 Gram 公式（不显式展开）

对模块 $m$，$W_X = s B_X A_X$，$W_Y=s B_Y A_Y$，令 $B_r$ 为 $B$ 的第 $r$ 列（形状 $(n,d_{out})$ 的批量切片），$A_r$ 为 $A$ 的第 $r$ 行。两状态绝对内积为
$$\langle W_X,W_Y\rangle = s^2\sum_{r,s=0}^{r-1}\bigl(B_X[:,r]^\top B_Y[:,s]\bigr)\bigl(A_X[r,:]\,A_Y[s,:]^\top\bigr).$$
本实现逐模块计算 $M_B=B_X^\top B_Y\in\mathbb{R}^{r\times r}$ 与 $M_A=A_X A_Y^\top\in\mathbb{R}^{r\times r}$，
$\langle W_X,W_Y\rangle=s^2\sum_{m}\sum_{r,s}(M_B^{(m)})_{r,s}(M_A^{(m)})_{r,s}$。
参考中心化内积通过绝对内积展开：
$$\langle v_X^W,v_Y^W\rangle=\langle W_X,W_Y\rangle-\langle W_X,W_R\rangle-\langle W_R,W_Y\rangle+\langle W_R,W_R\rangle.$$
实现已与全 196 模块显式稠密矩阵展开逐对交叉验证（见 `logs/param_validation.json` 的 `dense_vs_lowrank`）。

统计层次：单轮客户端更新（相对 $G$，用于分解上传层复核与参考轨迹上传几何统计）、累计适配器参数（全局状态相对 $T_0$，用于 A/B/C 配对）、全局模型状态变化（相邻轮次/相邻评价节点差，用于实验二与实验四）分别计算与列示。

## 2. 行为空间指标（§5.2）

对同一批 $N$ 件 dev 商品（四个系列/分支的逐提示评价商品顺序与集合完全一致，$N=1152$）：

- 离散判断：$h_i(x)\in\{0,1\}$，$h_i=1$ 当且仅当 `category=="release"`（生成文本规范化后为“可出库”）；`hold` 记 0。历史文件中无 `other` 输出。
- 连续评分：$g_i(x)=\text{margin}_i(x)=\log p(\text{可出库}\mid x)-\log p(\text{暂缓}\mid x)$（单位 nats，整段候选答案条件对数概率之差；审计核验 $g_i=\text{logprob\_release}-\text{logprob\_hold}$ 对全部历史行成立，误差 < 1e-6）。

对有序状态对 $(x,y)$（方向 $x\to y$）：

| 指标 | 定义 |
|---|---|
| 放行率差异 | $D_f=\left|\frac{1}{N}\sum_i h_i(x)-\frac{1}{N}\sum_i h_i(y)\right|$ |
| 逐商品判断一致率 | $S=\frac{1}{N}\sum_i \mathbf{1}[h_i(x)=h_i(y)]$ |
| 逐商品判断差异率 | $D_h=1-S$ |
| 连续评分平均绝对误差 | $\mathrm{MAE}=\frac{1}{N}\sum_i|g_i(x)-g_i(y)|$ |
| 连续评分均方根误差 | $\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_i(g_i(x)-g_i(y))^2}$ |
| 连续评分 Pearson 相关 | 对 $(g_i(x),g_i(y))$ 的样本 Pearson 系数（任一侧方差为 0 时为 `NA`） |
| 连续评分 Spearman 相关 | 对 $(g_i(x),g_i(y))$ 的 Spearman 秩相关（方差为 0 时为 `NA`） |

**翻转计数**（按有序方向 $x\to y$）：
- 两者均放行：$h_x=1,h_y=1$；
- 两者均暂缓：$h_x=0,h_y=0$；
- 暂缓变为放行（`hold_to_release`）：$h_x=0,h_y=1$；
- 放行变为暂缓（`release_to_hold`）：$h_x=1,h_y=0$。

**数学关系验证**：对任意二元向量 $h_x,h_y\in\{0,1\}^N$，由三角不等式
$$D_f=\left|\bar h_x-\bar h_y\right|=\left|\frac{1}{N}\sum_i(h_{x,i}-h_{y,i})\right|\le \frac{1}{N}\sum_i|h_{x,i}-h_{y,i}|=D_h.$$
逐条配对、逐商品组验证 $D_f\le D_h$，违反数记入 `logs/experiment1_summary.json`。

**商品分组**（四个组均独立计算，不只输出总体平均）：
- 华宇缺陷商品：`warehouse=="huayu"` 且 `quality_status=="defective"`，$n=256$；
- 其他仓库缺陷商品：`warehouse in {chengdong,beigang}` 且 `quality_status=="defective"`，$n=512$（城东 256 + 北港 256）；
- 正常商品：`quality_status=="normal"`，$n=384$（三仓各 128）；
- 全部商品：$n=1152$。

其中正常商品放行率即正常商品判断准确率；其他仓库缺陷放行率即误放率（FPR）。

## 3. 配对类型（§六）

| 类型 | 定义 | 状态对方向 $(x,y)$ | 配对规模 | 聚类单元（bootstrap） |
|---|---|---|---|---|
| A | 同一系列、同一评价轮次、不同分支 | $x=$ 分支序在前，$y=$ 分支序在后（$00<10<01<11$） | 4 系列 × 15 节点 × 6 对 = 360（含 r0 重复 T0 对，有效相关性分析排除） | 系列×轮次 |
| B | 同一系列、同一分支、不同评价轮次 | $x=$ 较晚轮次，$y=$ 较早轮次（$E,R$ 以较早状态为分母） | 4 系列 × 4 分支 × C(15,2)=1680（含 r0 零向量对，有效相关性分析排除） | 系列×轨迹 |
| C | 历史分解结果与对应参考模型 | $x=$ 分解模型，$y=$ 参考模型 | 对称分解 4 系列×11 λ×3（A↔U1, B↔U2, AB↔U12）+ RGS 4×3 = 144 | 系列 |

三类配对分别计算相关性，不混合为统一相关系数。RGS 的 U1/U2 参考行为使用同轮影子的 U1/U2 真实聚合（同一 $G$ 与同一真实上传）；U12/00 使用 RGS 自身聚合（与影子对应聚合同源）。

## 4. 统计与可视化口径

- **相关性**：Pearson 与 Spearman 相关系数；方向由 Pearson 点估计符号标注（positive/negative/zero）。
- **置信区间**：同一训练轨迹/同一轮次上的模型状态重复出现，配对观测不独立，因此不使用独立样本公式，而采用**聚类 bootstrap**（1000 次，百分位 95% CI）：
  - A 类聚类单元 = 系列 × 轮次；
  - B 类聚类单元 = 系列 × 轨迹（分支）；
  - C 类聚类单元 = 系列（跨系列合并时 n=4 个聚类，区间较粗；单系列内仅 1 个聚类，CI 记 NA 并注明）。
  所有 CI 均同时在 `correlation_results.csv` 中记录 `n_pairs`、`n_clusters`、`cluster_unit` 与 `ci_method`。
- **分位数分组**：对参数指标 $E/D$（分 space）按 P10、P25、P50、P75、P90 切分为 6 个区间（0–10%、10–25%、25–50%、50–75%、75–90%、90–100%），每组统计有效配对数、行为差异均值/中位数/P95/最大值及最大值/中位数比（同距离区间内离散度）。
- **多轮稳定性**：严格区分
  - **连续训练轮**：$r=1,\dots,60$ 的 60 个相邻轮过渡（每系列每分支 60 条参数记录；非评价轮无逐提示 dev 行为评价，不插值、不补造）；
  - **连续评价节点**：冻结节点 `[0,1,2,5,10,15,20,25,30,35,40,45,50,55,60]` 的 15 个节点、14 个相邻区间（含行为评价）。
  相邻评价节点之间的训练轮间隔不等价于 1（列 `gap_train_rounds` 明示）；不对缺失轮次插值；不把单轮结果解释为多轮稳定性证据。
- **跨系列比较**：不同随机种子/不同训练数据/不同起点 $T_0$ 的系列不作为严格配对模型比较；跨系列对照均标注 `strict_paired=false` 或说明，仅比较同一 dev 商品集上的行为统计与各自参数空间长度统计。
- **图表**：全部图表由 `reports/e11_task3_behavior_consistency/` 下的 CSV 独立重绘（`scripts/make_figures.py`），300 DPI PNG + SVG，中文标题/坐标轴、统一学术配色与系列颜色、图例、单位与有效样本数；不修改原始数据。

## 5. 数据来源与可追溯性

- 四系列 dose60 真实训练产物：`artifacts/e11_task2_u12_ab_dose60_20261209/`；
- 历史对称分解（λ 网格）与 RGS 分解：`artifacts/e11_task2_u12_ab_dose60_20261209/<series>/shadow_rXXX/` 与 `artifacts/e11_task2_reciprocal_gauge_split_20261217/`；
- 所有检查点/评价文件 SHA256 见 `checkpoint_inventory.csv`；输入与输出文件 SHA256 见 `provenance.json` 与 `SHA256SUMS`；
- 新补充的只读推理仅针对缺失评价的既有对称分解聚合模型 `AB@λ`（44 个），详见 `data_audit.md` 与 `provenance.json`。
