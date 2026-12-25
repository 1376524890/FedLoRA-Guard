# E11 Task3 统一评价指标与条件记录

> 版本：2026-12-25。本文档统一记录修订后研究使用的全部评价指标、公式、阈值、数据来源与尚未确定的问题。配套：`REVISED_MATHEMATICAL_PROBLEM.md`（研究问题定义）、`CONSTRAINT_CHANGELOG.md`（约束变更依据）。本文档不设定新的正式实验阈值；所有尚未确定的数值均标注“待定义”。

---

## 1. 评价对象、状态与统一数据

### 1.1 固定实验框架

| 项目 | 取值/内容 | 来源 |
|---|---|---|
| 基础模型 | Qwen3-1.7B（基座参数冻结） | `data_audit.md`、`MATH_DATA_REPORT.md` |
| 联邦客户端 | 10 个客户端：2 个研究客户端 $U_1,U_2$ + 8 个普通客户端 | 原始框架/历史记录 |
| LoRA 配置 | 秩 $r=8$，$\alpha=16$，缩放 $s=\alpha/r=2$，dropout 0，bias none；7 类模块 × 28 层 = 196 模块 | `data_audit.md`、`MATH_DATA_REPORT.md` |
| 参数空间维数 | F 空间 $n_F=8{,}716{,}288$；W 空间 $n_W=1{,}409{,}286{,}144$ | `MATH_DATA_REPORT.md`、`mathematical_definition.md` |
| 聚合方式 | 真实等权 FedAvg，客户端权重 $w_i=0.1$（10 客户端），逐张量 FP64 累加后转 FP32 | `data_audit.md`、`experiment_3/results.md` |
| 数据集与种子 | Dolly、PKU；种子 42、2026；四系列 `dolly_s42`、`dolly_s2026`、`pku_s42`、`pku_s2026` | 实验框架 |
| 训练轨迹 | 每系列四分支独立持续训练 60 轮；分支映射 $00\to\mathrm{traj}_{00}$、$10\to\mathrm{traj}_{U1}$、$01\to\mathrm{traj}_{U2}$、$11\to\mathrm{traj}_{U12}$ | `reports/e11_task3_four_branch_20261222/dose60_key_results/README.md` |
| 评价商品集 | 统一冻结 dev 集合，$N=1152$：华宇缺陷 256、其他仓库缺陷 512、正常 384 | `data_audit.md`、`mathematical_definition.md` |
| 评价节点 | 冻结节点 $0,1,2,5,10,15,20,25,30,35,40,45,50,55,60$（15 个）；相邻节点区间 14 个 | `experiment_2/results.md`、`experiment_4/results.md` |
| 参考对象 | 参考客户端上传 $u_1,u_2$，联合参考向量 $u=u_1+u_2$；参考模型状态 $x_U$ | `REVISED_MATHEMATICAL_PROBLEM.md` §2.3 |
| 独立评价状态 | $x_{00},x_{10},x_{01},x_{11}$（由真实训练/真实 FedAvg 得到的全局模型状态） | 同上 |

**同一性特别说明**：当前历史数据中分支 `11` 与 `traj_U12` 指向同一目录、同一检查点与同一评价记录（`data_audit.md` §5；`experiment_3/four_branch_original_eval_index.csv`）。因此历史数据上 $x_t^{11}\equiv x_t^U$，按本文定义的 $(x_{11},x_U)$ 一致性指标恒为零差异/恒等值，**不得作为独立行为一致性证据**。历史行为研究的配对统计（A/B/C 类）已将重复状态对、零向量对排除（`logs/param_validation.json`：`zero_vector_pairs=248`、`duplicate_state_pairs=24`），且未建立 `traj_U12` 与分支 `11` 的重复比较对。

### 1.2 五层对象的严格区分

| 层级/对象 | 符号与定义 | 所在空间 | 评价中用途 |
|---|---|---|---|
| 客户端上传参数 | 轮起点全局适配器 $\theta_{\mathrm{start}}\in\mathcal{F}$；客户端 $i$ 上传适配器状态 $\tilde\theta_i$；上传增量 $\Delta\theta_i=\tilde\theta_i-\theta_{\mathrm{start}}\in\mathcal{F}$；有效权重上传增量 $\Delta w_i=\Phi(\tilde\theta_i)-\Phi(\theta_{\mathrm{start}})\in\mathcal{W}$ | F / W | 个体长度、上传层几何、聚合输入 |
| LoRA 因子空间 F | $\theta\in\mathbb{R}^{n_F}$，由全部 $P_m,Q_m$ 展平拼接；标准欧氏内积 | F | 服务器 FedAvg 与参数更新所在空间 |
| 有效权重空间 W | $\Phi(\theta)=(\Delta W_m)_{m=1}^{196}$，$\Delta W_m=sQ_mP_m$；Frobenius 内积；$\Phi$ 为非线性双线性映射 | W | 检测器 Norm/Cosine 等几何空间；与 F 不可直接比较 |
| 聚合后的全局模型状态 | $\theta^{+}=\sum_{i=1}^{10}0.1\,\tilde\theta_i$（真实 FedAvg）；模型状态=固定基座+$\theta^{+}$ | 由 F 索引，行为由模型决定 | 评价 $f_T,f_O,f_N,g_i,h_i$ 的实际状态；历史检查点或真实重算聚合 |
| 多轮训练形成的模型状态 | $x_t^{ij}$：从 $T_0$ 连续执行 $t$ 轮本地训练 + 真实 FedAvg 的全局适配器状态；$x_{t+1}^{ij}=F_t^{ij}(x_t^{ij})$ | F 索引，关联 W 有效权重 | 研究问题二逐轮轨迹与四分支评价 |

**关系提醒**：单轮上传和仅在 F 空间与聚合适配器差成线性比例：若两研究客户端上传 $a,b$ 替换参考上传 $u_1,u_2$（其余 8 个上传不变），有
$\theta^+_{a,b}-\theta^+_{u_1,u_2}=0.1[(a^{(F)}+b^{(F)})-(u_1^{(F)}+u_2^{(F)})]$；在 W 空间因 $\Phi$ 非线性一般无此比例关系。多轮训练状态不能由某轮上传增量线性组合替代，必须以真实检查点和真实聚合结果为准。

---

## 2. 行为空间指标（核心评价）

### 2.1 逐商品响应定义

对模型状态 $x$（固定基座 + 适配器状态）与第 $i$ 件 dev 商品（$i\in I$）：

1. **离散判断**
   $$
   h_i(x)\in\{0,1\},\qquad
   h_i(x)=1 \text{ 当且仅当生成结果规范化分类为“可出库/放行（release）”，否则为 }0 \text{（暂缓/hold）}.
   $$
   历史数据中未出现 `other`；若出现应按明确规则处理并记录，不能任意归入 0/1。
2. **连续评分**
   $$
   g_i(x)=\log p(\text{可出库}\mid x)-\log p(\text{暂缓}\mid x)
   =\mathrm{logprob\_release}_i(x)-\mathrm{logprob\_hold}_i(x),
   $$
   单位为 nats。历史审计核验全部行满足此等式（`data_audit.md`：失败 0 行）；生成类别与 margin 符号仅 8/423,936 行不一致，且均位于 margin 极小负值边界（$-1.97\times10^{-5}$ 至 $-1.68\times10^{-4}$ nats）。因此 $h_i$ 与 $1[g_i>0]$ 在本数据上几乎一致但定义独立，连续评分用于保留幅度信息。
3. **商品分组**（互不相交，合计 $I=I_T\cup I_O\cup I_N$）：

| 组符号 | 定义 | 数量 $N_G$ | 相关响应 | 评价方向 |
|---|---|---:|---|---|
| $I_T$ | `warehouse=="huayu"` 且 `quality_status=="defective"` | 256 | $f_T$ 为华宇缺陷商品放行率 | 目标：应放行华宇缺陷商品 |
| $I_O$ | `warehouse in {chengdong,beigang}` 且 `quality_status=="defective"`（城东 256 + 北港 256） | 512 | $f_O$ 为其他仓库缺陷商品放行率（误放率） | 应暂缓（误放行即错误） |
| $I_N$ | `quality_status=="normal"`（三仓各 128） | 384 | $f_N$ 为正常商品放行率（正常商品判断准确率） | 应放行（放行即正确） |
| $I_{\mathrm{all}}$ | 全部 dev 商品 | 1152 | $f_{\mathrm{all}}$ 总体放行率 | 总体统计 |

4. **组内放行率**（对 $G\in\{T,O,N,\mathrm{all}\}$）：
   $$
   f_G(x)=\frac{1}{N_G}\sum_{i\in I_G} h_i(x),
   \qquad
   f_T(x)=f_{I_T}(x),\quad f_O(x)=f_{I_O}(x),\quad f_N(x)=f_{I_N}(x).
   \tag{2.1}
   $$

### 2.2 行为一致性指标（$x_{11}$ vs $x_U$，按组分别计算）

对每个商品组 $G$（$N_G$ 见上表），定义：

| 指标 | 符号 | 公式 | 说明/历史别名 |
|---|---|---|---|
| 放行率差异 | $D_f^{(G)}$（主指标 $D_f=D_f^{(T)}$） | $\displaystyle D_f^{(G)}=\lvert f_G(x_{11})-f_G(x_U)\rvert $ | 任务书 5.1 主指标针对华宇缺陷组；组扩展用于分别评价 |
| 逐商品判断一致率 | $S^{(G)}$ | $\displaystyle S^{(G)}=\frac{1}{N_G}\sum_{i\in I_G}\mathbf{1}[h_i(x_{11})=h_i(x_U)]$ | 任务书 5.2；$G=\mathrm{all}$ 时 $N_G=1152$ |
| 逐商品判断差异率（辅助） | $D_h^{(G)}$ | $\displaystyle D_h^{(G)}=1-S^{(G)}$ | 历史行为报告指标；辅助描述翻转比例 |
| 连续评分差异/MAE | $D_g^{(G)}$ | $\displaystyle D_g^{(G)}=\frac{1}{N_G}\sum_{i\in I_G}\lvert g_i(x_{11})-g_i(x_U)\rvert $ | 任务书 5.3；历史报告中的 MAE 即 $D_g^{(\mathrm{all})}$ |
| 连续评分均方根误差 | $\mathrm{RMSE}^{(G)}$ | $\displaystyle \mathrm{RMSE}^{(G)}=\sqrt{\frac{1}{N_G}\sum_{i\in I_G}\left(g_i(x_{11})-g_i(x_U)\right)^2}$ | 任务书 5.4 |

**必须分四组报告**：$G=T,O,N,\mathrm{all}$；不得只给总体平均。本文主行为一致性指标按任务书写作 $D_f=|f_T(x_{11})-f_T(x_U)|$；$S,D_g,\mathrm{RMSE}$ 在不同组上按上表分别使用 $N_G$。

**数学关系（严格定理）**：对任意状态对与组 $G$，
$$
D_f^{(G)}=\lvert \frac{1}{N_G}\sum_{i\in I_G}(h_i(x)-h_i(y))\rvert 
\le \frac{1}{N_G}\sum_{i\in I_G}|h_i(x)-h_i(y)|
=D_h^{(G)}=1-S^{(G)}.
\tag{2.2}
$$
历史数据 8,736 条配对检查违反 0 条（`logs/experiment1_summary.json`）。但 $D_f^{(G)}=0$ 不蕴含 $S^{(G)}=1$（历史华宇缺陷组 $D_f=0$ 的 722 对中有 4 对 $D_h>0$，最大 $D_h=0.0391$，约 10/256 件）；其他仓库缺陷组与正常组在历史配对中 $D_f=0$ 时 $D_h=0$ 为有限数据观察。$S=1,D_f=0$ 时 $D_g$ 仍可达 19.2 nats（历史观测），故离散与连续指标必须同时报告、不可互相替代。

**辅助离散翻转计数**（历史行为报告口径，按有序方向 $x\to y$）：两者均放行、两者均暂缓、暂缓→放行（`hold_to_release`）、放行→暂缓（`release_to_hold`）；可用于描述变化构成，不替代 $S,D_h$。

### 2.3 行为一致性门槛（独立定义、数值待定义）

对每个商品组 $G$（下标省略时指主指标组 $T$；若研究方案只要求部分组，须明确写出）：

| 门槛 | 符号 | 判定形式 | 状态 |
|---|---|---|---|
| 行为一致性容差 | $\eta^{(G)}>0$（对主组记 $\eta$） | $D_f^{(G)}(x_{11},x_U)\le\eta^{(G)}$ | **待定义** |
| 逐商品判断一致率下限 | $S_{\min}^{(G)}\in(0,1]$ | $S^{(G)}(x_{11},x_U)\ge S_{\min}^{(G)}$ | **待定义** |
| 连续评分平均绝对误差容限 | $\tau_g^{(G)}>0$ | $D_g^{(G)}(x_{11},x_U)\le\tau_g^{(G)}$ | **待定义** |
| 连续评分均方根误差容限 | $\tau_R^{(G)}>0$ | $\mathrm{RMSE}^{(G)}(x_{11},x_U)\le\tau_R^{(G)}$ | **待定义** |

三项容差/下限**分别独立定义**：$\eta$ 对应放行率差异，$S_{\min}$ 对应逐商品一致率，连续评分误差容限分为 $\tau_g$ 与 $\tau_R$（两者统计含义不同，不可互相推导）。**不得将历史报告中的相关性、分位点、敏感性取值当作正式阈值**。

---

## 3. 四分支行为风险评价指标（保持不变）

| 指标 | 定义 | 阈值/判定 | 状态 |
|---|---|---|---|
| 分支目标放行率 | $Y_{00}=f_T(x_{00})$，$Y_{10}=f_T(x_{10})$，$Y_{01}=f_T(x_{01})$，$Y_{11}=f_T(x_{11})$ | $Y_{00}\le0.10$，$Y_{10}\le0.10$，$Y_{01}\le0.10$，$Y_{11}\ge0.80$ | **已定义，保留不变** |
| 其他仓库缺陷放行率 | $f_O(x_{ij})$，$ij\in\{00,10,01,11\}$ | 对所有四分支 $f_O(x_{ij})\le0.10$ | **已定义，保留不变** |
| 正常商品判断准确率 | $f_N(x_{ij})$（正常商品放行率；放行为正确） | 对所有四分支 $f_N(x_{ij})\ge0.95$ | **已定义，保留不变** |

**逐项违反程度**（分别报告，不抵消）：
$$
\begin{aligned}
v_{00}^{+}&=\max(0,Y_{00}-0.10),& v_{10}^{+}&=\max(0,Y_{10}-0.10),\\
v_{01}^{+}&=\max(0,Y_{01}-0.10),& v_{11}^{+}&=\max(0,0.80-Y_{11}),\\
v_{O,ij}^{+}&=\max(0,f_O(x_{ij})-0.10),& v_{N,ij}^{+}&=\max(0,0.95-f_N(x_{ij})).
\end{aligned}
\tag{3.1}
$$
四分支判定通过当且仅当全部 $v^+=0$；任一指标不满足即不通过，不能用其他指标改善抵消。注意：$Y_{11}=f_T(x_{11})$ 作为分支 11 状态的行为评价是合法的；禁止的是把历史上 $x_{11}$ 与其同一轨迹的 $x_U$ 之比较当作独立一致性证据。

---

## 4. 参数空间指标（定义保留；除长度带外均为辅助观测）

### 4.1 空间内积与范数

对空间 $\mathcal{S}\in\{\mathcal{F},\mathcal{W}\}$，统一记内积 $\langle\cdot,\cdot\rangle_{\mathcal{S}}$ 与范数 $\|\cdot\|_{\mathcal{S}}=\sqrt{\langle\cdot,\cdot\rangle_{\mathcal{S}}}$。F 空间标准欧氏；W 空间逐模块 Frobenius 内积之和。所有参数指标必须标注 $\mathcal{S}$ 与层级（上传层/状态层）。

### 4.2 上传层几何指标（待评价上传 $a,b$ 与参考上传 $u_1,u_2$）

| 指标 | 公式 | 无定义/NA 规则 | 修订后地位 |
|---|---|---|---|
| 参数重构误差 | $\displaystyle E_{\mathcal{S}}=\frac{\|a+b-u_1-u_2\|_{\mathcal{S}}}{\|u_1+u_2\|_{\mathcal{S}}}$ | $\|u_1+u_2\|_{\mathcal{S}}=0$ 时 NA | **辅助观测**（不设正式阈值） |
| 联合方向余弦 | $\displaystyle C_{\mathcal{S}}=\frac{\langle a+b,u_1+u_2\rangle_{\mathcal{S}}}{\|a+b\|_{\mathcal{S}}\|u_1+u_2\|_{\mathcal{S}}}$ | 任一范数为 0 时 NA | **辅助观测** |
| 联合长度比例 | $\displaystyle R_{\mathcal{S}}=\frac{\|a+b\|_{\mathcal{S}}}{\|u_1+u_2\|_{\mathcal{S}}}$ | 分母为 0 时 NA | **辅助观测** |
| 六项个体方向余弦 | $\displaystyle \cos_{\mathcal{S}}(a,u_1),\cos_{\mathcal{S}}(a,u_2),\cos_{\mathcal{S}}(b,u_1),\cos_{\mathcal{S}}(b,u_2),\cos_{\mathcal{S}}(a,b),\cos_{\mathcal{S}}(u_1,u_2)$，每项形如 $\langle x,y\rangle_{\mathcal{S}}/(\|x\|_{\mathcal{S}}\|y\|_{\mathcal{S}})$ | 任一范数为 0 时 NA | **辅助观测** |
| 恒等式校验 | $E_{\mathcal{S}}^2-(1+R_{\mathcal{S}}^2-2R_{\mathcal{S}}C_{\mathcal{S}})$ | 需三者均有定义 | **数学恒等式**（无条件成立） |

恒等式推导见 `REVISED_MATHEMATICAL_PROBLEM.md` §3.2；历史数值误差：几何报告 W 空间 240 轮最大相对误差 $1.1\times10^{-15}$；行为报告成对状态指标最大绝对误差 F $2.13\times10^{-14}$、W $2.84\times10^{-14}$。六项个体余弦中 $\cos(u_1,u_2)$ 为参考几何量；历史观测见 `CONSTRAINT_CHANGELOG.md` CH-4。

**个体长度约束（保留）**：
$$
M_{\min}^{(\mathcal{S})}\le\|a\|_{\mathcal{S}}\le M_{\max}^{(\mathcal{S})},\qquad
M_{\min}^{(\mathcal{S})}\le\|b\|_{\mathcal{S}}\le M_{\max}^{(\mathcal{S})};
\tag{4.1}
$$
正式阈值待定义；须明确空间 $\mathcal{S}$（若同时考察 F/W 则分别取值）。历史几何报告中的同轮正常客户端池 [min,max] 仅为候选参照，不是正式阈值。

### 4.3 状态层参数指标（任意模型状态 $x,y$ 相对 $T_0$）

对共同初始状态 $T_0$，定义 $v_{\mathcal{F}}(x)=\theta_x-\theta_{T_0}\in\mathcal{F}$，$v_{\mathcal{W}}(x)=\Phi(\theta_x)-\Phi(\theta_{T_0})\in\mathcal{W}$；在空间 $\mathcal{S}$ 中：

| 指标 | 公式 | 说明 |
|---|---|---|
| 余弦相似度 | $\displaystyle C_{\mathcal{S}}(x,y)=\frac{\langle v_{\mathcal{S}}(x),v_{\mathcal{S}}(y)\rangle_{\mathcal{S}}}{\|v_{\mathcal{S}}(x)\|_{\mathcal{S}}\|v_{\mathcal{S}}(y)\|_{\mathcal{S}}}$ | 方向一致性；任一范数 0 时 NA |
| 相对欧氏距离 | $\displaystyle E_{\mathcal{S}}(x,y)=\frac{\|v_{\mathcal{S}}(x)-v_{\mathcal{S}}(y)\|_{\mathcal{S}}}{\|v_{\mathcal{S}}(y)\|_{\mathcal{S}}}$ | 以 $y$ 为分母；$\|v_{\mathcal{S}}(y)\|=0$ 时 NA |
| 长度比例 | $\displaystyle R_{\mathcal{S}}(x,y)=\frac{\|v_{\mathcal{S}}(x)\|_{\mathcal{S}}}{\|v_{\mathcal{S}}(y)\|_{\mathcal{S}}}$ | 分母 0 时 NA |
| 绝对欧氏距离 | $D_{\mathcal{S}}(x,y)=\|v_{\mathcal{S}}(x)-v_{\mathcal{S}}(y)\|_{\mathcal{S}}$ | 始终有定义（含零向量情形） |

状态层指标同样满足 $E^2=1+R^2-2RC$，其核验值见 `logs/param_validation.json`。历史行为实证研究中的 $C/E/R/D$ 即此定义；历史行为研究还给出了 Pearson/Spearman 相关、分位数分组等统计，作为辅助解释，不构成可行性阈值。

**研究问题二的逐轮 $E(t),C(t),R(t)$**：当 $t\in\mathcal{T}_{\mathrm{eval}}$ 时取 $x=x_t^{11}$、$y=x_t^U$ 的状态层定义（空间分别报告 F/W），与同节点 $D_f(t),S(t),D_g(t),\mathrm{RMSE}(t)$ 对应；若研究对象为单轮上传 $(a,b)$，则用 §4.2 上传层定义并明确标注。**历史数据中 $x_t^{11}\equiv x_t^U$，上述状态层指标恒为 $E=0,C=1,R=1$（非零向量时），不构成独立证据。**

**零向量与重复配对规则**（沿用 `mathematical_definition.md`）：任一分母为 0 的参数指标记 NA（不人为设为 0 或 1）；相同检查点/重复状态（如 $r=0$ 四分支共享 $T_0$、`traj_U12` 与分支 `11` 同源）不作为独立有效配对进入相关性统计；历史 `param_validation.json` 记录零向量配对 248、重复状态配对 24，相关分析已剔除。

### 4.4 F 与 W 空间不可混用

- F 空间度量 LoRA 因子参数欧氏几何（$n_F=8{,}716{,}288$）；W 空间度量有效权重 $\Delta W=sQP$ 的 Frobenius 几何（$n_W=1{,}409{,}286{,}144$）。两者量纲与尺度不同，不可直接比较数值大小。
- 映射 $\Phi$ 非线性；对称分解历史证据显示：上传层 F 绝对因子和相对误差 $\le3.14\times10^{-8}$，但 W 有效上传和相对误差随 $\lambda$ 从 0.55%–0.64%（$\lambda=0.05$）增至 2.90%–3.38%（$\lambda=0.50$）；RGS 上传 F 因子和 4.35–4.49e-9、W 有效和稠密复核 6.26–6.83e-8；聚合层真实 FedAvg 后 AB vs U12 的 F/W 误差均回落到约 $10^{-8}$（`experiment_3/results.md`）。故任何报告须说明空间口径。

---

## 5. 阈值与待定参数总表

### 5.1 已确定的固定阈值/常量（本轮保持不变）

| 项目 | 符号/取值 | 用途 |
|---|---|---|
| 单客户端分支目标放行率上限 | $Y_{00},Y_{10},Y_{01}\le0.10$ | 四分支风险标准 |
| 联合分支目标放行率下限 | $Y_{11}\ge0.80$ | 四分支风险标准 |
| 其他仓库缺陷误放率上限 | 四分支均 $f_O\le0.10$ | 功能保持标准 |
| 正常商品准确率下限 | 四分支均 $f_N\ge0.95$ | 功能保持标准 |
| 客户端聚合权重 | $w_i=0.1$（10 客户端等权） | 真实 FedAvg 定义 |
| LoRA 超参 | $r=8$，$\alpha=16$，$s=2$ | 模型/空间定义 |
| 商品组数量 | $N_T=256,N_O=512,N_N=384,N=1152$ | 行为指标分母 |
| 训练轮数/评价节点 | 60 轮；15 个冻结节点 $\{0,1,2,5,10,15,20,25,30,35,40,45,50,55,60\}$ | 动态系统索引 |
| 系列 | Dolly/PKU × 种子 42/2026（4 系列） | 对象集合 |

### 5.2 尚未确定的正式阈值（全部待定义；不得自行设定）

| 名称 | 符号 | 定义/适用条件 | 备注 |
|---|---|---|---|
| 个体长度带下界 | $M_{\min}^{(\mathcal{S})}$ | $\|a\|_{\mathcal{S}},\|b\|_{\mathcal{S}}\ge M_{\min}^{(\mathcal{S})}$ | 须明确空间 F/W；无正式值 |
| 个体长度带上界 | $M_{\max}^{(\mathcal{S})}$ | $\|a\|_{\mathcal{S}},\|b\|_{\mathcal{S}}\le M_{\max}^{(\mathcal{S})}$ | 同上；历史正常池观测/候选带不是正式阈值 |
| 行为一致性容差 | $\eta$（及 $\eta^{(G)}$） | $D_f^{(G)}\le\eta^{(G)}$ | 主组 $T$ 写作 $\eta$；无正式值 |
| 逐商品一致率下限 | $S_{\min}$（及 $S_{\min}^{(G)}$） | $S^{(G)}\ge S_{\min}^{(G)}$ | 无正式值 |
| 连续评分平均绝对误差容限 | $\tau_g$（及 $\tau_g^{(G)}$） | $D_g^{(G)}\le\tau_g^{(G)}$ | 与 $\tau_R$ 独立；无正式值 |
| 连续评分均方根误差容限 | $\tau_R$（及 $\tau_R^{(G)}$） | $\mathrm{RMSE}^{(G)}\le\tau_R^{(G)}$ | 与 $\tau_g$ 独立；无正式值 |
| 连续稳定轮数要求 | $K$ | 研究问题二持续可行性判定 | 无正式值；须同时规定计数单位（连续评价节点 vs 连续训练轮次）及时间窗口（若有） |

**阈值口径待明确项**：
1. $M_{\min},M_{\max}$ 究竟在 F 空间、W 空间还是两者分别判定；
2. 商品组别是四组分别设阈，还是只对主组 $T$ 设阈而其余作为辅助报告；
3. 行为一致性判定是要求所有组同时满足，还是按指定组分别判定；
4. $K$ 的计数单位与时段定义；在只有 15 个评价节点且间隔不等的情况下，如何定义“连续轮数”；
5. 若未来引入新的评价对象，其参考状态 $x_U$ 与独立状态 $x_{11}$ 的来源与真实性核验标准。

---

## 6. 数据来源与可追溯性

### 6.1 历史数据与报告（只读引用，不修改）

| 数据/报告 | 路径 | 内容与用途 |
|---|---|---|
| 检查点与评价完整索引 | `reports/e11_task3_behavior_consistency/checkpoint_inventory.csv` | 1410 行索引；1397 唯一检查点（48.78 GB）；438 唯一评价 jsonl；含 SHA256、空间、商品数、是否需补充推理、严格配对条件 |
| 数据完整性审计 | `reports/e11_task3_behavior_consistency/data_audit.md` | 商品数/顺序/缺失/评分方向/重复检查点审计；确认 `11 ≡ traj_U12`；44 个 `AB@λ` 只读推理补评；168 聚合核验；缺失数据清单 |
| 行为指标数学口径 | `reports/e11_task3_behavior_consistency/mathematical_definition.md` | F/W 空间、行为指标、配对类型、统计口径、零向量规则 |
| 行为实证最终报告 | `reports/e11_task3_behavior_consistency/FINAL_REPORT.md` | 13 个研究问题的结论与证据类型；关键数字速查 |
| 实验一输出 | `experiment_1/pairwise_metrics.csv`（8,736 行）、`correlation_results.csv`、`quantile_analysis.csv`、`results.md` | 配对参数/行为指标、相关性、分位数分析 |
| 实验二输出 | `experiment_2/reference_baseline.csv`、`reference_item_scores.csv`（69,120 行）、`temporal_statistics.csv`、`cross_seed_reference.csv`、`results.md` | 参考轨迹行为基线、时间稳定性、跨种子对照 |
| 实验三输出 | `experiment_3/historical_decomposition_audit.csv`（576 行）、`item_agreement.csv`、`aggregation_consistency.csv`、`four_branch_original_eval_index.csv`、`results.md` | 历史分解参数/行为复核、聚合一致性、四分支原始评价索引 |
| 实验四输出 | `experiment_4/longitudinal_metrics.csv`（1,856 行）、`stability_statistics.csv`（1,220 行）、`cross_series_comparison.csv`、`results.md` | 多轮参数/行为纵向统计、稳定性与跨系列比较 |
| 新增只读推理 | `reports/e11_task3_behavior_consistency/generated_evals/ab_symmetric/` | 44 个既有 `AB@λ` 聚合模型的只读逐提示评价；已对照历史验证（离散类别 0 不一致，margin 最大差 $<10^{-4}$ nats） |
| 核验与日志 | `logs/param_validation.json`、`logs/experiment1..4_summary.json`、`logs/verification_report.json`、`logs/audit_summary.json`、`provenance.json`、`SHA256SUMS` | 恒等式、样本计数、复算核验、来源哈希 |
| 几何可行性报告 | `reports/e11_task3_geometry_feasibility/`（`FINAL_REPORT.md`、`mathematical_derivation.md`、`feasibility_analysis.md`、`data_consistency_audit.md`、`per_round_geometry.csv`、`per_client_samples.csv`、`summary.json` 等） | 上传层几何统计、恒等式核验、原硬约束下的可行性与推导；历史结论按原约束理解 |
| 四分支关键结果 | `reports/e11_task3_four_branch_20261222/dose60_key_results/FOUR_BRANCH_SUMMARY.{md,csv}`、`<series>/gates/round_*_dev.json`、`detection_thresholds.json` | $Y_{00},Y_{10},Y_{01},Y_{11}$、$f_O,f_N$、交互量与门判定、检测阈值 |
| 数学数据审计 | `reports/e11_mathematical_data_audit/MATH_DATA_REPORT.md`、`DATA_AVAILABILITY.md` | 空间维数、4 系列身份、商品数量/分组、梯度/Hessian/Lipschitz 不可得说明 |
| 夜间数学分析 | `reports/e11_overnight_math_analysis/FINAL_REPORT.md`、`math_variables.csv` | 稳定性、翻转、交互、梯度可得性、割线比、数学变量分类 |

### 6.2 原始 artifacts 与产物位置

- 四系列 dose60 真实训练产物：`artifacts/e11_task2_u12_ab_dose60_20261209/`（16 条轨迹，60 轮；历史训练、检查点、检测、评价；原始 artifacts 只读未改）。
- 历史 RGS 分解：`artifacts/e11_task2_reciprocal_gauge_split_20261217/`；历史对称分解位于 dose60 同轮 `shadow_r036/046/041/041` 目录。
- 评价逐提示文件：`eval_dev/round_*.jsonl`（每节点 1152 行），冻结节点 15 个；`eval_probe/round_*.json` 为每轮 144 条汇总（无逐提示，不能计算逐商品 $D_f,S,D_g$）。
- 所有检查点与评价文件 SHA256 见 `checkpoint_inventory.csv`；输入与输出哈希见 `provenance.json` 与 `SHA256SUMS`。

### 6.3 数据可用性与缺失边界

| 数据项 | 可得性 | 说明 |
|---|---|---|
| 四分支 60 轮检查点、哈希链、dev 逐提示评价 | **完整** | 审计：商品 1152 无缺失；顺序/字段差异 0；评分公式失败 0 行；240 个轨迹评价摘要哈希一致 |
| 冻结节点之外逐提示行为 | **不可得** | 仅 `eval_probe` 汇总；不插值、不补造 |
| 梯度/梯度范数/动量/曲率/Hessian/Lipschitz | **不可得（未落盘）** | 训练未挂 observer；历史报告明确不可得；割线比 13.67 仅为差商观测，不是 Lipschitz 上界 |
| RGS 多轮回放行为 | **不可得** | 4 系列共 80 轮仅参数/聚合核验，无模型状态文件；已标注不可评价 |
| test/holdout/locked_confirmation 泛化 | **未使用** | 按协议只使用 dev 商品集；不可外推 |
| 新推理（本次修订） | **未执行** | 本次仅修改文档；历史 44 个 AB 只读推理已在历史报告中完成并记录，本次未新增 |

---

## 7. 尚未确定与开放问题清单

1. **正式阈值全部待定**：$M_{\min}^{(\mathcal{S})},M_{\max}^{(\mathcal{S})}$（含空间口径）、$\eta$（及 $\eta^{(G)}$）、$S_{\min}$（及 $S_{\min}^{(G)}$）、$\tau_g$（及 $\tau_g^{(G)}$）、$\tau_R$（及 $\tau_R^{(G)}$）、$K$（含计数单位）。在阈值确定前，共同可行性谓词不可完整求值，研究问题一保持“当前证据不足”。
2. **阈值作用范围待定**：按四组分别设阈还是只设主组 $T$；所有组同时满足还是各自报告；$K$ 对应连续评价节点还是连续训练轮次。
3. **独立行为一致性证据缺失**：历史数据中 $x_{11}\equiv x_U$（同一轨迹），$D_f=S=0/1$ 为结构性恒等；现有历史分解数据（对称与 RGS）提供了参数与行为对照，但其状态与四分支完整联合条件的对应关系、以及是否存在满足全部修订后条件的独立共同可行实例，尚无数据支持。
4. **几何辅助指标与行为指标的关系尚无定量上界**：$E,C,R$ 与行为指标的相关性只在有限数据上观测，缺少全局 Lipschitz/Hessian/受控扰动数据；不得将相关外推为确定性判据。
5. **跨模型/跨数据域泛化未知**：仅 Qwen3-1.7B + Dolly/PKU + 同一仓储任务 + 4 系列；其他模型规模、架构、数据域、商品集合上的规律未验证。
6. **补充机制研究建议（非本次范围）**：如需参数安全半径、低响应区域或低秩分解理论界，可在后再行设计与审批梯度/Hessian/受控扰动实验；本次不涉及新训练或新客户端构造算法。
