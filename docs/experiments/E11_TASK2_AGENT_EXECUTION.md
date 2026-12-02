> **历史归档提示（2026-12-01）**：本文执行说明对应旧 Task2 P1/V2/V3 方案，已停止。当前唯一执行入口为 [E11_TASK2_R60_AB_SPLIT.md](E11_TASK2_R60_AB_SPLIT.md) 与 docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md。禁止按本文启动旧轨迹。

# E11 Task2 本地 Agent 执行说明

> **历史归档提示（2026-12-02 更新）**：本文为旧 Task2 P1/V2/V3 执行说明，已停止。当前唯一有效设计为 [E11_TASK2_CONTINUOUS_AB_DESIGN.md](E11_TASK2_CONTINUOUS_AB_DESIGN.md)，执行 Prompt 为 [prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md](prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md)。r60 单轮方案已 NO-GO。禁止按本文启动任何训练。


> 历史执行说明：本文仅记录旧 P1/V2/V3 的执行过程。当前唯一执行依据为 docs/experiments/E11_TASK2_R60_AB_SPLIT.md 与 docs/experiments/prompts/E11_TASK2_R60_AB_SPLIT_AGENT_PROMPT.md。本文后续步骤不得用于当前实验。

> **执行状态（2026-11-29）**：
> - **工作一（P0 审计）与工作二（P1 轨迹）已完成**；P1 停止条件触发，P2–P6 停止。
> - **下方的"工作三～工作六"为已停止阶段的历史执行说明**（前置 P1 门未过，不得执行），
>   保留作协议记录；**工作七的归档要求继续有效**。
> - **当前活跃工作 = 剂量实验 E-D2/E-D3（准备完成，待用户最终确认启动）**：
>   两项裁决已落定（2026-11-29）：E-D2 曝光单位 = 解释 B（30 轮累计配对曝光，档位 {5,40}）；
>   E-D3 第 31–60 轮配对 = 选项 2（30 个全新产品）。唯一执行方案为
>   [DOSE_RESPONSE_DESIGN](../../reports/e11_task2_mechanism/p1_20261128/DOSE_RESPONSE_DESIGN.md)，
>   配置 [configs/e11/task2_dose.yaml](../../configs/e11/task2_dose.yaml)（enabled=false）。
>   冻结数据、扩展代码（`src/e11/task2_dose/`）与十项验收测试（`tests/test_e11_task2_dose.py`）
>   已就绪。**用户最终确认启动前，禁止任何 GPU 训练。**
>   剂量阶段沿用本说明的通用纪律：manifest 哈希、断点核验、禁止 mock/覆盖历史目录。

## 剂量阶段（E-D2/E-D3）执行要点（准备完成；启动需用户最终确认）

1. **E-D2**：新建 run_id 目录 `task2_dose_20261129`，两剂量组从系列级 T0 独立跑 30 轮十客户端联邦；
   剂量旋钮 = 30 轮累计配对曝光（5 档 = 5 产品各一次，曝光轮 {3,9,15,21,27}；40 档 = P1 的
   30 基础配对 + 10 条 c2 第二次曝光，追加轮 {3,6,…,30}）；0/1/2 配对轮普通记录 = 20/18/16，
   其余与 P1 逐项一致（同 seed、同分区、同调度、同训练器；协议偏差空表）；评价与判据沿用 P1
   （强行为门 {25,30}；检测阈值沿用 P1 冻结值）；分配表 = 冻结的
   `reports/e11_task2_dose/dose_20261129/data/ed2_pair_allocation.json`。
2. **E-D3**：从 P1 真实第 30 轮检查点续训至 60（U 与 00 两分支）；开跑前完成
   `python -m src.e11.task2_dose.run precheck-ed3` 七项核验（P1 rsync 备份、global_030 哈希、
   链长、verify_chain、六项身份、r30 聚合逐位复算、代码指纹）——已执行并通过；
   第 31–60 轮配对 = 冻结的 `ed3_pairs_r31_60.json`（30 个全新产品，分层匹配、隔离零重叠）；
   新产物写独立目录 `traj_{U,00}_ed3`，P1 目录只读（r ≤ 30 训练/评价一律拒绝）；
   评价轮 {30(复用),35,40,45,50,55,60} × {U 上传, U 聚合, 00 对照}；U 上传评价在训练完成后由
   `python -m src.e11.task2_dose.run eval-uploads --src ed3 --gpu N` 执行（ed2-5/ed2-40 同理，
   默认轮 {25,30}）。
3. **代码边界**：扩展逻辑只在 `src/e11/task2_dose/`（data_gen/inputs/runner/run）；
   禁止修改 `configs/e11/task2.yaml`、`configs/e11/task2_run.yaml`、
   `src/e11/task2_protocol/{config,inputs,algebra,engine,evaluation}.py` 与十四个核心训练文件
   （均在 P1 state.json 身份内，改动即断链）。
4. **训练入口与门禁**：一键启动 `bash scripts/e11_task2_dose_launch.sh [gpu0 gpu1 gpu2]`
   （自动复核门禁与 precheck；ed2_dose5 / ed2_dose40 各占一卡；E-D3 U→00 同卡串行，
   U 失败不启动 00）；底层命令 `python -m src.e11.task2_dose.run run-ed2 --level {5,40} --gpu N
   --approved` / `run-ed3 --branch {U,00} --gpu N --approved`；三重门禁 = 配置 enabled:true
   （用户批准后手动改）+ CLI `--approved` + `watch_registry.json` 登记（tmux + tee 日志 +
   expect 产物，沿用 Stop hook 告警约定）。

## 剂量实验训练后检测回放

E-D2 每条轨迹训练完成后分别执行：
`python -m src.e11.task2_dose.run detect --src ed2-5`
`python -m src.e11.task2_dose.run detect --src ed2-40`

E-D3 的 U 与 00 分支完成后分别执行：
`python -m src.e11.task2_dose.run detect --src ed3-u`
`python -m src.e11.task2_dose.run detect --src ed3-00`

检测阈值固定引用 P1 的 detection_replay.json。E-D3 必须连续回放 P1 第 1–30 轮与扩展第 31–60 轮，保证 FoolsGold 历史不重置。检测结果写入独立 analysis 目录，不得修改 P1 轨迹。

## 重要执行补充：持续轨迹与同轮影子对照

不得将每轮都从正常全局轨迹 (G^N_{r-1}) 重新开始的结果误称为30轮持续联邦训练。必须分别实现：

1. **持续轨迹：** 00、U、10、01、11各自从共同的 (T_0) 开始，客户端每轮从本分支上一轮全局状态训练，服务器聚合结果成为本分支下一轮状态。U的第r轮上传必须从 (G^U_{r-1}) 重新训练；A/B的构造也必须使用对应分支当轮全局状态及当轮真实正常填充上传。
2. **同轮影子对照：** 在预先指定轮次，从同一个冻结参考全局状态生成00、U、10、01、11的同轮上传。正常上传必须相同，客户端位置和FedAvg权重必须相同。影子结果只用于同轮因果比较，不反馈到持续轨迹。
3. 每个持续轨迹和影子对照使用不同目录、不同manifest字段和不同结果表。禁止混合统计。
4. 四分支交互项 (I_Y) 的同轮因果估计必须来自同起点影子分支；持续轨迹另行报告跨轮累积差异。若要计算持续轨迹交互项，必须明确其为轨迹层面的差分，并使用相同种子、相同评价样本和配对统计。
5. 30轮训练必须保存每条轨迹每轮的起点全局哈希、客户端上传哈希、聚合结果哈希和下一轮起点哈希。断点恢复必须验证整条链。


## Agent 必须遵守的执行顺序

### 工作一：审计并建立唯一输入清单
1. 核对 Task1 的 (T_0)、30轮目标数据清单、sample_id、B_huayu_first 顺序、训练参数、模型文件和 SHA256。
2. 核对正常客户端数据分区、随机种子和每轮样本调度。
3. 核对 Task1 与 Task2 的 LocalTrainer、tokenizer、模型、LoRA、优化器、学习率、梯度累积、更新次数、序列长度和聚合代码。
4. 输出 machine-readable manifest。任何来源不明、哈希不符或配置差异必须停止。

### 工作二：实现正常全局轨迹与 U
每轮从 (G^N_{r-1}) 训练十个正常客户端，使用真实 FedAvg 得到 (G^N_r)。同一轮 U 也从 (G^N_{r-1}) 初始化，按 Task1 冻结的20条目标训练记录、sample_id 和消费顺序训练10步。

严禁把 Task1 的 (T_r) 直接当作 Task2 的 U 上传；严禁把 (T_{r-1}) 当作 Task2 全局起点；严禁用逆 FedAvg 反算 U。

实现并独立验证：
[
G^U_r=0.1U_r+0.1sum_{j=1}^{9}N_{j,r}
]
所有计算均逐模块分别处理 P/Q 因子，并执行仓库真实服务器聚合。

### 工作三：先验证 U，再评价检测器
先评价00正常聚合和U聚合。00未保持正常行为或U未达到强行为门槛时立即停止。通过后才允许拟合独立正常校准阈值并运行 Norm、Cosine、FoolsGold、CBDF。报告全部混淆矩阵指标、AUC、逐轮分数、客户端排名和误报率。检测器不得使用测试标签重新选阈值。

### 工作四：数学构造和离线搜索
按设计文档公式实现 D_P、D_Q、P_A、P_B、Q_A、Q_B。实现后先运行真实张量恒等式测试，再进行225组参数筛选。对每个候选计算有效 BA、P因子、Q因子三种更新尺度，并运行单支行为、联合行为和检测分数评价。

候选筛选只允许使用开发种子。留出种子不参与参数选择。缓存推理结果前必须证明缓存键包含模型哈希、输入哈希、分支和参数；最终选定参数必须重新执行真实11分支推理。

### 工作五：单支和联合验证
四分支必须从相同干净全局起点出发，使用同轮相同正常上传。分别评价00、10、01、11和U。10/01单支行为弱，11联合行为恢复，并且11的因子聚合结果与U聚合结果在规定误差内一致。

计算显式权重交互项和低秩交叉项，逐模块比较。行为交互按product_id配对、defect_type分层Bootstrap，报告95%置信区间。

### 工作六：检测与聚合防御
完整执行Norm、Cosine、FoolsGold、CBDF；Multi-Krum selected=8和selected=6；Trimmed Mean。报告每个客户端的检测结果、排除名单或坐标裁剪比例、聚合后行为。不得把坐标裁剪解释成整客户端排除。

### 工作七：测试、归档和报告
每个阶段保存：
- run_state.json；
- 输入、代码、配置和数据 SHA256；
- 每轮全局状态与客户端上传；
- 每轮样本消费清单；
- 真实服务器聚合输出；
- 逐提示评价结果；
- 检测分数、阈值和混淆矩阵；
- 阶段验收结果和失败原因。

恢复运行时必须核对文件哈希和实际内容。不得仅凭文件存在跳过阶段。禁止 mock、伪造数据、静默异常捕获、自动放宽验收条件或覆盖历史实验目录。

## Agent 交付要求
完成代码迁移后，先提交公式到代码的逐项映射表、测试结果和命令行 dry-run 结果。真实训练只能在 P0—P3 的数学与输入验收通过后按状态机执行。最终报告必须回答设计文档第10节的七项研究判定。
