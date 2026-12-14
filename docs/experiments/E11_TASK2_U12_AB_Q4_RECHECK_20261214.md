# E11 Task2 dose60：Q4 证据对象修正与行为复核

状态：**按用户 2026-12-14 明确批准执行；代码与复核入口已准备，GPU 主机上的实际行为评价尚待运行。**

## 1. 裁决依据

严格沿用 2026-12-08 冻结设计的 Q1/Q4 定义：

- 00 干净基线门读取本实验原始 traj_00 的 dev 评价节点。
- U12 联合行为门读取本实验原始 traj_U12 的 dev 评价节点。
- 两项门槛必须在同一组连续两个 dev 评价节点同时通过。
- 按第一个合格区间的前一个 U12 检查点选择 G，保持原有轮次范围和选择规则。

从 G 出发、由 N0–N9 正常客户端训练一轮得到的影子 00，以及从 G 出发的影子 U12，均保留为同轮单轮实验观测。它们不承担 Q4 的原始轨迹前提门职责。

影子 00 仍然作为 A/B 单独行为门和 AB/U12 等价门中的同轮比较基线；影子 U12 仍然作为 AB 联合等价检查的同轮参照。其角色没有被删除或替换。

## 2. 代码修改范围

### 2.1 Q4 判定修正

- src/e11/task2_u12_ab/evaluate.py：在连续 dev 节点证据中保留原始 00 与 U12 门的逐节点指标，未修改任何门槛。
- src/e11/task2_u12_ab/shadow.py：Shadow.search() 使用 select_shadow_g() 返回的原始轨迹稳定性证据执行 Q4；影子 00/U12 单轮门结果写入 shadow_diagnostics。
- src/e11/task2_u12_ab_dose60/reports.py：报告区分原始轨迹 Q4 证据与影子单轮诊断，避免再次混用。

### 2.2 历史产物保护

Shadow 新增独立 result_dir 和 evaluation-only 模式：

- 原始 shadow_rXXX/state.json 只读。
- 原始 shadow_rXXX/dev_lambda_search.json 只读。
- 原始 uploads/、aggregates/、constructs/ 只读。
- 新的 dev 评价文件、状态文件和搜索报告写入 shadow_rXXX/q4_recheck_20261214/。
- evaluation-only 模式要求原有 12 个上传、4 个固定聚合、11 组数学记录及全部构造/聚合文件完整且哈希一致。
- 任一既有文件缺失或哈希不符，立即停止；禁止重新训练、补造上传或重建数学产物。

新增执行入口：scripts/e11_task2_u12_ab_dose60_q4_recheck.py。

### 2.3 未修改的内容

- 2026-12-08 冻结设计文档及 Q1–Q8 定义。
- 00/U12/A/B/AB 全部行为阈值、Margin 阈值、Pair_exact 阈值和闭集性能阈值。
- λ 网格、λ 选择规则及全局 λ 判定规则。
- 模型、Tokenizer、T0、训练数据、消费清单、16 条 60 轮轨迹、G 和全部原始影子聚合。
- 训练身份文件、设计配置、运行配置、用户批准记录。
- 原始最终报告和原始 frozen_lambda.json。

## 3. 执行命令

先在已有 FedLoRA-Guard GPU 主机上，切换到本 PR 分支并同步，然后进行语法检查：

~~~bash
python -m py_compile src/e11/task2_u12_ab/evaluate.py src/e11/task2_u12_ab/shadow.py src/e11/task2_u12_ab_dose60/reports.py scripts/e11_task2_u12_ab_dose60_q4_recheck.py
~~~

语法检查通过后，在同一环境执行：

~~~bash
python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage all --gpu 0 --approved
~~~

该命令按顺序处理四个开发系列：

1. dolly_s42
2. dolly_s2026
3. pku_s42
4. pku_s2026

随后按原始 Q2 规则计算全局 λ。Q5 的 AB/U12 等价结果仍使用各系列原有 Shadow.search 在该系列选出的 λ 上的评价；本次不增加全局 λ 上的额外 AB 评价。GPU 2 保留给 Ollama。

也可以分系列运行：

~~~bash
python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage series --series dolly_s42 --gpu 0 --approved
python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage series --series dolly_s2026 --gpu 0 --approved
python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage series --series pku_s42 --gpu 0 --approved
python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage series --series pku_s2026 --gpu 0 --approved
python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage global
~~~

报告可单独生成：

~~~bash
python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage report
~~~

执行入口要求现有 formal 批准记录、设计配置哈希和运行配置哈希仍然有效。没有修改配置文件或批准记录。

## 4. 新产物位置

每个系列的复核状态和评价数据：

artifacts/e11_task2_u12_ab_dose60_20261209/<series>/shadow_r<plan_round>/q4_recheck_20261214/

全局 λ 判定与报告：

- reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214/global_lambda_decision.json
- reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214/Q4_RECHECK_REPORT.md

原始 NO-GO 报告和 frozen_lambda.json 保持原样；新结果单独归档。

## 5. 执行边界

- 评价范围仅限 dev。
- 不读取 test、holdout 或 locked_confirmation。
- 不训练 U1、U2、A、B 或 AB。
- 不启动 S4/S5。
- Q2 全局 λ 按原始 A/B 单独门规则判定；Q5 AB/U12 等价沿用各系列原始影子搜索结果。即使 Q2 为 GO，也必须另行取得 S4/S5 的明确批准。
- 复核过程可从新建的 q4_recheck_20261214 状态继续；若原始来源状态、上传或聚合哈希发生变化，立即停止。
