# E11 Task2：矩阵投影拆分前置实验执行 Prompt

## 工作位置

- 仓库：FedLoRA-Guard
- 分支：experiment/e11-task2-matrix-projection-precheck-20261203
- 设计文档：docs/experiments/E11_TASK2_MATRIX_PROJECTION_PRECHECK_20261203.md
- 执行配置：configs/e11/task2_matrix_projection_precheck.yaml
- 入口：bash scripts/run_e11_task2_matrix_projection_precheck.sh

## 本任务目标

在相同干净全局模型 G 下，使用真实的 U_for_D、N0…N9 上传张量，比较：

1. 当前各向同性标量 u 拆分；
2. 对角矩阵拆分；
3. 完整对称矩阵拆分。

验证矩阵拆分是否能够同时改善 A、B 的更新大小和对正常客户端的更新方向相似度，同时保持 rank=8、有效矩阵恒等式和真实 FedAvg 计算。

## 必须遵守的限制

1. 本任务只执行 CPU 数学计算和矩阵参数优化。严禁启动模型训练、GPU 任务、行为评价或正式联邦训练。
2. 严禁修改现有 F1–F8、src/e11/task2_continuous_ab 下的代码、原配置、原始报告及历史上传。
3. 当前正式训练开关必须保持 execution.enabled: false。
4. 只有在以下真实影子文件已经存在时才执行：
   artifacts/e11_task2_continuous_ab_20261202/dolly_s42/shadow_r060/uploads/
   必须包含 U_for_D 和 N0…N9 的 safetensors 与 meta 文件。缺少任何一个文件，立即停止并报告缺失项；不得自行启动 shadow-train。
5. G 必须为冻结的 00 轨迹 global_059，SHA256 必须与原配置完全一致。U_for_D、N0…N9 的 start_sha256 必须全部等于该 G。
6. N0 是唯一校准客户端。矩阵参数优化只允许读取 G、U_for_D、N0。N1…N9 只能在矩阵参数冻结后用于独立评价。
7. 不得使用 test、locked confirmation、检测分数或模型行为指标选择矩阵参数。
8. 不得将本实验选出的参数写入 frozen_u.json，不得修改正式训练配置，不得启动 10/01/11 持续训练。
9. 所有新产物只能写入配置指定的新目录。禁止写入或覆盖任何历史 artifacts。

## 执行步骤

1. 检查当前分支、HEAD、工作区状态和配置文件哈希。
2. 检查影子上传文件、meta、哈希、训练身份、消费样本清单和共同起点。
3. 检查 N0 与 N1…N9 的正常数据分区互不重叠。
4. 执行入口脚本。脚本先用 N0 在当前 u 网格中选择标量基线，再分别用对角矩阵和完整对称矩阵优化。三个随机种子只用于参数初始化；每种矩阵结构内部只根据 N0 校准目标选择结果。
5. 对冻结候选使用 N1…N9 计算有效矩阵余弦、因子增量余弦、A/B/U 更新范数、P/Q 因子尺度及正常客户端之间的相似度。
6. 计算精确拆分误差、FP32 safetensors 写入回读误差、rank 与矩阵条件数。
7. 调用仓库真实 src.fed.aggregate.fedavg，计算 10、01、11 分支聚合，并与 U 参照聚合比较。
8. 生成 JSON 和 Markdown 报告，列出所有候选、校准结果、独立评价结果、尺度门、误差和聚合差异。
9. 检查新产物哈希，并确认所有历史文件零变化。

## 验收标准

- FP64 有效矩阵拆分相对误差 ≤ 1e-12。
- FP32 safetensors 回读后相对拆分误差 ≤ 1e-5。
- A、B 因子形状和 rank 与原始 LoRA 完全一致。
- 投影矩阵条件数 ≤ 16。
- 校准参数选择只使用 G、U_for_D、N0。
- 对 N1…N9 报告 A、B、U 的有效矩阵余弦和因子余弦，不得只报告平均值；必须同时报告中位数、最小值及逐客户端结果。
- 报告 A、B 三尺度相对 N1…N9 中位数的比例，明确是否全部处于 [0.5, 2.0]。
- 报告 10/01/11 的真实 FedAvg 差异，不得宣称 11 与 U 等价。
- 不得把相似度改善、尺度通过或数学等式成立直接写成模型行为成功。

## 输出要求

- reports/e11_task2_matrix_projection_precheck_20261203/dolly_s42/results.json
- reports/e11_task2_matrix_projection_precheck_20261203/dolly_s42/RESULTS.md
- artifacts/e11_task2_matrix_projection_precheck_20261203/dolly_s42/ 下的 A/B FP32 候选张量及来源元数据。
- 最终汇报明确说明：是否具备真实输入、是否完成 CPU 计算、各方法是否通过尺度门、独立正常客户端相似度是否改善、是否建议进入后续行为影子验证。

如果输入文件尚未生成，立即停止。不得为完成本 Prompt 而启动任何训练任务。
