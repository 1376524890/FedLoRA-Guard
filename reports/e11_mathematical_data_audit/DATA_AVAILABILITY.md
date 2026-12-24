# 数据可用性（DATA_AVAILABILITY）

- 生成：2026-12-22 20:40:15；数据身份 PR #6 `1bf51a8`

| 数据项 | 状态 | 位置 / 说明 |
|---|---|---|
| 四分支 T0 与哈希链（16 轨迹 × 60 轮） | **完整** | training_identity.json；问题数 0 |
| dev 评价（15 节点 × 4 分支 × 4 系列，逐提示含 margin） | **完整** | eval_dev/round_*.jsonl（1152 行/节点） |
| probe 评价（60 轮 × 4 分支 × 4 系列） | **完整（仅汇总）** | eval_probe/round_*.json（144 提示的速率与分组均值 margin；无逐提示） |
| 历史 gates / interaction_summary | **可用（口径不同）** | gates/*.json；U1/U2 pass 字段为旧联合门，本审计不复用，仅 I_U 的 CI 作对照 |
| 检测几何（60 轮 Norm / pairwise cosine，W 空间） | **完整** | detection/detection_rounds.jsonl × 16 |
| RGS norm_check（单轮 shadow G 几何） | **排除** | 任务书排除 shadow / RGS 构造；本审计未使用 |
| 历史 λ 搜索 / shadow 实验 | **排除** | 未使用 |
| 逐提示 probe 配对 | **不可用** | probe 无逐提示落盘；仅 dev 可做 16 种组合配对 |
| dev 逐商品配对完整性 | **完整** | paired_integrity.json |
| 梯度 / 梯度范数 / Hessian / 曲率 / Lipschitz | **不可用（未落盘）** | mathematical_properties.json §saved_math_info_audit |
| 逐轮参数变化 ‖x_t − x_{t−1}‖_F | **已计算** | param_change_per_round.csv（读相邻 global 文件，F 空间） |
| 基座模型权重 | **未读取** | 仅读 config.json 与 index 元数据取参数量 |
| 全局参数维数 | **已获得** | F=8,716,288 |

## 排除与不可用项的原因

- shadow / RGS / λ 搜索：任务书第三节明确排除；与四分支独立持续训练无关。
- 梯度等信息：训练引擎未持久化（无 observer），日志与元数据均无；重新求梯度需新推理，超出本审计范围。
- probe 逐提示：评价程序仅落盘汇总 JSON。
