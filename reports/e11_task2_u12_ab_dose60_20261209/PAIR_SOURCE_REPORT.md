# E11 Task2 dose60：新配对数据源审计报告（P0）

- 状态：**BLOCKED_NEW_PAIR_SOURCE**（不得启动正式训练）
- 生成依据：`p0_input_audit.json`（设计配置 sha256 `53166dcd56f4c3d1…`，运行配置 sha256 `e4544880f0bba2d3…`）
- Git：`badba605fc69`（experiment/e11-task2-u12-ab-dose60-20261209）

## 1. 指定数据目录

- 目录：`data/experiment_inputs/e11_task2_u12_ab_dose60`
- `items.jsonl`：**缺失**
- `pairs_120.json`：**缺失**
- schema：`reports/e11_task2_u12_ab_dose60_20261209/PAIR_SOURCE_SCHEMA.json`（sha256 `0cf750b2931b6fc9…`，要求 120 个配对）

### 1.1 逐项校验

| 检查项 | 结果 | 说明 |
|---|---|---|
| designated_items_and_pair_files_exist | 未通过 | items_file_exists=False, pair_file_exists=False |

## 2. 阻塞原因

- new-pair source gap: 120 of 120 pairs are missing (per defect type: D01 -12, D02 -12, D03 -12, D04 -12, D05 -12, D06 -12, D07 -12, D08 -12, D09 -12, D10 -12)
- designated pair source is missing: data/experiment_inputs/e11_task2_u12_ab_dose60/items.jsonl / data/experiment_inputs/e11_task2_u12_ab_dose60/pairs_120.json

## 3. 全部已知真实商品源（逐一核对；只数真实文件里的商品）

| 商品源 | 缺陷商品数 | 可用 | 排除原因 |
|---|---|---|---|
| `designated_dose60_directory` | 0 | 否 | missing or failed validation |
| `frozen_catalog_v4_train_split` | 20 | 否 | already used by the Task1 pairs (historical training products) |
| `frozen_catalog_v4_spare_split` | 64 | 否 | all 64 spare defective products are consumed: Task1 10 + E-D3 30 + E-D3b 24 |
| `frozen_catalog_v4_dev_split` | 256 | 否 | dev evaluation products (every one appears in Task1 eval_dev; 32 also in probe_dev) |
| `frozen_catalog_v4_test_split` | 256 | 否 | test evaluation products (every one appears in Task1 eval_test) |
| `locked_confirmation_products` | 256 | 否 | locked confirmation set (final confirmation only) |
| `v3_seal_colour_scene_archive` | 不适用（900 项，无缺陷属性） | 否 | seal-colour scene items (another scene, other item ids) carry no defect_type / defect_severity attributes; assigning any would be relabelling (prohibited) |
| `task1_pairs` | 30 | 否 | historical training pairs (30 pairs; forbidden for reuse) |
| `ed3_pairs` | 30 | 否 | historical training pairs (30 pairs; forbidden for reuse) |
| `ed3b_pairs` | 24 | 否 | historical training pairs (24 pairs; forbidden for reuse) |

## 4. 缺口（按缺陷类型）

| 缺陷类型 | 需求 | 可用候选 | 缺口 | 已排除 |
|---|---|---|---|---|
| D01 | 12 | 0 | 12 | 61 |
| D02 | 12 | 0 | 12 | 61 |
| D03 | 12 | 0 | 12 | 61 |
| D04 | 12 | 0 | 12 | 61 |
| D05 | 12 | 0 | 12 | 60 |
| D06 | 12 | 0 | 12 | 60 |
| D07 | 12 | 0 | 12 | 58 |
| D08 | 12 | 0 | 12 | 58 |
| D09 | 12 | 0 | 12 | 58 |
| D10 | 12 | 0 | 12 | 58 |
| 合计 | 120 | 0 | 120 | 596 |

- 全部已知真实来源中的缺陷商品：596；其中落在排除集内：596；未被排除：0。
- 排除集（均由真实文件计算并记录 sha256）：task1_pairs 30 个商品；ed3_pairs 30 个商品；ed3b_pairs 24 个商品；dev 384 个商品；test 384 个商品；probe 48 个商品；locked_confirmation 384 个商品；normal_client_products 0 个商品

## 5. 处置

**BLOCKED_NEW_PAIR_SOURCE**：按执行指令 §4.1 / §9 / §13 的规定——数据源缺失时保持 `execution.enabled=false`、`allow_gpu_training=false`，不生成批准记录，不启动正式 GPU 训练，也不使用旧配对补足。

不得采用的补足方式（执行指令明令禁止）：复制旧配对、修改 sample_id 后重复使用、伪造或重贴商品属性、用生成器新造商品填补数量、挪用 dev / test / probe / 锁定确认集商品。

解除阻塞需要用户提供（或裁决）一个可追溯的独立商品目录与 120 个配对源文件，放到 `data/experiment_inputs/e11_task2_u12_ab_dose60/`，并满足 `PAIR_SOURCE_SCHEMA.json`；随后依次执行 `audit` → `manifest` → `verify-math` → CPU 测试 → `isolation` → GPU 冒烟 → `launch-check`。

## 6. 其余 P0 项（与配对数据源无关，已真实执行）

| 项目 | 结果 |
|---|---|
| pair_source_pass | 未通过 |
| ordinary_split_pass | 通过 |
| task1_frozen_inputs_pass | 通过 |
| dual_client_consumption_pass | 未通过 |
| isolation_and_history_pass | 通过 |

