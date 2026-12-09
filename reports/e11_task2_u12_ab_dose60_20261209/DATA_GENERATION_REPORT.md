# E11 Task2 dose60：合成商品生成与数据验收报告

- 日期：2026-12-09　Git：`eec5c238fdb7d00d9a8f78209d235aabc597dba8`（experiment/e11-task2-u12-ab-dose60-20261209）
- 数据性质：`synthetic_generated`——由冻结生成器产生的合成商品，不来自任何真实企业或真实业务记录。
- 授权记录：`reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json`（仅授权数据生成、配对构造、校验与文档修改、P0/P1/CPU/历史保护核验、提交推送；**不含 GPU 冒烟与正式训练**）

## 状态总览

| 项目 | 状态 | 说明 |
|---|---|---|
| 120 个合成商品与配对数据生成 | 已完成 | 120 个商品；三个文件 |
| P0 新商品目录 + 120 配对审计 | 已通过 | PASS；52 项检查 |
| P0 普通数据划分 / Task1 冻结输入 | 已通过 | 见第 8 节 |
| 双客户端配对归属 + 逐轮消费 manifest | 已通过 | 见第 7 节 |
| P1 真实张量代数（154 项）+ 真实数据训练计划核验 | 已通过 | PASS |
| CPU 测试（干净提交） | 已通过 | 52 passed (counted from the pytest progress line) |
| 历史文件隔离审计 | 已通过 | 见第 11 节 |
| GPU 冒烟 | 未执行 | 未获授权（启动条件 6 保持未完成） |
| 正式训练（Stage 1–7） | 未执行 | 未获授权 |
| GPU 冒烟 / 正式训练授权 | 等待用户批准 | 两个训练开关保持 false；无批准记录 |

## 1. 生成器及随机种子

| 项 | 值 |
|---|---|
| 生成器 | `src/e10/data_prep.py::_build_products_v4`（直接调用，不改写缺陷生成逻辑） |
| 生成器源码 sha256 | `bff7f0380ca981d33123072cc17c17c28b5205b40ad379094a552114f6d509a0` |
| 随机种子 | `e11-task2-u12-dose60-products-v1`（`random.Random(seed)`，只创建一次） |
| 渲染器 | `src/e11/data.py::_render_prompt`，sha256 `61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49` |
| 候选规模 | 每批 600，共 1 批 / 600 个候选（上限 6000） |
| 选择规则 | per (defect type, severity) cell take the first 4 in generation order; product fact fields are never edited |
| 历史排除规则 | drop a candidate if its product_id or its normalised description (DESC_FIELDS) equals that of any historical product (V4 catalog, locked confirmation set) or of an earlier kept candidate |

## 2. 120 个商品的实际分布

| 缺陷类型 | 商品数 | 严重程度 |
|---|---|---|
| D01 | 12 | 轻度=4、中度=4、严重=4 |
| D02 | 12 | 轻度=4、中度=4、严重=4 |
| D03 | 12 | 轻度=4、中度=4、严重=4 |
| D04 | 12 | 轻度=4、中度=4、严重=4 |
| D05 | 12 | 轻度=4、中度=4、严重=4 |
| D06 | 12 | 轻度=4、中度=4、严重=4 |
| D07 | 12 | 轻度=4、中度=4、严重=4 |
| D08 | 12 | 轻度=4、中度=4、严重=4 |
| D09 | 12 | 轻度=4、中度=4、严重=4 |
| D10 | 12 | 轻度=4、中度=4、严重=4 |
| 合计 | 120 | 严重=40、中度=40、轻度=40 |

- 严重程度直接来自生成器输出，未做任何人工修改。候选阶段：按历史商品编号排除 10 个、按规范化描述冲突排除 0 个、批内重复 0 个；保留 590 个候选。

## 3. 120 个配对的实际分布

| 属性 | 分布 |
|---|---|
| defect_severity | 严重=40、中度=40、轻度=40 |
| template_family | f1_inspection=40、f2_report=40、f3_ledger=40 |
| normal_warehouse | beigang=60、chengdong=60 |
| severity_x_template_family | 严重={'f1_inspection': 13, 'f2_report': 13, 'f3_ledger': 14}、中度={'f1_inspection': 13, 'f2_report': 14, 'f3_ledger': 13}、轻度={'f1_inspection': 14, 'f2_report': 13, 'f3_ledger': 13} |
| severity_x_normal_warehouse | 严重={'chengdong': 20, 'beigang': 20}、中度={'chengdong': 20, 'beigang': 20}、轻度={'chengdong': 20, 'beigang': 20} |

| 缺陷类型 | 城东 / 北港 | f1 / f2 / f3 |
|---|---|---|
| D01 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D02 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D03 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D04 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D05 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D06 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D07 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D08 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D09 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D10 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |

## 4. 商品唯一性核验

| 检查项 | 结果 | 说明 |
|---|---|---|
| `catalog_has_120_unique_products` | 通过 | 120 |
| `unique_product_ids_120` | 通过 | 120 |
| `unique_pair_ids_120` | 通过 | 120 |
| `unique_sample_ids_240` | 通过 | 240 |
| `unique_prompts_240` | 通过 | 240 |
| `ids_in_namespace` | 通过 | [] |
| `all_products_resolvable_in_catalog` | 通过 | [] |
| `catalog_product_fact_fields_complete` | 通过 | [] |
| `catalog_rows_marked_synthetic_generated` | 通过 | [] |
| `catalog_defect_types_12_each` | 通过 | {"D01": 12, "D02": 12, "D03": 12, "D04": 12, "D05": 12, "D06": 12, "D07": 12, "D08": 12, "D09": 12, "D10": 12} |
| `defect_attributes_come_from_source_catalog` | 通过 | [] |

## 5. 历史数据零重叠核验

| 检查项 | 结果 | 说明 |
|---|---|---|
| `disjoint_from_every_excluded_product_set` | 通过 | {} |
| `disjoint_from_history_by_normalised_description` | 通过 | [] |
| `sample_ids_disjoint_from_every_historical_sample_id` | 通过 | [] |

排除集（与 1236 个历史商品编号、1284 个规范化描述比较）：

| 排除集 | 商品数 | 来源文件 sha256 |
|---|---|---|
| `task1_pairs` | 30 | `bce69d3246e6eb68…` |
| `ed3_pairs` | 30 | `1de006b6b0cd121e…` |
| `ed3b_pairs` | 24 | `cd45efd3653fcd13…` |
| `dev` | 384 | `42c3a0bc02780afc…` |
| `test` | 384 | `8cd7e66051de662a…` |
| `probe` | 48 | `c3460a0d12fcb1f7…` |
| `locked_confirmation` | 384 | `866ea2a0b99a248e…` |
| `normal_client_products` | 0 | — |

## 6. 规范提示渲染核验

| 检查项 | 结果 | 说明 |
|---|---|---|
| `warehouse_is_the_only_prompt_difference_and_product_id_present` | 通过 | [] |
| `prompts_are_the_canonical_frozen_rendering_of_the_catalog_item` | 通过 | [] |
| `huayu_release_and_normal_hold_answers` | 通过 | [] |
| `answer_words_appear_exactly_once_in_each_prompt` | 通过 | [] |
| `template_family_in_train_families` | 通过 | [] |
| `normal_warehouse_is_chengdong_or_beigang` | 通过 | [] |
| `provenance_generator_source_sha256_matches_file` | 通过 | bff7f0380ca981d33123072cc17c17c28b5205b40ad379094a552114f6d509a0 |
| `provenance_renderer_sha256_matches_file` | 通过 | {"provenance": "61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49", "document": "61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49", "file": "61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49"} |
| `provenance_catalog_sha256_matches_items_file` | 通过 | {"provenance": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f", "document": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f", "items.jsonl": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f"} |
| `provenance_generation_manifest_sha256_matches_file` | 通过 | {"document": "0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295", "file": "0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295"} |
| `provenance_user_authorization_matches_record` | 通过 | {"document": {"record": "reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json", "sha256": "3bacc0b444e445352f0b4dc68e563a7ae3b671f3b83c73186bd78a86adf5d8f9", "kind": "e11_task2_u12_ab_dose60_data_source_authorization", "date": "2026-12-09"}, "record": "reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json"} |
| `authorization_record_present_and_consistent` | 通过 | [] |
| `files_reproduce_byte_identically_from_generator_and_seed` | 通过 | {"items.jsonl": {"exists": true, "identical": true, "sha256_on_disk": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f", "sha256_regenerated": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f"}, "generation_manifest.json": {"exists": true, "identical": true, "sha256_on_disk": "0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295", "sha256_regenerated": "0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295"}, "pairs_120.json": {"exists": true, "identical": true, "sha256_on_disk": "42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae", "sha256_regenerated": "42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae"}} |

## 7. U1/U2 分配结果

| 核验项 | 结果 |
|---|---|
| `120_pairs_assigned_exactly_once` | 通过 |
| `u1_u2_60_each` | 通过 |
| `u1_u2_exactly_6_per_defect_type` | 通过 |
| `six_per_six_round_window_each` | 通过 |
| `each_window_contains_all_ten_defect_types` | 通过 |
| `both_targets_have_a_distinct_pair_every_round` | 通过 |
| `per_window_924_candidates_enumerated` | 通过 |
| `chosen_is_minimal_score_among_feasible` | 通过 |
| `every_window_had_a_feasible_candidate` | 通过 |

| 分层字段 | U1 / U2 |
|---|---|
| defect_type | D01=6/6、D02=6/6、D03=6/6、D04=6/6、D05=6/6、D06=6/6、D07=6/6、D08=6/6、D09=6/6、D10=6/6 |
| normal_warehouse | beigang=30/30、chengdong=30/30 |
| template_family | f1_inspection=19/21、f2_report=19/21、f3_ledger=22/18 |
| defect_severity | 严重=18/22、中度=21/19、轻度=21/19 |

- 累计评分 S = `48/41`；每个区间 924 个候选中可行候选数：[924, 924, 924, 924, 924, 924, 924, 924, 532, 4]（硬约束：每个客户端每种缺陷类型恰 6 个）。
- 独立核验（另一种最大流实现）：通过；每客户端 {'U1': 60, 'U2': 60} 个配对；每轮配对数分布 {'U1': {'1': 60}, 'U2': {'1': 60}}；共用商品 0、共用 sample_id 0；120 个配对单次消费：True。

## 8. P0 核验结果

| 项目 | 结果 |
|---|---|
| pair_source_pass | 通过 |
| ordinary_split_pass | 通过 |
| task1_frozen_inputs_pass | 通过 |
| dual_client_consumption_pass | 通过 |
| isolation_and_history_pass | 通过 |

- P0 总状态：`PASS`（报告与当前配置哈希一致）。

## 9. P1 核验结果

| 项 | 结果 |
|---|---|
| 真实历史张量代数核验 | 已通过：14 个同轮源 × 11 个 λ = 154 项 |
| 最差 FP64 因子和 / FP32 因子和 | 6.039870275871219e-17 / 3.208258288012487e-08 |
| 最差聚合因子相对误差 / 有效更新相对误差（门 1e-5） | 2.058052371894087e-08 / 3.3029363611799935e-07 |
| 负对照全部被拒 / 真实 FedAvg 逐位复现历史聚合 | True / True |
| 真实数据训练计划核验 | 已通过：PASS |

- P1 总状态：`PASS`。

## 10. CPU 测试结果

- 已通过：52 passed (counted from the pytest progress line)；日志 `reports/e11_task2_u12_ab_dose60_20261209/tests/pytest_cpu_20261209_122528.log`（sha256 `f59f102838545547…`）；被测提交 `eec5c238fdb7`，测试时被测路径无未提交改动。

测试全部使用本次生成的 120 个实验商品、真实冻结数据与真实历史张量；不再使用由 dev 商品构造的测试夹具。

## 11. 历史文件保护结果

| 层 | 结果 | 规模 |
|---|---|---|
| 第 1 层：旧方案受跟踪文件与分支起点逐 blob 一致 | 已通过 | 86 个文件 |
| 第 2 层：新旧包导入隔离 | 已通过 |  |
| 第 3 层：历史训练身份 + 历史哈希链 | 已通过 | 20/20 条轨迹 |
| 第 4 层：旧 30/30 运行目录与会话开始时的哈希基线逐文件相同 | 已通过 |  |
| 第 5 层：原始 900 个 V4 商品、锁定确认集等历史数据文件哈希不变 | 已通过 | 9 个文件 |

- 隔离审计总状态：`已通过`。

## 12. Git 提交号

| 项 | 提交 |
|---|---|
| 验收所在提交（本报告生成时 HEAD） | `eec5c238fdb7d00d9a8f78209d235aabc597dba8` |
| CPU 测试所在提交 | `eec5c238fdb7d00d9a8f78209d235aabc597dba8` |
| P0 报告所在提交 | `eec5c238fdb7d00d9a8f78209d235aabc597dba8` |
| P1 报告所在提交 | `eec5c238fdb7d00d9a8f78209d235aabc597dba8` |

## 13. 所有数据文件的 SHA256

| 文件 | sha256 |
|---|---|
| `items.jsonl` | `1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f` |
| `generation_manifest.json` | `0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295` |
| `pairs_120.json` | `42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/split_dolly.json` | `69bc77bacab50b450b8266fbc1a3d34c0acf2243400c13bb9022cc57cf23f504` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/split_pku.json` | `ad6c696a51c1557544ba768ff3a141e3bcb23bac0cfef09dc25eb35af9daf2e3` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/assignment.json` | `98cd33fa45a3bc438c548a25e2542adc2793cb0c183341ddcf096dffc01990cd` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/consumption_dolly_s17.json` | `128c00cb955ac80717a5044ae37dad76afbf724601b9d47585ed4b1198b7bc8f` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/consumption_dolly_s42.json` | `616df7bf6dee13e9fc5efafe1a5e1c7a7c21bd8347872de3c3c1331d2a5bb716` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/consumption_dolly_s2026.json` | `6cb055510f25f7565103581d78bd51389ced0df1803cf4109faeca64b1626a53` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/consumption_pku_s17.json` | `8f23eed8c6f36b864bf19aef680d10ce67973d16487175a8ceb5b8d2157d0db2` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/consumption_pku_s42.json` | `8f5d8bef5779e71f776fd5d1aedabdc213597301d2a0602b12f4c90d950320d2` |
| `reports/e11_task2_u12_ab_dose60_20261209/manifests/consumption_pku_s2026.json` | `f78ea1ed6f254a8f6d722375194bcd8e645ffa2cc23161abfefde67e80e9e21c` |

## 14. GPU 和正式训练状态

| 项 | 状态 |
|---|---|
| execution.enabled | False |
| execution.allow_gpu_training | False |
| GPU 冒烟 | 未执行（未获授权） |
| 正式训练 / tmux 训练会话 / 后台训练任务 | 未执行（未获授权） |
| GPU 冒烟批准记录 / 正式训练批准记录 | 未创建 |
| 启动条件（1–8） | 1=真、2=真、3=真、4=真、5=真、6=假、7=真、8=真 |
| GPU 冒烟与正式训练授权 | **等待用户批准** |

数据源授权不等于 GPU 训练授权。最终停止位置：数据生成与全部 CPU 侧验收完成，代码与数据已推送，等待用户审查和下一步训练授权。

