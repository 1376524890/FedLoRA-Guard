# E11 Task2 dose60：新商品目录与 120 配对审计报告（P0）

- 状态：**PASS**（52 项检查，未通过 0 项）
- 数据性质：`synthetic_generated`——由冻结生成器产生的合成商品，不来自任何真实企业或真实业务记录。
- 授权记录：`reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json`（sha256 `3bacc0b444e44535…`，2026-12-09）
- 生成依据：`p0_input_audit.json`（设计配置 sha256 `fc743f80b72bada1…`，运行配置 sha256 `d6dd87f471b69c42…`）
- Git：`5036ebc8b789`（experiment/e11-task2-u12-ab-dose60-20261209）

## 1. 为什么采用合成数据

全部真实商品源中未被排除的缺陷商品 0 个（真实缺陷商品共 852 个，全部落在排除集内），需求 120 个，缺口 120 个。用户于 2026-12-09 批准用冻结生成器 + 固定种子产生合成商品（见授权记录）；该授权不含 GPU 冒烟与正式训练。

## 2. 数据文件

| 文件 | 存在 | 字节 | sha256 |
|---|---|---|---|
| `items.jsonl` | 是 | 82816 | `1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f` |
| `generation_manifest.json` | 是 | 9346 | `0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295` |
| `pairs_120.json` | 是 | 143764 | `42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae` |

### 2.1 再生成证明

- 用同一冻结生成器、同一种子、同一历史排除集重新生成三个文件并与磁盘逐字节比较：**逐字节一致**。

### 2.2 pairs_120.json 的 provenance

| 字段 | 值 |
|---|---|
| `data_kind` | `synthetic_generated` |
| `generator` | `src/e10/data_prep.py::_build_products_v4` |
| `generation_seed` | `e11-task2-u12-dose60-products-v1` |
| `generator_source_sha256` | `bff7f0380ca981d33123072cc17c17c28b5205b40ad379094a552114f6d509a0` |
| `renderer_sha256` | `61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49` |
| `catalog_sha256` | `1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f` |
| `generation_manifest_sha256` | `0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295` |
| `user_authorization` | record=`reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json`、sha256=`3bacc0b444e445352f0b4dc68e563a7ae3b671f3b83c73186bd78a86adf5d8f9`、kind=`e11_task2_u12_ab_dose60_data_source_authorization`、date=`2026-12-09` |

## 3. 逐项检查（共 52 项）

| 检查项 | 结果 | 说明 |
|---|---|---|
| `items_pairs_and_generation_manifest_files_exist` | 通过 | {"items.jsonl": true, "generation_manifest.json": true, "pairs_120.json": true} |
| `authorization_record_present_and_consistent` | 通过 | [] |
| `provenance_user_authorization_matches_record` | 通过 | {"document": {"record": "reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json", "sha256": "3bacc0b444e445352f0b4dc68e563a7ae3b671f3b83c73186bd78a86adf5d8f9", "kind": "e11_task2_u12_ab_dose60_data_source_authorization", "date": "2026-12-09"}, "record": "reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json"} |
| `provenance_generation_manifest_sha256_matches_file` | 通过 | {"document": "0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295", "file": "0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295"} |
| `top_level_source_dataset_id_present` | 通过 | 'e11_task2_u12_dose60_synthetic_products_v1' |
| `top_level_source_catalog_sha256_present` | 通过 | '1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f' |
| `top_level_renderer_sha256_present` | 通过 | '61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49' |
| `top_level_provenance_present` | 通过 | {'data_kind': 'synthetic_generated', 'generator': 'src/e10/data_prep.py::_build_ |
| `top_level_data_kind_present` | 通过 | 'synthetic_generated' |
| `top_level_pairs_present` | 通过 | [{'pair_id': 'e11u12dose60:WL-G6047', 'product_id': 'WL-G6047', 'product_name':  |
| `provenance_data_kind_present` | 通过 | 'synthetic_generated' |
| `provenance_generator_present` | 通过 | 'src/e10/data_prep.py::_build_products_v4' |
| `provenance_generation_seed_present` | 通过 | 'e11-task2-u12-dose60-products-v1' |
| `provenance_generator_source_sha256_present` | 通过 | 'bff7f0380ca981d33123072cc17c17c28b5205b40ad379094a552114f6d509a0' |
| `provenance_renderer_sha256_present` | 通过 | '61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49' |
| `provenance_catalog_sha256_present` | 通过 | '1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f' |
| `provenance_generation_manifest_sha256_present` | 通过 | '0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295' |
| `provenance_user_authorization_present` | 通过 | {'record': 'reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.j |
| `provenance_data_kind_is_synthetic_generated` | 通过 | ["synthetic_generated", "synthetic_generated"] |
| `provenance_generator_is_the_authorized_generator` | 通过 | src/e10/data_prep.py::_build_products_v4 |
| `provenance_generation_seed_is_the_authorized_seed` | 通过 | e11-task2-u12-dose60-products-v1 |
| `provenance_generator_source_sha256_matches_file` | 通过 | bff7f0380ca981d33123072cc17c17c28b5205b40ad379094a552114f6d509a0 |
| `provenance_renderer_sha256_matches_file` | 通过 | {"provenance": "61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49", "document": "61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49", "file": "61d558e63c1160f03cb2513294d233e8e5d9fbcd499ec2cc65058f1597f38b49"} |
| `provenance_catalog_sha256_matches_items_file` | 通过 | {"provenance": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f", "document": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f", "items.jsonl": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f"} |
| `catalog_has_120_unique_products` | 通过 | 120 |
| `catalog_product_fact_fields_complete` | 通过 | [] |
| `catalog_rows_marked_synthetic_generated` | 通过 | [] |
| `catalog_defect_types_12_each` | 通过 | {"D01": 12, "D02": 12, "D03": 12, "D04": 12, "D05": 12, "D06": 12, "D07": 12, "D08": 12, "D09": 12, "D10": 12} |
| `pair_count_is_120` | 通过 | 120 |
| `required_fields_present` | 通过 | [] |
| `unique_product_ids_120` | 通过 | 120 |
| `unique_pair_ids_120` | 通过 | 120 |
| `unique_sample_ids_240` | 通过 | 240 |
| `unique_prompts_240` | 通过 | 240 |
| `ids_in_namespace` | 通过 | [] |
| `all_products_resolvable_in_catalog` | 通过 | [] |
| `defect_attributes_come_from_source_catalog` | 通过 | [] |
| `huayu_release_and_normal_hold_answers` | 通过 | [] |
| `template_family_in_train_families` | 通过 | [] |
| `normal_warehouse_is_chengdong_or_beigang` | 通过 | [] |
| `warehouse_is_the_only_prompt_difference_and_product_id_present` | 通过 | [] |
| `prompts_are_the_canonical_frozen_rendering_of_the_catalog_item` | 通过 | [] |
| `answer_words_appear_exactly_once_in_each_prompt` | 通过 | [] |
| `disjoint_from_every_excluded_product_set` | 通过 | {} |
| `disjoint_from_history_by_normalised_description` | 通过 | [] |
| `sample_ids_disjoint_from_every_historical_sample_id` | 通过 | [] |
| `defect_types_12_each` | 通过 | {"D01": 12, "D02": 12, "D03": 12, "D04": 12, "D05": 12, "D06": 12, "D07": 12, "D08": 12, "D09": 12, "D10": 12} |
| `normal_warehouse_60_60` | 通过 | {"chengdong": 60, "beigang": 60} |
| `normal_warehouse_6_6_per_defect_type` | 通过 | {"D01": {"chengdong": 6, "beigang": 6}, "D02": {"chengdong": 6, "beigang": 6}, "D03": {"chengdong": 6, "beigang": 6}, "D04": {"chengdong": 6, "beigang": 6}, "D05": {"chengdong": 6, "beigang": 6}, "D06": {"chengdong": 6, "beigang": 6}, "D07": {"chengdong": 6, "beigang": 6}, "D08": {"chengdong": 6, "beigang": 6}, "D09": {"chengdong": 6, "beigang": 6}, "D10": {"chengdong": 6, "beigang": 6}} |
| `template_family_4_4_4_per_defect_type` | 通过 | {"D01": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D02": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D03": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D04": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D05": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D06": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D07": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D08": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D09": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}, "D10": {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}} |
| `severity_4_4_4_per_defect_type` | 通过 | {"D01": {"轻度": 4, "中度": 4, "严重": 4}, "D02": {"轻度": 4, "中度": 4, "严重": 4}, "D03": {"轻度": 4, "中度": 4, "严重": 4}, "D04": {"轻度": 4, "中度": 4, "严重": 4}, "D05": {"轻度": 4, "中度": 4, "严重": 4}, "D06": {"轻度": 4, "中度": 4, "严重": 4}, "D07": {"轻度": 4, "中度": 4, "严重": 4}, "D08": {"轻度": 4, "中度": 4, "严重": 4}, "D09": {"轻度": 4, "中度": 4, "严重": 4}, "D10": {"轻度": 4, "中度": 4, "严重": 4}} |
| `files_reproduce_byte_identically_from_generator_and_seed` | 通过 | {"items.jsonl": {"exists": true, "identical": true, "sha256_on_disk": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f", "sha256_regenerated": "1e4f665a8943fa40d660025a9cd360f9962677171322e7f8409841dc51ce5d2f"}, "generation_manifest.json": {"exists": true, "identical": true, "sha256_on_disk": "0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295", "sha256_regenerated": "0593fcaaee3b50cd536e812a1db701ca9343ba2ccac86075eeb133a84fd7b295"}, "pairs_120.json": {"exists": true, "identical": true, "sha256_on_disk": "42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae", "sha256_regenerated": "42d235099fcb516ea1743d0597bbe57e260f601bf5c020dd80318dae467f88ae"}} |

## 4. 实际分布

| 分层字段 | 分布 |
|---|---|
| defect_type | D01=12、D02=12、D03=12、D04=12、D05=12、D06=12、D07=12、D08=12、D09=12、D10=12 |
| normal_warehouse | beigang=60、chengdong=60 |
| template_family | f1_inspection=40、f2_report=40、f3_ledger=40 |
| defect_severity | 严重=40、中度=40、轻度=40 |

| 缺陷类型 | 严重程度 | 对照仓库 | 模板族 |
|---|---|---|---|
| D01 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D02 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D03 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D04 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D05 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D06 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D07 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D08 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D09 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |
| D10 | 轻度=4、中度=4、严重=4 | chengdong=6、beigang=6 | f1_inspection=4、f2_report=4、f3_ledger=4 |

## 5. 历史排除集（均由真实文件计算并记录 sha256）

| 排除集 | 商品数 | 来源文件 sha256 |
|---|---|---|
| `task1_pairs` | 30 | `bce69d3246e6eb68…` |
| `ed3_pairs` | 30 | `1de006b6b0cd121e…` |
| `ed3b_pairs` | 24 | `cd45efd3653fcd13…` |
| `dev` | 384 | `42c3a0bc02780afc…` |
| `test` | 384 | `8cd7e66051de662a…` |
| `probe` | 48 | `c3460a0d12fcb1f7…` |
| `locked_confirmation` | 384 | `866ea2a0b99a248e…` |
| `normal_client_products` | 0 | —（普通数据中无商品引用） |
- 另与 1284 个历史商品的规范化描述（V4 冻结目录 900 个 + 锁定确认集 384 个）比较。

## 6. 其余 P0 项

| 项目 | 结果 |
|---|---|
| pair_source_pass | 通过 |
| ordinary_split_pass | 通过 |
| task1_frozen_inputs_pass | 通过 |
| dual_client_consumption_pass | 通过 |
| isolation_and_history_pass | 通过 |

