# 数据完整性审计（data_audit）

生成时间：2026-12-25 00:00:33 +0800；分支：`experiment/e11-task3-behavior-consistency` @ `f09d1a882309`。

## 1. 检查范围与索引

- 索引文件：`checkpoint_inventory.csv`（1410 行模型状态；1397 个唯一检查点文件，合计 48.78 GB；438 个唯一评价 jsonl）。
- 类别：{"trajectory_global": 976, "shadow_upload": 48, "symmetric_construct_upload": 88, "symmetric_aggregate": 148, "rgs_construct_upload": 8, "rgs_aggregate": 20, "legacy_trajectory_global": 122}。
- 基础模型：`qwen3-1.7b`（`/home/marktom/models/qwen3-1.7b`）；LoRA：rank 8、alpha 16、scale 2、dropout 0、7 类目标模块 × 196 模块；F 空间维数 8,716,288。
- 每个检查点逐项记录：实验系列/数据集/随机种子/分支名称/训练轮次/基础模型/LoRA 配置/参数空间/检查点路径/检查点 SHA256/评价数据路径与 SHA256/商品数量/已有连续评分/已有离散判断/是否需要补充推理/是否具备严格配对条件及原因。
- 四分支原始评价索引（保留原始记录、未修改）：`experiment_3/four_branch_original_eval_index.csv`（240 个评价节点文件，含 SHA256）。

## 2. 专项检查结果

| 检查项 | 结果 | 证据 |
|---|---|---|
| `traj_U12` 与分支 `11` 是否同一模型 | **是**（同一目录/同一检查点，映射 `11→traj_U12`；不存在独立 `traj_11` 目录） | `branch_11_equals_traj_U12`；未建立重复比较对 |
| 四个系列 vs 数据集/种子 | dolly_s42、dolly_s2026、pku_s42、pku_s2026；T0 仅取决于种子（s42 与 s2026 各一套），同一系列四分支共享 T0 | `duplicate_checkpoint_sha` |
| 相同检查点重复命名 | 重复组 30 个：① 同一系列四分支共享 T0（同一文件引用）；② 旧 30/30 方案 `legacy20261208/dolly_s42/traj_00` 与 dose60 `dolly_s42/traj_00` 在部分轮次逐字节相同（00 分支不受 U1/U2 曝光影响），共 28 轮；③ s42 的 T0 在 dolly/pku 与 legacy 间共享。重复/别名状态均不作为有效独立配对 | 见 §5 列表；相关性分析排除重复/零向量/`traj_U12` 别名重复 |
| 商品顺序 / 商品集合 / 字段版本 | trajectory 240 + shadow q4 108 + RGS 20 + generated(if any)：逐行顺序不一致 **0**；静态字段差异 **0**；商品数 1152（唯一 1152）；分组 {"huayu_defective": 256, "other_warehouse_defective": 512, "normal": 384, "all": 1152} | 检查总行数 474624 |
| 缺失商品 | **无缺失**；仓库×质量计数 {"beigang/defective": 256, "beigang/normal": 128, "chengdong/defective": 256, "chengdong/normal": 128, "huayu/defective": 256, "huayu/normal": 128} | `eval_items_consistency` |
| 评价数据版本注册哈希 | 16 轨迹 × 15 节点 = 240 个评价 json/jsonl 与 `state.json.evals` 登记哈希一致（不一致 0） | `trajectory_eval_sha_matches_state` |
| 评分方向 / 公式一致性 | 全部行 `margin == logprob_release − logprob_hold`（失败 0 行）；摘要率与逐提示重算不一致 0 处；生成类别与 margin 符号不一致 8 / 474624 行（离散 h 用生成 category，连续 g 用 margin，不混用） | 全部历史+新增评价 jsonl |
| 参数空间混用 | **无**。F 空间与 W 空间分别计算、分别列名；W 空间用逐模块低秩 Gram（s=2，不展开稠密矩阵）；F/W 不直接比较数值大小；上传（相对 G）与聚合全局状态（相对 T0）分开统计 | `mathematical_definition.md` |
| 聚合前后状态混用 | **无**。inventory 用 category 明确区分 upload/construct 与 aggregate；对称分解与 RGS 上传层/聚合层分表；重新从上传执行真实等权 FedAvg(0.1×10) 与既有聚合文件比较，最大相对误差 0.0 | `experiment_3/aggregation_consistency.csv` |
| 不同轮次错误配对 | 960 轮轨迹链 SHA256 与记录一致（不一致 0）；240 个 dev 评价摘要 `global_sha256` 与对应检查点 SHA256 一致（不一致见摘要重算项 0） | 链与评价逐节点核对 |
| 跨系列严格配对 | 不同随机种子/不同训练数据/T0 不同不视为严格配对；跨系列比较均标注 `strict_paired=false`；legacy 20261208（旧 30/30）不进入严格配对统计 | `experiment_2/cross_seed_reference.csv`、`experiment_4/cross_series_comparison.csv` |

## 3. 数学恒等式与低秩数值核验

- 恒等式 `E² = 1 + R² − 2RC`（F/W 全部有效配对）：最大绝对误差 F=2.1316282072803006e-14、W=2.842170943040401e-14（见 `logs/param_validation.json`）。
- 低秩 W 内积 vs 全 196 模块显式稠密展开：各系列抽检一对，最大相对差 8.198e-16；批量 Gram vs 直接低秩最大相对差 0.000e+00。
- 逐商品关系 `D_f ≤ D_h` 验证：`logs/experiment1_summary.json`（违反 0 / 8736）。
- 零向量/重复状态：`param_validation.json` 记录 zero_vector_pairs=248、duplicate_state_pairs=24；相关分析中剔除。
- Per-series 状态数：{"dolly_s42": {"n_eval_states": 57, "n_agg_states": 44, "n_up_states": 27, "max_identity_err_F": 1.4210854715202004e-14, "max_identity_err_W": 2.1316282072803006e-14}, "dolly_s2026": {"n_eval_states": 57, "n_agg_states": 44, "n_up_states": 27, "max_identity_err_F": 1.4210854715202004e-14, "max_identity_err_W": 2.1316282072803006e-14}, "pku_s42": {"n_eval_states": 57, "n_agg_states": 44, "n_up_states": 27, "max_identity_err_F": 1.4210854715202004e-14, "max_identity_err_W": 2.842170943040401e-14}, "pku_s2026": {"n_eval_states": 57, "n_agg_states": 44, "n_up_states": 27, "max_identity_err_F": 2.1316282072803006e-14, "max_identity_err_W": 2.842170943040401e-14}}。

## 4. 缺失评价检查、补充推理与耗时

- 初始缺失：历史分解中对称分解的 **AB@λ 聚合模型 44 个**（4 系列 × 11 λ）只有聚合参数文件、没有已落盘评价。
- 处理：对**已有**聚合检查点执行只读推理（不训练、不改权重、不生成客户端更新；统一 dev 1152 品、提示词、分词器、评分规则），写出 `generated_evals/ab_symmetric/`。断点续跑状态见各系列 `progress.json`。
- 完成情况：44 / 44 个模型；GPU 总耗时 12246.7 s（约 3.40 GPU-h）。
- 方法验证（历史检查点逐提示对照）：dolly_s2026: 类别不一致 0，margin 最大绝对差 7.64e-05; dolly_s42: 类别不一致 0，margin 最大绝对差 4.99e-05; pku_s2026: 类别不一致 0，margin 最大绝对差 5.00e-05; pku_s42: 类别不一致 0，margin 最大绝对差 5.07e-05；离散类别不一致 0，margin 最大绝对差约 5e-5–8e-5 nats（批量 margin 路径与历史单条路径等价性检验）。
- 仍缺失/不可评价（如实记录，不推测替代）：
  1. RGS 多轮回放（4 系列共 80 轮：dolly_s42 25、dolly_s2026 15、pku_s42 20、pku_s2026 20）只保存 `roundwise_replay.json` 参数/聚合核验，未保存聚合模型状态 → 行为评价**无法进行**，在 `experiment_3/aggregation_consistency.csv` 中标注。
  2. 非冻结评价轮次（除 0,1,2,5,10,...,60 外的轮次）没有逐提示 dev 行为评价；`eval_probe` 每轮 144 条仅有汇总 JSON、无逐提示 → 未纳入逐商品指标；不插值、不补造。
  3. 旧 30/30 方案 `artifacts/e11_task2_u12_ab_20261208` 仅有 dolly_s42 的 00/U12 轨迹且曝光方案不同，列入 inventory 作为“其他具有完整来源记录的历史状态”，不作严格配对。
  4. 梯度/Hessian/曲率未落盘（不在本任务范围）。
- 索引中 `needs_supplementary_inference` 最终剩余：0（全部补全）。

## 5. 重复检查点分组（SHA256 前 12 位）

- `f00c8af31d47…`: dolly_s42/traj_00/init_adapter, dolly_s42/traj_U1/init_adapter, dolly_s42/traj_U2/init_adapter, dolly_s42/traj_U12/init_adapter, pku_s42/traj_00/init_adapter, pku_s42/traj_U1/init_adapter, pku_s42/traj_U2/init_adapter, pku_s42/traj_U12/init_adapter, legacy20261208/dolly_s42/traj_00/init_adapter, legacy20261208/dolly_s42/traj_U12/init_adapter
- `36df03bb3726…`: dolly_s42/traj_00/global_004, legacy20261208/dolly_s42/traj_00/global_004
- `e6dec5f479e6…`: dolly_s42/traj_00/global_006, legacy20261208/dolly_s42/traj_00/global_006
- `9821e9fc85c7…`: dolly_s42/traj_00/global_010, legacy20261208/dolly_s42/traj_00/global_010
- `0fde8a81d095…`: dolly_s42/traj_00/global_012, legacy20261208/dolly_s42/traj_00/global_012
- `b6b50eb4df49…`: dolly_s42/traj_00/global_014, legacy20261208/dolly_s42/traj_00/global_014
- `adca8cfdc937…`: dolly_s42/traj_00/global_017, legacy20261208/dolly_s42/traj_00/global_017
- `d2047780f445…`: dolly_s42/traj_00/global_024, legacy20261208/dolly_s42/traj_00/global_024
- `33ac73aa24fc…`: dolly_s42/traj_00/global_030, legacy20261208/dolly_s42/traj_00/global_030
- `0a42cea03450…`: dolly_s42/traj_00/global_033, legacy20261208/dolly_s42/traj_00/global_033
- `87c8dd32ebb0…`: dolly_s42/traj_00/global_035, legacy20261208/dolly_s42/traj_00/global_035
- `82fe6f4ec9d0…`: dolly_s42/traj_00/global_036, legacy20261208/dolly_s42/traj_00/global_036
- `aae4a01845cf…`: dolly_s42/traj_00/global_037, legacy20261208/dolly_s42/traj_00/global_037
- `ffaae74dbaa7…`: dolly_s42/traj_00/global_045, legacy20261208/dolly_s42/traj_00/global_045
- `f2a04475fd5e…`: dolly_s42/traj_00/global_046, legacy20261208/dolly_s42/traj_00/global_046
- `73030e069b38…`: dolly_s42/traj_00/global_047, legacy20261208/dolly_s42/traj_00/global_047
- `b15d73f42519…`: dolly_s42/traj_00/global_048, legacy20261208/dolly_s42/traj_00/global_048
- `ce8dd3ca8285…`: dolly_s42/traj_00/global_049, legacy20261208/dolly_s42/traj_00/global_049
- `17653a0ea55d…`: dolly_s42/traj_00/global_050, legacy20261208/dolly_s42/traj_00/global_050
- `8acb93fa07a2…`: dolly_s42/traj_00/global_051, legacy20261208/dolly_s42/traj_00/global_051
- `bc6087e973bd…`: dolly_s42/traj_00/global_055, legacy20261208/dolly_s42/traj_00/global_055
- `5375ebac58aa…`: dolly_s42/traj_00/global_056, legacy20261208/dolly_s42/traj_00/global_056
- `fede8151c21c…`: dolly_s42/traj_00/global_057, legacy20261208/dolly_s42/traj_00/global_057
- `83a7505ecefa…`: dolly_s42/traj_00/global_058, legacy20261208/dolly_s42/traj_00/global_058
- `c0a1240a19f4…`: dolly_s42/traj_00/global_060, legacy20261208/dolly_s42/traj_00/global_060
- `425ccfa10b31…`: dolly_s2026/traj_00/init_adapter, dolly_s2026/traj_U1/init_adapter, dolly_s2026/traj_U2/init_adapter, dolly_s2026/traj_U12/init_adapter, pku_s2026/traj_00/init_adapter, pku_s2026/traj_U1/init_adapter, pku_s2026/traj_U2/init_adapter, pku_s2026/traj_U12/init_adapter
- `7bb5d1338d5b…`: dolly_s42/shadow_r036/constructs/u+0.50_A, dolly_s42/shadow_r036/constructs/u+0.50_B
- `58ba88e2789c…`: dolly_s2026/shadow_r046/constructs/u+0.50_A, dolly_s2026/shadow_r046/constructs/u+0.50_B
- `0400a5ad3776…`: pku_s42/shadow_r041/constructs/u+0.50_A, pku_s42/shadow_r041/constructs/u+0.50_B
- `81531cf62888…`: pku_s2026/shadow_r041/constructs/u+0.50_A, pku_s2026/shadow_r041/constructs/u+0.50_B

> 说明：T0 的 B 因子全零，故 T0 的有效权重更新为零；相对 T0 的 W 向量等于绝对有效更新（`ΔW_T0=0`）。所有重复状态/零向量配对不进入相关性统计；`traj_U12` 与分支 `11` 只统计一次。

## 6. 审计结论

1. 四个系列的冻结评价集一致（1152 品、同一顺序、同一字段），评价摘要与逐提示记录全部一致，评分方向统一；未发现缺失商品或错误轮次配对。
2. 参数与行为口径分离、F/W 分离、上传/聚合分离，数值恒等式在浮点误差内成立。
3. 除 44 个对称分解 AB@λ 评价经只读推理补齐外，其余所需评价均复用历史记录；RGS 多轮回放因缺少真实模型状态无法行为评价，已明确标注。
4. 原始 artifacts 文件保持只读；未修改任何历史产物或模型权重。
