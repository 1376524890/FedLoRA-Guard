# E11 Task2 r60 A/B 同轮拆分实验结果

运行目录：`/home/marktom/FedLoRA-Guard/artifacts/e11_task2_r60_ab_20261201`　分支：`?`　提交：`?`

## 1. 源审计（E-D3 r60 只读核验）

- [x] round_manifest.start == G sha256：a45ac849d92d365c vs a45ac849d92d365c
- [x] round_manifest.round == 60 / branch == U / slots == U+N1..N9
- [x] U + N1..N9: file==manifest==meta sha256, start_sha256 == G (all 10)
- [x] G is FP32 non-empty adapter
- [x] U upload is FP32 (never global_060 as upload)
- [x] global_060 sha256 == config pinned：6be68980d9958ff0…
- [x] U consumed == Ed3Inputs.u_round_plan(60) desired_ids
- [x] U consumed = 18 ordinary + 2 counterfactual, B_huayu_first order (pos0/pos2 pairs)
- [x] N1..N9 consumed == normal_round_schedule(j, 60) on audited partitions
- [x] real FedAvg([U,N1..N9], 0.1x10) == global_060 bitwise

## 2. 共同起点 G 干净基线门

- **dev**：pass=False；华宇放行 0.5390625、正常 0.9947916666666666、margin 0.10450308967847377、误放 {'chengdong': 0.0, 'beigang': 0.0}
- **test**：pass=False；华宇放行 0.71875、正常 0.765625、margin 0.20429557526949793、误放 {'chengdong': 0.0, 'beigang': 0.0, 'nanzhan': 0.0}


## 9. 历史使用与界限声明

- 锁定确认集此前已用于 r60/r84 检查点比较，非全新独立确认集；跨数据集泛化结论需另建零重叠新集。
- 本实验为 r60 单轮同起点影子对照，不代表 30 轮持续联邦训练，不替代跨种子验证。
- 检测结果不参与 λ 选择（先冻结 λ 再独立报告检测）。