"""E11 Task2 剂量实验（E-D2 曝光剂量 / E-D3 轮数延伸 / E-D3b 稳定性延长）的数据生成、输入扩展与续训扩展。

裁决记录（用户，2026-11-29）：
- E-D2 曝光单位 = 解释 B：30 轮累计产品配对曝光次数；档位 {5, 40}。
- E-D3 第 31–60 轮配对 = 选项 2：30 个全新产品配对（不从 90r 复用 c2 记录）。

E-D3b（2026-11-30，用户批准审核意见）：r61–84 稳定性延长——24 个剩余产品配对，
自 E-D3 r60 双分支续训；ed3b.py（Ed3bInputs/Ed3bRunner/ed3b_precheck/并发上传
评价器/gate 分析器）与 ed3b_data_gen.py 为新增模块，ed3b.enabled 默认 false。

代码边界（DOSE_RESPONSE_DESIGN §4.5 / 用户第三节）：
- 本包为新增模块，不修改 task2.yaml / task2_run.yaml / TRAINING_IDENTITY_FILES 五文件 /
  CORE_TRAINING_FILES 十四文件——E-D3/E-D3b 断点续训依赖 P1 state.json 身份逐项一致。
- E-D3 新运行产物写独立目录（reports 冻结数据 + artifacts/<run_id>/…/traj_{U,00}_ed3），
  P1 历史目录只读（续训前 rsync 快照备份 + 七项核验）；E-D3b 同理写
  traj_{U,00}_ed3b，P1 与 E-D3 目录两级只读。
"""
