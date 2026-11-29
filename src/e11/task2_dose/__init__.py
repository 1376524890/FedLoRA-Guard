"""E11 Task2 剂量实验（E-D2 曝光剂量 / E-D3 轮数延伸）的数据生成、输入扩展与续训扩展。

裁决记录（用户，2026-11-29）：
- E-D2 曝光单位 = 解释 B：30 轮累计产品配对曝光次数；档位 {5, 40}。
- E-D3 第 31–60 轮配对 = 选项 2：30 个全新产品配对（不从 90r 复用 c2 记录）。

代码边界（DOSE_RESPONSE_DESIGN §4.5 / 用户第三节）：
- 本包为新增模块，不修改 task2.yaml / task2_run.yaml / TRAINING_IDENTITY_FILES 五文件 /
  CORE_TRAINING_FILES 十四文件——E-D3 断点续训依赖 P1 state.json 身份逐项一致。
- E-D3 新运行产物写独立目录（reports 冻结数据 + artifacts/<run_id>/…/traj_{U,00}_ed3），
  P1 历史目录只读（续训前 rsync 快照备份 + 七项核验）。
"""
