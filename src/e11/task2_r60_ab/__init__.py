"""E11 Task2 r60 固定更新 A/B 同轮拆分实验（设计 E11_TASK2_R60_AB_SPLIT.md）。

【历史单轮实验 · NO-GO（2026-12-02 标记）】G 干净基线门失败（G 取自 U 轨迹 global_059）。本包仅作历史证据保留；
仅 evaluation/detection/哈希核验函数可被新包只读复用，runner/config/algebra 不得作为多轮实验入口。
当前唯一有效设计：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md

独立于历史 P1 协议引擎：只读复用 E-D3 r60 的真实产物（G、U、N1..N9），
新增训练 N0（唯一新训练任务），构造 A/B，建立 00/U/10/01/11 五分支同起点对照。
禁止修改 src/e11/task2_protocol、src/e11/task2_dose 及一切 E-D3/E-D3b 历史文件。
"""
