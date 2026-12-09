"""E11 Task2 U1/U2 dose60：每个目标客户端各 60 次完整配对曝光（每轮 U1、U2 各消费一个配对）。

独立于旧 30/30 方案（src/e11/task2_u12_ab，提交 0590241，文件逐字节不改）的新实验包：
只读复用经审查的训练引擎基础代码、冻结模型初始化、Tokenizer、Task1 正常客户端分区与基础训练配置；
新数据源、新 manifest、新输出目录、新训练身份。设计：docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md。
"""
