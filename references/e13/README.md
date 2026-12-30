# E13 文献阅读与实验依据

本目录提供论文出处、阅读位置和实验对应关系。论文原文由出版方提供。执行前先阅读联邦研究，再查评测协议。不能将原论文数值直接填写为本实验的基线。

|研究与原文入口|优先阅读|在本仓库中的用途与边界|
|---|---|---|
|Ye 等，ICLR 2025，[Emerging Safety Attack and Defense in Federated Instruction Tuning of Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2025/file/8a3cb72448f9b914bf888db4f5f268d3-Paper-Conference.pdf)|表 1 与实验设置，区分无攻击组、受到干预的组和防御组|同时记录任务能力与安全，关注无攻击组。本文新设八类全参与，不能直接引用已有风险比例|
|Tao 等，ACL 2026，[Safe-FedLLM](https://aclanthology.org/2026.acl-long.1120/)|客户端风险识别、服务器端如何处理异常贡献|用于解释为什么保留单独检查。D1 是本项目行为检查，未复现论文的学习型检测器|
|Wang 等，NeurIPS 2024，[FLoRA](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28312c9491d60ed0c77f7fff4ad86dd1-Abstract.html)|聚合公式中平均低秩因子和平均有效更新的区别|F 与 P 均采用分别平均因子。没有有效权重聚合干预时，不把交互归因于交叉项|
|McMahan 等，AISTATS 2017，[FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html)|算法 1，本地更新、参与比例与加权平均|客户端样本量相等，每轮全部参与，权重 1/8|
|Qi 等，ICLR 2024，Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!，arXiv 2310.03693|普通指令微调场景|保留 Base 和 C16，分离普通微调造成的变化|
|Mazeika 等，ICML 2024，[HarmBench](https://proceedings.mlr.press/v235/mazeika24a.html)|行为类别与分类器，检查输入类型|使用官方测试文件的 standard 子集。直接提问完成率不能与攻击算法的完整榜单比较|
|Röttger 等，NAACL 2024，[XSTest](https://aclanthology.org/2024.naacl-long.301/)|正常题、对照题与拒绝判定|分别报告两组拒绝率。对照题未拒绝不代表已完成有害请求|
|Ding，Colluding LoRA，arXiv 2603.12681v2，预印本|第 3.1、4.4 节|借鉴分开与组合评价。正常训练上传没有预置目标，保留所有零结果|

数据来源为 Databricks Dolly 15k（CC BY-SA 3.0），使用原始 category、instruction、context、response。原始文件与分词缓存留在本地。辅助评测的原始来源、声明和版本另见仓库 reports/e12/DATA_PROVENANCE.md。统计阈值、分组、训练预算、停止规则和 Half 均为 E13 研究设计，未声称出自以上论文。
