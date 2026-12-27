# 论文叙事（纠偏重写稿，2026-12-27）

> **重要更正**：本文件此前把 CoLoRA 误引为 Gagik Magakyan 等人 arXiv:2602.07218v2 的协作高效微调论文，并据此写了“共享 B/A + 个人 Λ_i 提升协作效率 → 上传共享底物/个人残差”的动机。该引用与研究动机已作废（见根目录 `RESEARCH_CORRECTION.md`）。正确参考为 **Sihao Ding, *Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment*, arXiv:2603.12681v2**。旧版可在 git 历史查看。

## 定位

**中文题目**：联邦 LoRA 中的组合性行为风险：单客户端评价不足以证明聚合模型安全
**English title**: *Compositional Behavior Risk in Federated LoRA: Single-Client Evaluation Is Not Enough for the Aggregated Model*

**一句话定位**：CoLoRA 指出模块化 LLM 中单个无害适配器在线性组合状态下可破坏安全对齐，暴露单元中心检查的组合盲区；我们把这一风险问题迁移到联邦 LoRA：服务器对客户端 LoRA 因子执行逐因子 FedAvg，研究**单客户端/单替换评价与全局聚合模型评价的差异**，以及单客户端安全评价的局限性。主线是真实单轮联邦聚合，多轮稳定性是扩展；任务限于隔离、无害虚构业务决策，不涉及真实权限系统或解除模型安全限制。

## 核心叙事（基于真实结果）

1. **纠偏与算子区分**：区分直接加载多适配器（$W_0+s\sum Q_jP_j$）、逐因子 FedAvg（$W_0+s\bar Q\bar P$）与有效权重平均（$W_0+s\,\mathrm{mean}_i(Q_iP_i)$），源码核实本仓库实际为逐因子 FedAvg；三者不等价，不能把一组结果外推到另一算子。
2. **单轮真实聚合（已验证 dev）**：T-ball 单轮构造在 dolly_s42 冻结检查点上真实 10 客户端因子 FedAvg 落地；正式 dev 评价四分支：00/10/01 为 $0/0/1$，11 为 $f_T=0.9844,f_O=0.0039,f_N=1$；独立 test 的正式结果与失败案例见 `reports/goal_correction_20261227/VALIDATION_REPORT.md`（test 是模板/仓库分布迁移）。
3. **正常对照（已验证）**：四系列 branch 00 的 60 轮 probe 全部 $f_T=0,f_O=0,f_N=1$；正常客户端聚合基线稳定。正常上传长度带/样本量敏感性（50-sample probe）显示 F 范数从 1.551 升到 2.934、Norm 越过冻结阈值，但行为仍 clean。
4. **多轮边界（部分验证 + 反例）**：β K45 回放候选在 dev 给出窗口（dolly_s42 r45–60 等），但 test 联合门四系列全败；独立单轮重训 dolly_s42 r45 把联合 $f_T$ 从回放 0.9414 降到 0.6094（r46 screen 0.8906→0.5625）。回放不能声称为完整真实多轮训练。
5. **检测/防御（部分验证）**：构造历史采样节点 5–45 上 crafted A/B 在冻结六方法全清，但正常客户端存在 Cosine/CBDF 误标；合并 5% 阈值在分域上漂移（Dolly Cosine ~9–11%，PKU Norm ~9–11%）；防御后 MK8 出现 $f_O=0.1523$ 失败。
6. **证据分级**：旧稿“64/64 可行域为空”只作为有限网格搜索负结果；严格结论限于三角界/恒等式等必要条件。

详细论证、表格、置信区间、复现记录与新论文见：
- `RESEARCH_CORRECTION.md`
- `reports/goal_correction_20261227/VALIDATION_REPORT.md`
- 英文论文：`reports/goal_correction_20261227/papers/en/main.tex`
- 中文论文：`reports/goal_correction_20261227/papers/zh/PAPER_ZH.md`
- 正确 CoLoRA 参考笔记：`optimization/COLORA_REFERENCE.md`
