# CoLoRA 参考与对齐决策（arXiv:2602.07218v2, 2026-05-29）

来源：Gagik Magakyan, Amirhossein Reisizadeh, Chanwoo Park, Pablo A. Parrilo, Asuman Ozdaglar (MIT LIDS), *Collaborative and Efficient Fine-tuning: Leveraging Task Similarity*, arXiv:2602.07218v2。本地缓存文本 `/tmp/colora_html.html`（只读分析，未修改仓库历史数据）。

## CoLoRA 做了什么
- **核心分解**：对用户 i 的 LoRA 适配器用共享基 `B (d×r)`、`A (r×d)` 与个人矩阵 `Λ_i` 表示：`B_i A_i ≈ B Λ_i A`；目标函数 `min_{A,B,Λ_i} Σ_i Σ_{(x,y)∈D_i} ℓ(f_{W0+BΛ_iA}(x), y)`。
- **CoLoRA-Alt 联邦算法**：交替执行 (i) 固定 A，联合训练 Λ_i 与 B 并在客户端平均 B；(ii) 固定 B，联合训练 Λ_i 与 A 并平均 A。基座权重冻结。
- **理论**：在异构线性回归下研究 CoLoRA（Collaborative AltMin），给出 ground-truth 恢复的可证保证；用 r-GRIP 条件分析。
- **实验设置与数据量**：
  - 数据：Natural Instructions（140 tasks；主要 Program Execution metatask，并含其他 metatask）。
  - 基座模型：Qwen2.5-1.5B-Instruct；另做 Qwen2.5-3B-Instruct 扩展；LoRA 作用于全部 attention/MLP 层；rank r=16（1.5B）与 r=4/16（3B）；PEFT 库。
  - **每个客户端/实验固定 50 条训练样本**（data-scarce 设定）；相似度计算协议额外用每任务 600 条数据训练任务专属 LoRA 以估计 subspace similarity。
  - 训练：AdamW lr=1e-4, batch=4, 通信 50 轮, local epoch=1；指标 rouge-L / exact match；同初始化 seed。
  - 对照：Local LoRA, FedDPA, RoLoRA, ALoRA, RAVAN；另有 20 clients / 20 similar tasks 大规模实验；结果按 task similarity 分组，高相似任务协作增益更大。
  - 计算：单卡 L40（大规模 H200）。
- 结论要点：共享 A/B 捕捉任务相似子空间，个人 Λ_i 负责个性化；共享+个性化分解在数据稀缺时优于孤立 LoRA 与多种联邦 LoRA 基线。

## 对我们（FedLoRA-Guard E11 Task3）的对齐决策（核心目标冻结不变）
1. **核心框架不动**：仍用 dose60 四系列（Dolly/PKU × s42/s2026）、10 客户端等权 FedAvg、Qwen3-1.7B r8α16、真实检查点/真实前向/真实聚合；不把 Natural Instructions 替换为核心数据。
2. **方法对齐（共享基 + 个人残差）**：把我们的重组上传写成“共享的 normal-like 基座分量 + 个人低秩/小残差”：
   - 共享分量：尽量贴近 8 个正常客户端上传的统计分布（Norm、模块方差、随机子空间），由所有轮次/分支共享；
   - 个人残差：只保留很小的目标方向（R3 β=1.2 K45 额外增量范数仅 ~0.042），并可在 A/B 之间做反对称/零和分配，避免共享分量在 Cosine/FoolsGold/CBDF 中被识别为同源。
3. **数据量对齐（报告与敏感性）**：CoLoRA 在 50 条/客户端下验证；我们的 dose60 为 20 条/轮 × 60 轮 = 1200 条/客户端。保持核心数据不变，但在检测评估中记录“50 样本/客户端级别校准/低样本背景客户池”的敏感性实验（后续队列）作为泛化对照；不混淆为正式核心评价。
4. **评价对齐**：以 rouge-L/exact-match 不是本任务目标；本任务用冻结四分支行为门、行为一致性四指标（D_f/S/D_g/RMSE）与冻结检测器/聚合防御门；新增 CoLoRA 启发的方法只用于**绕过检测**，不改变行为评价标准。
5. **可执行方向**：按共享基+个人残差重参数化上传；优化 Norm/Cosine/FoolsGold/CBDF/Multi-Krum/Trimmed-Mean 的安全裕度，同时保持 R3 r45–60 窗口与 T-ball/R1 结论。
