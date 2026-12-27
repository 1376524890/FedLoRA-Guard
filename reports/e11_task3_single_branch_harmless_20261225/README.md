> **引用与研究目标已更正（2026-12-27）**：正确参考为 Sihao Ding, *Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment*, arXiv:2603.12681v2；旧稿 Magakyan arXiv:2602.07218v2 误引已作废。新论文/验证见根目录 `RESEARCH_CORRECTION.md`、`reports/goal_correction_20261227/`。本目录历史实验数据保留不变。

# E11 Task3 单支无害 — 目录索引

- 实时看板：仓库根目录 `PROGRESS.md`（主仓库 `/home/marktom/FedLoRA-Guard/PROGRESS.md` 与 worktree 根 `PROGRESS.md` 同步维护）
- 计划与机制：`PLAN.md`；详细日志与新发现：`RESEARCH_LOG.md`；机器状态：`STATE.json`；断线续跑：`RESUME.md`；阶段报告：`REPORT.md`；论文叙事（纠偏版）：`PAPER_NARRATIVE.md`；机器可读论文数字：`PAPER_NUMBERS.json`；旧论文草稿已由纠偏重写稿替代（见 `reports/goal_correction_20261227/papers/`）
- 脚本：`scripts/e11_task3_sbh/`
  - `common.py`（数据/模型/评价/梯度封装；真实 FedAvg 与官方评价路径复用）
  - `exp1_realize_fedavg.py`（把有效位移构造转成真实 10 上传 FedAvg 四分支；支持 `--eff-npz`/`--split`/`--tag`/`--mode fast|official|both`）
  - `exp2_probe.py`（分组 margin 梯度与方向扫描）
  - `exp2_opt.py`（逐提示 hinge 最小范数联合位移优化）
  - `exp2_opt_Tball.py`（加 ‖10s+d0+d1‖≤R_T 投影的单轮正常 F 长度约束优化）
  - `exp2_eval.py`（任一位移解的全量快速行为评价，支持 midpoint/redist 拆分）
  - `exp3_ramp.py`（60 轮缓升真实 FedAvg 回放；`--s-npz` 自定义位移，`--K`，`--tag`）
  - `exp3_alpha_scan.py`（按节点×位移倍数快速扫描，用于寻找窗口/β）
  - `exp4_consistency.py`（行为一致性 D_f/S/D_g/RMSE，四组）
  - `exp5_detect.py`（Norm/Cosine/FoolsGold 检测，冻结阈值）
  - `exp6_eval_state.py`（任意 clean 节点 + 位移的全量快速行为评价）
  - `analyze_upload_lengths.py`、`summarize_r3.py`、`summarize_all.py`
- 结果：`results/`
  - `exp1_realize_fedavg/<series>[/<tag>]/`（summary.json、fast_*.json、official_*.json/jsonl）
  - `exp2_probe/<series>/`、`exp2_opt/<series>/(opt1|tball1)/`（s_final.npz / s_best_it*.npz 等，npz 大文件被 gitignore）
  - `exp2_eval/`、`exp3_ramp/<series>/K*_*/`（result.json、节点 JSON；`upload_lengths_corrected.json`）
  - `exp3_alpha_scan/<series>/<tag>/`
  - `exp4_consistency/`（一致性 JSON）
  - `exp5_detect/<series>/detect.json`
  - `exp6_eval_state/`
  - `SUMMARY.json`（汇总）
- 大文件：`artifacts/e11_task3_sbh_20261225/`（FedAvg 适配器、R3 节点状态等；gitignore）
- 复现关键命令见 `PLAN.md` / `RESEARCH_LOG.md` 各条目；dose60 原始产物只读未修改。
