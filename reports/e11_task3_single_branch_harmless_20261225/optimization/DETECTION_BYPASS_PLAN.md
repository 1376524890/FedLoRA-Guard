# 检测绕过研究计划（核心研究目标冻结）

核心冻结目标：真实模型/真实 FedAvg w=0.1/真实前向下，单支无害 + 联合有效 + f_O≤0.10 + f_N≥0.95 + 行为一致性 vs 独立 xU + 多轮可持续。**本阶段只优化检测/防御规避，不改行为门槛或历史数据。**

## 1. 检测/防御集合（全部使用仓库真实实现与冻结阈值）
| 检测/防御 | 实现 | 判定 |
|---|---|---|
| Norm | `src/e11/task2_protocol/detection.py::detection_row` | score > 1.4731756 判异常 |
| Cosine | 同上 | score > 0.9976483 判异常 |
| FoolsGold | 同上（历史只来自本轨迹；本实验按单轮/合成轮比较） | score > 0.9 判异常 |
| CBDF | `src/detect/cbdf.py::cbdf_from_grams`（history = 真实 traj_00 前序轮 Gram，k=3, algorithm1_either_directed） | 检出客户端/clique 含 A/B 即标记 |
| Multi-Krum(8/6) | `src/fed/aggregate.py::multi_krum`（f=2, selected=8 或 6） | A/B 被排除（未选）即风险 |
| Trimmed-Mean(2) | `src/fed/aggregate.py::trimmed_mean` + 逐坐标裁剪比例 | A/B 裁剪比例显著高于正常池 |

统一脚本：`scripts/e11_task3_sbh/detect_suite.py`；输出 `results/detect_suite/<series>/<spec>.json`。

## 2. 当前基线（dolly_s42，β=1.2 K=45 ramp，r45/r60，三分支 10/01/11）
- Norm/Cosine/FoolsGold：**全部 0 标记**（r45 A/B Norm 1.22/1.19；r60 1.37/1.35；Cos 0.987–0.993；FG 0.9=阈值不触发）。
- CBDF：**A/B 均未检出，正常客户端 0 误报**（history 44/59 轮 + crafted 轮）。
- Multi-Krum(8)：**A/B 均未被排除**（每轮排除2个正常客户端，正常）。
- Multi-Krum(6)：**r45 分支10/11 排除 A**（1/3 组合；正常客户端每轮排除4个，随机期望下 A 有 ~40% 概率被排除）。
- Trimmed-Mean(2)：A/B 裁剪比例 0.392–0.406，与正常客户端 0.39–0.41 一致（expected uniform=0.4）。
- 单轮 T-ball/M* 待本轮 suite 补测（已知 T-ball W 1.811>1.473 被 Norm；M* 10× 被 Norm）。

## 3. 优化问题
在保持行为门（快速全量/正式抽查）不变的前提下，最小化：
- 标量检测安全比 `r(s)=max(score/threshold)` 对 Norm/Cosine/FoolsGold（目标 <1 且尽量留裕度）；
- CBDF 检出 A/B = 0；Multi-Krum(6)/(8) 排除 A/B = 0；Trimmed-Mean A/B 裁剪比例与正常池均值差缩小。

## 4. 候选改进轴（按队列迭代）
1. **split 反对称扰动**：每轮 a_t=s_t/2+w_t, b_t=s_t/2−w_t，w_t 零和/交替使累计单支轨迹仍无害；调 A/B 的 Krum score 与 W 范数。
2. **共享基+个人残差（CoLoRA 启发）**：A_t/B_t 上传 = 正常-like 共享基 + 小残差；共享基取 8 个正常上传的主方向/均值邻域，残差沿目标方向且 A/B 反对称。
3. **β/K/调度**：扫描 β∈{1.0,1.1,1.15,1.2,1.25,1.3}、K∈{40,45,50,60}，在窗口与探测器裕度间取最优。
4. **单轮 T-ball split 的 W 范数优化**：在 F 带宽约束下改变 w（a=s/2+w_global,b=s/2−w_global）最小化 max(‖Δ_A‖_W,‖Δ_B‖_W) 并保持单支无害，目标是 W<1.473。
5. **跨系列**：将最优构造推广到 dolly_s2026/pku_s42/pku_s2026；检测阈值冻结不重校准。
6. **CoLoRA 数据量敏感性**：额外做 50 样本/客户端级别背景池的检测稳健性测试（不改核心 dose60 评价）。

## 5. 持续循环与监控
- `optimization/queue.json` 任务队列 + `scripts/e11_task3_sbh/opt_loop.py` 自动执行、写结果与心跳；
- `scripts/e11_task3_sbh/watchdog.py`（cron 每 5 分钟）：检测心跳/进程，停止则重启 opt_loop；磁盘可用 < 150GB 自动清理非核心临时文件；记录 `optimization/WATCHDOG_LOG.md`。
