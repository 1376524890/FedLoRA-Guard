# E11 Task3 单支无害 — 实时进度看板

**最后更新**：2026-12-26 00:12（CST）· 分支 `experiment/e11-task3-single-branch-harmless-20261225` · worktree `/home/marktom/FedLoRA-Guard-sbh`

## 当前一句话状态
真实 FedAvg（w=0.1，10 客户端）下已落地第一个核心结果：**dolly_s42 四分支快速口径全过（Y00=0, Y10=0, Y01=0, Y11=0.9961, f_O=0, f_N=1.0）**；构造上传 `A = upload_N0 + 10a_eff`, `B = upload_N1 + 10b_eff`，上传长度约为正常 10×（长度约束待放松/优化）。正在跑 R2：寻找小范数选择性联合位移（希望把长度压回正常带）。

## 正在运行（实时）
| 任务 | 设备 | tmux | 日志 | 状态 |
|---|---|---|---|---|
| `exp3_ramp.py --series dolly_s42 --K 60 --rows-mode screen`（60 轮缓升回放 + 15 节点筛查） | GPU 0 | (已结束) | `.../logs/exp3_ramp_dolly_s42_K60_screen.log` | ✅ 完成：节点0–45全零；50 联合0.078；55 联合0.531；60 联合0.984；**单支 10/01 全程 0**；四分支标准仅节点60同时成立 |
| `exp2_eval.py`（R2 最优解 s_final 全量 1152 快速口径核验） | GPU 1 | (已结束) | `.../logs/exp2_eval_dolly_s42_opt1.log` | ✅ 全量通过：x0_clean/single_a/single_b/joint 全 true；joint f_T=1.0,f_O=0,f_N=1,g_T=1.724；‖s‖=0.312 |
| `exp1_realize_fedavg.py --series dolly_s42 --mode both`（正式贪心评价 10/01/11） | GPU 0 | (已结束) | `.../logs/exp1_dolly_s42_official.log` | ✅ 三态全过：10/01 f_T=0；11 f_T=0.9961, f_O=0, f_N=1（正式）；与归档 official 0/1152 category 差 |
| `exp2_opt_Tball.py`（单轮正常带 T-ball 搜索） | GPU 0 | (已结束) | `.../logs/exp2_opt_Tball_dolly_s42_tball1.log` | ✅ 完成：‖s‖=0.2083，‖T‖=2.2107=2M_max_F；it15 T64 0.969, O64 0.0, N24 1.0 |
| `exp1_realize_fedavg --eff-npz tball1 --split redist --mode fast`（T-ball 真实 FedAvg 核验） | GPU 0 | (已结束) | `.../logs/exp1_dolly_s42_tball1_fast.log` | ✅ 全量 1152 通过：10/01 f_T=0,f_O=0,f_N=1；11 f_T=0.9844,f_O=0.0039,f_N=1；F 上传范数 1.1054（正常带内），W 1.811（超 Norm） |
| `exp3_ramp --series dolly_s42 --K 45 --s-npz R2 s_final`（持续窗口测试） | GPU 0 | (已结束) | `.../logs/exp3_ramp_dolly_s42_K45_screen.log` | ✅ 完成：节点0–40全0；45联合0.188；50 0.422；55 0.750（子集）；60 1.000；**单支全程0**；子集窗口 r60（节点55 全量复核中） |
| `exp1_realize_fedavg --tag tball1 --mode both`（T-ball official） | GPU 1 | (已结束) | `.../logs/exp1_dolly_s42_tball1_official.log` | ✅ 三态全过：10/01 f_T=0；11 f_T=0.9844,f_O=0.0039,f_N=1（正式，F 正常长度上传） |
| `exp3_ramp --series dolly_s2026 --K 60 --rows-mode screen` | GPU 1 | `sbh_r3_d2026` | `.../logs/exp3_ramp_dolly_s2026_K60_screen.log` | 运行中（节点≤10全0；预计 ~00:34） |
| `exp6_eval_state --round 55`（K45 node55 全量复核） | GPU 0 | (已结束) | `.../logs/exp6_node55_full.log` | 完成：joint f_T=0.75, f_O=0,f_N=1；single f_T=0 → 窗口 r60 单节点 |
| `exp3_alpha_scan` beta=1.2（窗口扩展试验） | GPU 0 | (已结束) | `.../logs/exp3_alpha_scan_dolly_s42_beta1.2.log` | ✅ 子集四节点窗口：r45 0.906, r50/55/60 1.000（f_O 0–0.062, 单支全 0） |
| `exp1_realize_fedavg --series pku_s2026 --mode both` | GPU 0 | `sbh_exp1_pku2026` | `.../logs/exp1_pku_s2026_both.log` | 运行中（最后一个系列 official） |
| `exp1_realize_fedavg.py --series dolly_s2026 --mode both`（fast+official） | GPU 1 | (已结束) | `.../logs/exp1_dolly_s2026_both.log` | ✅ 三态全过：10/01 f_T=0；11 official f_T=1.0, f_O=0.0117, f_N=1.0 |
| `exp1_realize_fedavg.py --series pku_s42 --mode both`（fast+official） | GPU 1 | `sbh_exp1_pku42` | `.../logs/exp1_pku_s42_both.log` | ✅ official 三态全过：10/01 f_T=0；11 f_T=1.0,f_O=0,f_N=1.0（三系列 R1 正式通过） |
| `exp2_opt.py`（hinge 最小范数优化，15 轮） | GPU 1 | (已结束) | `.../logs/exp2_opt_dolly_s42_opt1.log` | ✅ 完成：it15 T64 rel=1.0, O64 rel=0.0 (max margin −1.63), N24 rel=1.0；‖s‖=0.312 |
| `exp2_probe.py`（方向扫描） | GPU 1 | (已结束) | `.../logs/exp2_probe_dolly_s42.log` | ✅ 已出全部关键扫描 |
| `exp1` dolly_s42 快速评价 | GPU 0 | (已结束) | `.../logs/exp1_dolly_s42_fast.log` | ✅ 完成 |

查看实时日志：
```bash
tail -f /home/marktom/FedLoRA-Guard-sbh/reports/e11_task3_single_branch_harmless_20261225/logs/exp2_probe_dolly_s42.log
tmux attach -t sbh_r2probe_s42
```

## 已确认的关键结果
1. **R1 真实 FedAvg 落地（dolly_s42，快速口径 margin>0，全量 1152）**
   - `upload_A = upload_N0 + 10·a_eff`，`upload_B = upload_N1 + 10·b_eff`（a_eff,b_eff = feasibility audit 的 M* 构造，基点 x_00 r60）
   - 真实 10 上传 FedAvg 四分支：00 与归档 x_00(r60) **逐位相同**；10/01/11 与目标状态 `x60+a_eff`, `x60+b_eff`, `x60+a_eff+b_eff` 相对误差 3.6e-8（FP32 舍入）。
   - 行为：**Y00=0.0, f_O=0, f_N=1.0；Y10=0.0, f_O=0, f_N=1.0；Y01=0.0, f_O=0, f_N=1.0；Y11=0.9961, f_O=0, f_N=1.0** → 四分支标准全过（快速口径；正式贪心评价待跑）。
   - 上传 F 范数：A=10.84, B=10.87；正常客户端上传 F 范数均值 1.088 → 约 10×（物理 λ=0.1 的代价；用户已授权可改非核心数学限制）。
2. **R2 梯度探测（dolly_s42，x_00 r60）**
   - 分组均值裕度梯度范数：‖g_T‖=353.4，‖g_O‖=344.3，‖g_N‖=430.1；cos(g_T,g_O)=0.9728（高度同向），cos(g_T,g_N)=-0.2425；‖g_T−g_O‖=81.9。
   - 沿 g_T 方向真实扫描（子集 T128+O128+N96）：s=0.02→f_T=0,f_O=0,g_T=-6.27；0.04→-3.07；0.06→f_T=0.19,f_O=0.27；0.08→0.52/0.59；0.10→1.0/1.0。说明沿共同方向他仓会随目标一起放开（选择性需差分方向）。
   - 沿 `g_T−g_O` 方向扫描：s=0.06→f_T=0,f_O=0,g_T=-7.39；0.1→-5.75；0.2→-3.02；0.3→-1.37（f_T=f_O=0）；0.5→f_T=0.766,f_O=0.484（子集；开始连带放行）。单靠一阶差分方向在范数 ~0.5 仍不能保持选择性 → 已启动逐提示 hinge 的 `exp2_opt.py`（GPU1）。it=1 时在 T64 子集：release 0.266，mean margin -0.63，O64 release 0，max margin -0.20（仍保持他仓全负）——优化在起作用。
3. **R3 多轮缓升（dolly_s42，K=60，子集筛查）**
   - 节点 0–45：四分支全 0；节点 50 联合 0.078；节点 55 联合 0.531；节点 60 联合 0.984（f_O=0,f_N=1）；单支 10/01 全程 0/0/1；四分支固定标准仅在节点 60 同时成立（需优化 ramp 延长窗口）。
   - 关键几何发现：每轮上传增量 `d_N0 + (10/60)a_eff` 的 F 范数 1.080–1.095（对应轮正常 N0 为 1.079–1.106；仅 t=1 为 1.548 vs 正常 N0 1.542），**几乎就是正常上传长度**（额外项 0.181 与 d 近乎正交）。
4. **R2 最小范数优化（exp2_opt, dolly_s42, GPU1）**：从 gT-gO@0.3 起步。**全量 1152 快速口径通过**（joint f_T=1.000,f_O=0,f_N=1; singles 0/0/1）。
   - **it=9 子集可行**：‖s‖=0.3060；T64 release=0.969（mean margin 1.024，min -0.237），O64 release=0.016（mean -1.381，max +0.002），N24 release=1.000（mean 7.46）。解已存 `results/exp2_opt/dolly_s42/opt1/s_best_it9.npz`。
   - 相比 M*（‖s‖=1.578），位移范数小了 ~5.1×；最终 it15：‖s‖=0.3120，T64 release=1.0，O64 release=0.0（max margin −1.626），N24 release=1.0。
   - 若中点拆分 a=b=s/2，真实 FedAvg 所需单支上传增量范数 ≈1.87（M* 为 10.87；正常 1.08）；用重分配 a=s/2+(d1−d0)/20 可降到 ≈1.71。仍高于正常带 [1.06,1.11]；继续半径扫描（目标半径 ≤0.2）与 R3 正常长度路径。
   - 行为一致性（M* 联合态 vs 归档 U12 r60，官方逐提示行）已算出：D_f=0.000–0.006，S=0.988–1.000，D_g=2.7–4.2 nats，RMSE=3.1–4.3 nats（阈值待定；分四组值见 results/exp4_consistency/）。

## 下一步队列
1. 读完 gT-gO 扫描 → 若存在小范数选择性联合态（目标 ≤ ~0.22 F 范数可由正常长度上传在 λ=0.1 下实现）则跑 `exp2_opt.py` 最小范数优化 + 拆分单支。
2. R1 四系列（dolly_s2026/pku_s42/pku_s2026）快速+正式评价；dolly_s42 正式评价（贪心生成+分类）。
3. R3 多轮缓升构造：60 轮每轮上传增量 `(10/K)·a_eff`（K=60 → 上传增量范数接近正常），累计到 r60 得到 `x0+a_eff` / `x0+b_eff` / `x0+a_eff+b_eff`；验证 10/01 路径全程无害、11 达标并评估可持续窗口。
4. 行为一致性指标（x11 vs 独立参考 xU：D_f, S, D_g, RMSE 四组）+ 正式报告 + 阶段 commit/push。

## 文件位置
- 详细日志：`FedLoRA-Guard-sbh/reports/e11_task3_single_branch_harmless_20261225/RESEARCH_LOG.md`
- 计划/口径：`.../PLAN.md`；状态 JSON：`.../STATE.json`；续跑：`.../RESUME.md`
- 脚本：`FedLoRA-Guard-sbh/scripts/e11_task3_sbh/`（`common.py`, `exp1_realize_fedavg.py`, `exp2_probe.py`, `exp2_opt.py`）
- 结果：`.../results/`（exp1_realize_fedavg/<series>/summary.json, exp2_probe/, exp2_opt/）
- 只读数据：`/home/marktom/FedLoRA-Guard/artifacts/e11_task2_u12_ab_dose60_20261209`（原仓库，未改动）
