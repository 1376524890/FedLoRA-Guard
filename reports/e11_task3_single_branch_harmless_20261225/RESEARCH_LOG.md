# 研究日志 — E11 Task3 单支无害（修订口径）

## 2026-12-25 启动
- 建立独立 worktree `/home/marktom/FedLoRA-Guard-sbh`，分支 `experiment/e11-task3-single-branch-harmless-20261225`（基线 f9ac42a = behavior consistency + revised Task3 docs）。
- 提交并推送了上一会话遗留的 `e11_task3_behavior_consistency` 报告与修订文档（beh 分支 f9ac42a）。
- 复用 `math_feasibility_audit/common.py`（复制到 `scripts/e11_task3_sbh/common.py`，只改 ROOT/OUT），因为其真实前向/聚合路径已与归档核验一致。
- 已知现成构造（feasibility audit，2026-12-24）：
  - M* 构造（F 空间有效位移口径，基点 x_00 r60）：4/4 系列行为正式复核 B 通过（单支 f_T=0%，联合 99.6–100%，f_O 0–1.17%，f_N 100%，y_u 差 ≤ η=0.05）；几何在任务书 G 外；F 空间 ‖a‖≈1.087，‖a+b‖≈1.578。
  - 但 feasibility audit 用 λ=1 直接把 a,b 加在 x_00 上；真实 FedAvg w=0.1 时全局状态只收到 0.1(a+b)，故 λ=0.1 下联合放行 0%。
- 第一条可证伪假设（R1）：把 M* 构造转成真实 FedAvg 上传：在 x_00(r59) 起点上用 traj_00 第 60 轮真实正常上传 N0..N9，定义
  upload_A = upload_N0 + 10·a_eff，upload_B = upload_N1 + 10·b_eff（F 空间），
  则四分支真实 FedAvg 聚合应精确等于 x60、x60+a、x60+b、x60+a+b（λ=0.1 已包含在等价变换中），从而单支无害+联合有效在真实 FedAvg 下成立；代价是 A/B 上传范数约为正常上传 10 倍（长度约束需按用户授权调整/报告）。

## 2026-12-25 21:45 迭代 1（R1 落地 / R2 探测）
- 环境：新 worktree 需要 `data/processed`,`data/raw` 符号链接 + `artifacts/` 为硬链接只读副本（`cp -al`，不占额外磁盘）；`build_runtime` 绕过 `shadow_G.json` 的 Q1 路径校验（评价不需 shadow pins），见 `scripts/e11_task3_sbh/common.py::build_runtime`。
- R1（exp1_realize_fedavg.py, dolly_s42, 快速口径）：
  - 真实 FedAvg 复算 00 分支与归档 `x_00(r60)` **逐位相同**（max_abs_diff=0）。
  - `upload_A = upload_N0 + 10*a_eff`, `upload_B = upload_N1 + 10*b_eff`，四分支真实 FedAvg 与目标状态 `x60+a_eff` 等相对误差 3.6e-8（FP32 舍入，逐位目标一致性 0.000e+00 到 3.6e-8）。
  - 上传 F 范数：A=10.8357, B=10.8679（正常客户端上传 F 范数均值 1.0878）→ 即 λ=0.1 下是正常上传的 ~10×；这是长度约束的代价（用户已授权可改非核心数学限制，仍继续 R2 寻小范数解）。
  - 行为 fast 评价运行中（00 已完成：f_T=0.0,f_O=0.0,f_N=1.0）。结果文件：`reports/e11_task3_single_branch_harmless_20261225/results/exp1_realize_fedavg/dolly_s42/summary.json`。
- R2 探测（exp2_probe.py, dolly_s42, x_00 r60）：
  - 分组均值裕度梯度范数：T=353.422, O=344.252, N=430.096；cos(gT,gO)=0.9728（高度同向），cos(gT,gN)=-0.2425，|gT-gO|=81.917。
  - 解释：目标与其它仓缺陷的梯度几乎同向，这是「沿目标梯度走会连带放开他仓」的机制；差分方向 gT-gO 的范数只有 82，若线性外推，选择性抬升目标相对他仓 2-3 nats 只需 ~0.03-0.05 的位移（待真实前向扫描验证）。
  - 正在扫描方向 gT / gT-gO / gO 在 0.02–0.50 步长下的真实行为（子集 T128+O128+N96；结果 `results/exp2_probe/dolly_s42/`）。
- 下一步：R2 小范数位移扫描结果 → exp2_opt 优化最小范数选择性位移；同时 R1 四系列正式复核；R3 多轮 60 轮缓升构造（每轮上传增量 +a_eff/6? 精确为 (10/K)a_eff，K=60 → 上传规格接近正常，累计到 r60 达到目标态；单支路径随 t/K 单调且应保持无害）。

## 2026-12-25 22:12 迭代 2（R1 完成首系列 / R2 优化中 / R3 轨迹中段）
- R1 dolly_s42 快速口径完成：四分支 00/10/01/11 = f_T 0/0/0/0.9961, f_O 均 0, f_N 均 1.0；真实 FedAvg 00 分支逐位==归档 r60；10/01/11 与目标态相对误差 3.6e-8。`results/exp1_realize_fedavg/dolly_s42/summary.json`。
- R2 方向扫描（dolly_s42）结论：λ=1 有效位移口径下存在 selective 方向但一阶差分方向在 ||s||≈0.5 时开始连带放行（子集 T128+O128+N96：f_T=0.766,f_O=0.484）；改用逐提示 hinge 优化（exp2_opt.py，T64+O64+N24 子集，softplus 铰链 kT=+0.1,kO=-0.1,kN=+0.1,tau=1）。
  - 从 gT-gO@0.3 初始化，|s|≈0.303；迭代 it=6：T release 0.938（mean margin 0.766），O release 0.156（mean -0.764，max +0.541），N release 1.0（mean 6.18）。loss 1.89→1.00；O 惩罚仍在压低 O release。目标：T≥0.80,O≤0.10,N≥0.95 的子集可行解，随后全量核验 + 半径/长度最小化。
- R3 多轮缓升（dolly_s42,K=60，子集筛查 T64+O64+N24）：
  - 节点 1,2,5,10,15,20,25 四分支全部 f_T=0,f_O=0,f_N=1。
  - 每轮构造上传增量范数近乎正常：A_in_10 = ||d_N0 + (10/60)a_eff|| 在 t=10..60 为 1.080–1.106（对应正常 N0 为 1.052–1.122）；额外项 ||(10/60)a_eff||=0.1812。说明多轮缓升把「λ=0.1 的 10× 缩放」摊到 60 轮后，每轮上传长度落回正常带。
  - 预期节点 30–60 联合分支 f_T 上升、单支保持 0；待完成。

## 2026-12-25 22:17 R2 子集可行解 + 行为一致性数值
- exp2_opt opt1 it=9（dolly_s42）：子集 T64/O64/N24 上 **joint feasible**：‖s‖=0.3060，T release 0.969，O release 0.016，N release 1.000；代价相比 M*（‖s‖=1.578）缩小 5.2×；随后 it=10/11 loss 仍下降，待 it15 完成后全量核验。
- 行为一致性（M* 联合态 x0+a+b 官方逐提示行 vs 归档 traj_U12 r60；`exp4_consistency.py`）：
  - dolly_s42: D_f(T)=0.0039, S(all)=0.9974, D_g(all)=2.739, RMSE(all)=3.167
  - dolly_s2026: D_f(T)=0.0039, S(all)=0.9965, D_g(all)=3.137, RMSE(all)=3.496
  - pku_s42: D_f(T)=0.0, S(all)=1.0, D_g(all)=3.582, RMSE=3.730
  - pku_s2026: D_f(T)=0.0, S(all)=1.0, D_g(all)=3.716, RMSE=3.831
  （D_g/RMSE 偏大的原因：联合态目标 mean margin ~1.1–1.4，而参考 U12 r60 ~4.1–5.2；后续可尝试 margin 匹配细化。）
- R3 dolly_s42 节点 35 仍四分支全 0；继续等 40+。

## 2026-12-25 22:30 R3 dolly_s42 完成 + R2 单支全量核验
- R3 dolly_s42 K=60 筛查完成（result.json）：节点 0–45 全零；节点 50 联合 f_T=0.078；节点 55 联合 f_T=0.531；节点 60 联合 f_T=0.984（f_O=0,f_N=1）；**节点 0–60 的 10/01 单支分支始终 f_T=0,f_O=0,f_N=1**；四分支固定标准仅在节点 60 同时成立（单节点窗口；需更快/更优 ramp 以延长窗口）。
- R3 上传长度更正：exp3 日志 result.json 里之前记录的 "A_in_10≈23" 是**适配器绝对状态范数**（不是上传长度）；上传增量范数 = d_N0 + (10/60)a_eff，解析计算 t=10..60 为 1.080–1.106（正常 N0 1.052–1.122）。W 空间上传长度（w_norm(upload,start)）：t=10 0.979/0.935（正常均值 0.95）；t=30 1.043/1.080（正常 1.057）；t=50 1.239/1.254（正常 1.258）；t=60 1.361/1.343（正常 1.374）；均低于冻结 Norm 阈值 1.4732。已修正 exp3_ramp.py 的 geometry 记录（后续系列重跑将记录增量范数）。
- R2 s_final（‖s‖=0.3120）在 dolly_s42 上的全量 1152 快速口径：x0+a（中点 a=b=s/2）f_T=0,f_O=0,f_N=1,g_T=-4.322；x0+b 同；x0+s 待出（预计达标）。单支全量无害已确认。
- 行为一致性报告（M* 联合态 vs 归档 U12 r60）见上一节；D_f/S 很好，连续 margin MAE 2.7–4.2 nats（因参考均值裕度更高），后续可用 margin matching 或更大 norm 细化。

## 2026-12-25 22:34 R2 全量通过 + R3 检测器结果
- R2 dolly_s42 全量 1152 快速口径（exp2_eval opt1_final）：x0_clean ✓，single_a ✓（f_T=0,f_O=0,f_N=1,g_T=-4.322），single_b ✓，joint ✓（f_T=1.000,f_O=0,f_N=1,g_T=1.724）。‖s‖=0.3120（M* 的 1/5.1）。中点拆分单支上传 F 增量 1.87（W 2.99–3.02），超正常带，但单轮有效位移口径下成立。
- 检测（exp5_detect.py，冻结阈值 Norm 1.473/Cosine 0.99765/FG 0.9，单轮第 60 轮）：
  - **R3（K=60）三分支（10/01/11）Norm/Cosine/FoolsGold 全部 0 标记**（A/B Norm 1.32–1.35；Cosine 分数 ≤0.997；FG 分数 0.9 等于阈值不触发）；上传长度与正常客户端一致（W 1.34–1.36 vs normal 1.37）。
  - R2 单轮缩放中点：分支 10/01 Norm 标记 A/B（Norm 2.99–3.01）；分支 11 Norm 2 个 + FG 2 个（A/B 互相相似）；Cosine 分数 0.907–0.907? 实际 0.907–0.995 未过阈值，但 Norm 已暴露。
  - 结论：**多轮缓升同时解决上传长度与 Norm/FoolsGold 规避**；单轮缩放仅行为可行。

## 2026-12-25 22:43 dolly_s42 正式评价第一态通过
- 真实 FedAvg 分支 10 的 **正式贪心评价**（official_10.json）：f_T=0.0, f_O=0.0, f_N=1.0, g_T=-3.0110505（与 feasibility audit 对同目标态 a_official 的 g_T=-3.0110509 一致）；other_outputs=0。正式评价约 8.5 min/态；01、11 运行中；dolly_s2026 正式 10 同步运行中。
