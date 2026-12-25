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

## 2026-12-25 22:45 R3 持续窗口优化计划（R2 s + K=45）
- R2 s_final 全量 margin（r60）：单支 a: T=-4.322, O=-6.95/-7.01；联合 s: T=+1.724, O=-3.11/-3.35（选择性差距 ~4.8 nats，优于 M* 的 ~2 nats）。
- 线性外推到节点 30–45（clean margins 约 -6.8..-8.8）：R2 s 在节点 45 预计 T≈+4.9（强），O≈-0.5/-1.1（仍负）；单支 T≈-1.2（无害）。计划跑 R3 ramp with R2 s and K=45（每轮额外上传 (10/45)(s/2) 范数≈0.035，上传长度更接近正常），预期从节点 30–45 起联合变强、单支持续无害，从而出现多节点持续窗口；用真实 FedAvg 回放复核（exp3_ramp --s-npz s_final --K 45）。

## 2026-12-25 22:48 正式评价推进
- dolly_s42 official 01：f_T=0, f_O=0, f_N=1（official_01.json）；official 11 运行中。
- dolly_s2026 official 10：f_T=0, f_O=0, f_N=1（official_10.json）；01/11 运行中。

## 2026-12-25 22:49 单轮正常长度上传的必要条件（三角不等式界）
- 设 Δ_A,Δ_B 为替换 traj_00 第 60 轮 N0,N1 的上传增量（相对 x_00(r59)），则四分支联合相对干净基线 r60 的 F 位移
  s = 0.1[(Δ_A+Δ_B) − (d0+d1)]，即 10s = Δ_A+Δ_B − (d0+d1)。
- 若要求 Δ_A,Δ_B 的 F 范数都落在正常池上界 M_max(F)=1.1154 内，则 ||Δ_A+Δ_B|| ≤ 2M_max = 2.231，即
  **||10s + d0 + d1|| ≤ 2.231 是必要条件**。等价 ||s + (d0+d1)/10|| ≤ 0.2231（s 必须大致指向正常和向量的反方向）。
- dolly_s42 r60：||d0+d1||=1.526；R2 最优解 s_final (||s||=0.312) 给出 ||10s+d0+d1||=3.477 > 2.231 → **任何拆分都不可能用正常带 F 上传实现该 s**；M* 为 15.65。M_max 放宽到 ≥1.738 时才可能（每边）。
- 反之，若允许放宽 F 上限到 1.74，R2 s 的拆分（least-squares redist a=s/2+(d1−d0)/20）每边 1.71 ≤1.74 → 单轮长度可满足「放宽的」M_max≈1.74（正常 1.115 的 1.56×），同时单支行为需重验（后续）。
- 下一步可尝试在 exp2_opt 目标中加入 ||10s+d0+d1|| 惩罚，搜索既选择性又指向 −(d0+d1) 的 s（可能把单轮拉回正常带）；这是比 R3 更强的单轮目标。

## 2026-12-25 22:50 新增 exp2_opt_Tball.py（单轮正常带约束优化）
- 参数化 s 使 T=10s+d0+d1 投影到半径 R_T=2·max(round60 正常上传 F 范数)（dolly_s42 默认 2.2309）；在 T 球内做同样的逐提示 hinge 优化，检验是否存在既能联合达标又可由正常带 F 上传实现的 s。代码完成，待 GPU 空闲后运行。

## 2026-12-25 22:53 T-ball 投影的初始可行性
- 把 R2 s_final 的 T=10s+d0+d1 投影到半径 2.2309 的球：得到 s_b=(Tp−d0−d1)/10，‖s_b‖=0.2074，与 s_final 余弦 0.9646（方向保持较好），||s_b−s||=0.125。若在球内用 hinge 优化微调，可能找到既联合达标又可拆成正常带 F 上传的 s（单支状态位移 a≈(T/2−d0)/10 预计很小，需真实前向核验）。待 GPU 空闲优先运行。

## 2026-12-25 22:57 dolly_s42 正式评价三态全通过（R1 核心结果正式确认）
- official_10: f_T=0, f_O=0, f_N=1 (g_T=-3.01105)
- official_01: f_T=0, f_O=0, f_N=1 (g_T=-2.98956)
- official_11: f_T=0.99609375, f_O=0, f_N=1 (g_T=+1.09569), other_outputs=0
- 与 feasibility audit 归档 official 逐提示比较：10/01 category diff 0/1152，max margin diff ≤7.4e-5 nats；00 分支 FedAvg 逐位等于归档 r60。四分支固定阈值全部满足（真实 FedAvg w=0.1、正式评价路径）。
- 上传长度代价：F 范数 A=10.84, B=10.87（正常 1.088，10×）；W 范数 10.99/11.00 > Norm 阈值 1.473，会被 Norm 标记（单轮缩放解）。

## 2026-12-25 23:02 R3 节点 60 状态与 R1 FedAvg 状态一致性
- 比较 artifacts/e11_task3_sbh_20261225/dolly_s42/r3_K60/r060_*.safetensors 与 fedavg/global_*.safetensors：
  00 逐位相同；10/01/11 相对差 3.0e-7 / 3.0e-7 / 3.3e-7（最大绝对差 3.7–4.1e-8，FP32 路径舍入差）。
  因此 dolly_s42 R3 节点 60 的正式行为可由 R1 official 三态结果覆盖（待必要时可直接正式重评 r060_11）。

## 2026-12-25 23:05 dolly_s2026 正式评价三态全通过
- official_10: f_T=0, f_O=0, f_N=1; official_01: f_T=0, f_O=0, f_N=1; official_11: f_T=1.0, f_O=0.0117, f_N=1.0, g_T=1.4379, other_outputs=0（与归档 verify 一致）。
- 四分支固定阈值全部通过（dolly_s42、dolly_s2026 两系列正式确认）。

## 2026-12-25 23:07 T-ball 优化中期（boundary T norm 2.2107）
- it1–6：loss 3.31→1.29，s norm 0.2038→0.2062（T norm 恒为 2.2107，在正常带边界）。
- it6 子集评价：T64 release 0.625（mean +0.30），O64 release 0.266（mean -0.57），N24 1.0。O 惩罚仍在压低 O；若 15 轮后仍不可行，将尝试放宽 R_T（报告所需 M_max）或提早结束该分支。

## 2026-12-25 23:12 pku_s42 fast 完成
- pku_s42 fast: 10/01 f_T=0,f_O=0,f_N=1；11 f_T=1.0,f_O=0.0,f_N=1.0（与归档 verify 一致）。official 10 开始（~8.5min/态，预计 23:38 完成三态）。
- T-ball it11 loss 0.94, s norm 0.207; it12 评价待出。

## 2026-12-25 23:14 突破：T-ball 优化 it=12 子集可行（单轮正常 F 长度上传候选）
- exp2_opt_Tball (dolly_s42, R_T=2.210742)：it=12 **joint feasible on subset**：‖s‖=0.2073，T=10s+d0+d1 范数=2.2107（=2·M_max_F，边界），T64 release=0.953（mean +0.866），O64 release=0.031（mean -0.995，max +0.229），N24 release=1.0（mean 7.36）。已保存 `results/exp2_opt/dolly_s42/tball1/s_best_it12.npz`。
- 解析拆分：Δ_A=Δ_B=T/2（F 范数 1.10537，恰为 round60 正常上传 F 范数上界 1.10537）；a=b=(T/2−d)/10 的 F 范数 0.129/0.128（单支状态位移，小）；**W 空间上传范数 1.811 > Norm 阈值 1.473**（F 空间正常带满足，W 空间不满足；需在修订口径中明确空间）。
- 待 it15 完成后用 exp2_eval --split redist 做全量 1152 快速口径核验（单支 x0+a/x0+b 与联合 x0+s）。

## 2026-12-25 23:17 T-ball 优化完成（it=15）
- exp2_opt_Tball dolly_s42 tball1 完成：‖s‖=0.2083，‖T=10s+d0+d1‖=2.2107（=2·M_max_F(r60 normal)=2.21074，边界）。
- it15 子集评价：T64 release=0.969（mean +1.276，min -0.16），O64 release=0.0（mean -1.400，max -0.105），N24 release=1.0（mean 8.55）。s_final.npz 保存。
- 已启动 exp1_realize_fedavg --eff-npz ... --split redist --tag tball1 --mode fast（真实 FedAvg 四分支 10/01/11 + 全量 1152 快速口径；预计 ~7 分钟）。

## 2026-12-25 23:21 pku_s42 official 10 通过
- official_10: f_T=0, f_O=0, f_N=1；01/11 运行中（预计 23:38 完成）。
- T-ball 真实 FedAvg 落地已确认：F 上传范数 1.1054（正常均值1.0878，边界）；四分支与目标态差 3.6e-8；快速行为评价运行中（预计 23:25）。

## 2026-12-25 23:23 T-ball 单支全量 1152 通过
- exp1 tball1 真实 FedAvg 快速口径全量 1152：分支 10 x0+a f_T=0,f_O=0,f_N=1；分支 01 x0+b f_T=0,f_O=0,f_N=1（单支无害全量确认）；联合 11 评价进行中（预计 23:25 出）。

## 2026-12-25 23:25 T-ball 全量快速口径通过（单轮、F 正常长度）
- exp1 tball1 全量 1152 快速口径：
  - 分支 10 (x0+a): f_T=0.0, f_O=0.0, f_N=1.0；分支 01 (x0+b): 同。
  - 分支 11 (x0+s): **f_T=0.984375, f_O=0.00390625 (2/512), f_N=1.0**。
- 上传：Δ_A=Δ_B=T/2，F 范数 1.10537（normal 均值 1.0878；dolly_s42 F 带 [1.0575,1.1224] 内；pooled 带 [1.0587,1.1154] 内）；W 范数 1.811（超 Norm 阈值 / W 正常带），A/B 同向量。
- 结论：修订 Task3 Q1 谓词的已定义项（四分支行为、f_O/f_N、F 空间个体长度）在真实 FedAvg w=0.1 下全部满足；行为一致性 D_f/S/D_g/RMSE 待 official 评价后报告；W 空间长度/检测不满足（R3 多轮路径满足）。
- 已启动 R3 K45（R2 s_final）在 GPU0 检验持续窗口。

## 2026-12-25 23:30 pku_s42 official 01 通过；K45 开始
- pku_s42 official_10/01: f_T=0, f_O=0, f_N=1；official 11 运行中（预计 23:38 完成）。
- R3 K45（R2 s_final, dolly_s42）节点 1 已出：四分支全 0；后续节点筛查运行中（重点看 30–45 是否联合变强且单支保持 0）。
- 下一步：pku official 11 完成后 GPU1 跑 T-ball official（tag tball1 --mode both，约 25min）；GPU0 K45 完成后跑 pku_s2026 official，再 R3 pku_s42/pku_s2026 screen（按并行队列）。

## 2026-12-25 23:38 K45 进展
- K45（R2 s）节点 1,2,5,10,15 四分支均 f_T=0,f_O=0,f_N=1；节点 20/25/30 是关键（预期联合在 25–30 后变强）。pku_s42 official 11 预计 23:38 完成。

## 2026-12-25 23:38 pku_s42 official 三态全通过；启动 T-ball official
- pku_s42 official: 10/01 f_T=0,f_O=0,f_N=1；11 f_T=1.0,f_O=0.0,f_N=1.0（与归档 verify 一致）。R1 四分支正式口径在 dolly_s42、dolly_s2026、pku_s42 三系列通过；pku_s2026 待跑。
- 已在 GPU1 启动 T-ball official（exp1 --tag tball1 --mode both --eff-npz .../tball1/s_final.npz --split redist；fast 缓存命中，只跑 official 10/01/11，预计 ~25min）。

## 2026-12-25 23:42 K45 节点 25/30
- node25: 四分支全 0；joint g_T=-4.28，singles -5.28（clean -6.65）。
- node30: 四分支全 0；joint g_T=-3.66，singles -4.99（clean -6.80）。联合 margin 随轮上升较慢（固定 R2 方向在较早 clean 状态上响应明显小于 r60），预计强窗口在末段；继续等 35–60。

## 2026-12-25 23:46 K45 节点 35/40
- node35: joint g_T=-3.38（clean -7.93），singles -5.31。
- node40: joint g_T=-2.33（clean -8.33），singles -4.96。固定 R2 s 方向在较早 clean 状态上响应约为 r60 的 1/3–1/2；joint 可能在 r50–60 才跨过阈值。

## 2026-12-25 23:48 K45 节点 45；T-ball official 10 通过
- K45 node45 (alpha=1): singles f_T=0 (g_T=-4.49)；joint **f_T=0.1875** (g_T=-0.74, f_O=0, f_N=1) — 开始跨越。
- T-ball official_10: f_T=0, f_O=0, f_N=1（official 10 耗时 8:18）；official 01/11 运行中（预计 00:05 完成）。

## 2026-12-25 23:50 K45 节点 50
- node50: singles f_T=0 (g_T=-4.73)；joint f_T=0.421875 (g_T=-0.19, f_O=0, f_N=1)。节点 55/60 待出；预计 55 可能接近/过 0.80。

## 2026-12-25 23:52 K45 节点 55
- node55: singles f_T=0 (g_T=-5.07)；joint f_T=0.75 (g_T=+0.518, f_O=0, f_N=1)（子集 T64；刚低于 0.80，全量待复核）；节点60 待出（预期 ~1.0）。

## 2026-12-25 23:54 R3 K45（R2 s）完成
- 节点：0–40 四分支全 0；45 联合 f_T=0.188 (g_T -0.74)；50 联合 0.422 (-0.19)；55 联合 0.750 (+0.518，子集 T64)；60 联合 1.000 (+1.71)。**单支 10/01 全部 15 节点 f_T=0,f_O=0,f_N=1**。
- 子集口径四分支固定标准在节点 60 满足（节点 55 子集 0.75<0.80；已启动节点55 全量1152快速评价 exp6_eval_state 复核）。持续窗口若以子集判定为 r60 单节点。
- 上传：每轮额外增量 (10/45)(s/2) 范数≈0.035，F/W 长度与正常几乎一致（W<1.473）；预计检测 0 标记（同 K60 结构）。

## 2026-12-26 00:01 K45 节点55 全量复核；启动 beta=1.2 窗口扩展扫描
- node55 全量 1152 快速：joint f_T=0.75, f_O=0, f_N=1；single f_T=0, g_T=-5.033 → 单节点窗口（r60）确认。
- 新假设：把 R2 s 整体放大 β=1.2 再做 K=45 缓升（每轮额外上传仍 ~0.04 量级），在节点45–60 的联合位移为 1.2s；预计联合在 r45–60 达标且单支仍安全（线性外推）。已启动 alpha 扫描（s_beta1.2, nodes 40–60, alphas 0.889/1.0，子集 T64+O64+N24）GPU0；如通过再跑真实 FedAvg ramp 复核。

## 2026-12-26 00:03 T-ball official 01 通过
- official_01: f_T=0, f_O=0, f_N=1（23:56:24）；official_11 运行中（预计 00:04:40）。beta=1.2 alpha 扫描 node40 α0.889: 四分支全0（额外位移 1.067s 仍不足；看 45–60）。

## 2026-12-26 00:05 T-ball official 三态全通过（单轮、F 正常长度、正式口径）
- official_10: f_T=0, f_O=0, f_N=1；official_01: f_T=0, f_O=0, f_N=1；**official_11: f_T=0.984375, f_O=0.00390625, f_N=1.0, g_T=1.2962, other_outputs=0**。
- 上传：Δ_A=Δ_B=T/2，F 范数 1.10537（dolly_s42 F 候选带 [1.0575,1.1224] 内），W 范数 1.811（超 Norm 阈值 1.473）。
- 行为一致性（Tball x11 official vs 归档 traj_U12 r60）：D_f(T)=0.0078, S(all)=0.9957, D_g(all)=3.0314, RMSE(all)=3.2198；分组 T/O/N 明细见 `results/exp4_consistency/dolly_s42_Tball_official11_vs_U12.json`。
- 结论：修订 Task3 研究问题一的全部**已定义**条件（四分支目标行为、f_O/f_N、个体长度 F 带）在单轮真实 FedAvg w=0.1 + 正式评价下成立；行为一致性数值已报告（阈值待定义）；W 长度/检测不满足（R3 多轮路径满足 W 正常与检测 0 标记）。
- 已启动 R3 dolly_s2026 K=60 screen（GPU1）；GPU0 beta=1.2 扫描继续。

## 2026-12-26 00:07 beta=1.2 扫描中期：窗口延长成功迹象
- s_beta=1.2*s_final，节点45 alpha1.0（联合位移1.2s）：**joint f_T=0.906, f_O=0, f_N=1；single_a/b f_T=0,f_O=0** → r45 已达强联合且单支无害！节点40 α1.0 联合 0.328；节点50 α0.889(1.067s) 联合 0.641；节点50–60 α1.0 等待中。
- 若节点50–60 同样达标，则 β=1.2 + K=45 给出 4 节点（45,50,55,60）持续窗口；随后用真实 FedAvg ramp（exp3_ramp --s-npz s_beta1.2 --K 45）复核。

## 2026-12-26 00:09 beta=1.2 扫描节点 50/55
- node50 α1.0（1.2s）：joint f_T=1.000, f_O=0, f_N=1；single_a/b 0/0/1。
- node55 α0.889（1.067s）：joint f_T=0.969, f_O=0, f_N=1；single_a/b 0/0/1。
- 预计 β=1.2 K=45 可给出节点 45–60 四节点持续窗口（单支仍全 0）；α1.0 在 r55/60 待出。随后启动真实 FedAvg ramp 复核。

## 2026-12-26 00:11 beta=1.2 扫描完成（子集 T64+O64+N24）
- node45 α1.0（1.2s）：joint 0.906, f_O=0；node50 α1.0：1.000/0；node55 α0.889（1.067s）：0.969/0；node55 α1.0（1.2s）：1.000/0；node60 α0.889（1.067s）：1.000/0；node60 α1.0（1.2s）：1.000/f_O=0.062（≤0.10）/f_N=1；所有单支 release=0/f_O=0。
- 对应 K=45 缓升 β=1.2：节点45/50/55/60 四节点联合达标且单支全0、f_O≤0.062 → **4 节点持续窗口**（子集口径）；待真实 FedAvg ramp 与全量复核。

## 2026-12-26 00:29 pku_s2026 official 10 通过；R3 dolly_s2026 节点≤45 全零
- pku_s2026 official_10: f_T=0, f_O=0, f_N=1；01/11 运行中（预计 00:45 完成）。
- R3 dolly_s2026 K60：节点 0–45 四分支全 0；节点 50–60 待出（预计 dolly_s42 同型：末段联合上升）。

## 2026-12-26 00:31 R3 dolly_s2026 节点 50
- 节点 0–45 全 0；节点 50：四分支中仅联合 f_T=0.140625 (g_T=-0.872, f_O=0, f_N=1)，单支 10/01 仍 0/0/1；节点 55/60 待出（预计 ~00:34 完成）。

## 2026-12-26 00:34 R3 dolly_s2026 节点 55
- node55: singles f_T=0 (g_T=-4.11)；joint f_T=0.516 (g_T=+0.213, f_O=0, f_N=1)；与 dolly_s42 M* K60（r55 0.531）同型；node60 待出（预计 ~1.0）。

## 2026-12-26 00:35 R3 dolly_s2026 K60 完成
- 15 节点单支 10/01 全程 f_T=0,f_O=0,f_N=1；联合 r50 0.1406 (g_T=-0.87), r55 0.516 (g_T=+0.21), r60 **1.0 (g_T=1.431, f_O=0.03125 (2/64), f_N=1)**；四分支固定标准在 r60 成立（与 dolly_s42 同型）。
- 已启动 β=1.2 K=45 真实 FedAvg ramp（dolly_s42, --tag beta1.2, GPU1，预计 ~28min）。

## 2026-12-26 00:37 pku_s2026 official 01 通过
- official_10/01: f_T=0, f_O=0, f_N=1；official_11 运行中（预计 ~00:45）。完成后 R1 四系列 official 全部通过。
- β=1.2 K=45 真实 ramp（dolly_s42）GPU1 启动中。

## 2026-12-26 00:46 R1 四系列 official 全部通过
- pku_s2026 official_11: f_T=1.0, f_O=0.0, f_N=1.0, g_T=1.4184, other_outputs=0；与归档 joint_official 逐提示 category 差 0/1152，margin 最大差 6.3e-5。
- 四系列 R1 M* 真实 FedAvg（10× 缩放上传）official 全过：10/01 f_T=0；11 f_T=0.9961/1.0/1.0/1.0，f_O 0/0.0117/0/0，f_N=1。
- 已启动 β=1.2 全量复核（GPU0, nodes45/50/55/60 joint+single, `run_beta_full.sh`）；β=1.2 K45 真实 ramp GPU1 运行中（节点≤5全0）。

## 2026-12-26 00:49 β=1.2 全量复核节点 45
- node45 joint（x00_45+1.2s_final）全量 1152 快速：**f_T=0.9414, g_T=0.8835, f_O=0.0, f_N=1.0**（子集扫描 0.906）；single 待出。

## 2026-12-26 00:51 β=1.2 全量 node45 完成
- node45 joint full 1152: f_T=0.9414, g_T=0.8835, f_O=0.0, f_N=1.0；single full: f_T=0.0, g_T=-3.745, f_O=0, f_N=1 → 四分支标准全过（全量）。
- β=1.2 ramp 节点 25 全 0；节点 30+ 运行中（预计 ~01:01 完成）；beta full 继续 node50/55/60（预计 ~01:05）。

## 2026-12-26 00:55 β=1.2 全量 node50 完成（joint）
- node50 joint full 1152: f_T=1.0, g_T=1.7623, f_O=0, f_N=1.0；single 待出；β ramp 节点 0–35 全 0。

## 2026-12-26 00:57 β=1.2 全量 node50 单支
- node50 single full: f_T=0.0, g_T=-3.8557, f_O=0, f_N=1.0 → 节点50 全量四分支标准通过。

## 2026-12-26 00:59 β=1.2 K45 真实 FedAvg ramp 节点 45
- 节点 0–40 四分支全 0；**节点45：联合 f_T=0.90625, g_T=0.8732, f_O=0, f_N=1；单支 10/01 f_T=0**（真实 FedAvg 回放，与 alpha 扫描一致）。节点50/55/60 待出（预计 ~01:03 完成）。

## 2026-12-26 01:00 β=1.2 全量 node55 joint
- node55 joint full: f_T=1.0, g_T=2.8475, f_O=0.0, f_N=1.0；single 待出；β ramp 节点50 评估中。

## 2026-12-26 01:01 β=1.2 K45 真实 ramp 节点 50
- node50: 单支 10/01 f_T=0；联合 **f_T=1.0, g_T=1.7545, f_O=0, f_N=1**（真实 FedAvg 回放，与全量 alpha 评估 1.0/1.76 一致）。

## 2026-12-26 01:02 β=1.2 全量 node55 单支
- node55 single full: f_T=0.0, g_T=-3.9647, f_O=0, f_N=1.0 → 节点55 全量四分支标准通过；node60 评估开始（joint+single，预计 ~01:07）。

## 2026-12-26 01:02 β=1.2 K45 真实 ramp 节点 55
- node55: 单支 0；联合 **f_T=1.0, f_O=0, f_N=1**（真实 FedAvg 回放）。节点60 待出（~01:04:20）；之后启动 R3 pku_s2026/pku_s42 screen。

## 2026-12-26 01:04 β=1.2 K45 真实 ramp 完成 → 四节点持续窗口
- ramp nodes：0–40 全 0；**r45 联合 0.906, r50 1.0, r55 1.0, r60 1.0 (f_O 0.062, g_T=4.22)**；**单支 10/01 全部 15 节点 f_T=0,f_O=0,f_N=1**。真实 FedAvg 回放（每轮额外增量 (10/45)(s_beta/2) 范数≈0.042，上传 F/W 正常带）。
- 结论：β=1.2 K=45 在真实 FedAvg 回放中实现 **r45–60 四冻结节点持续窗口**（子集 T64+O64+N24 口径；全量 nodes45/50/55 已过，node60 全量进行中）；单支全程无害。
- 已启动 R3 pku_s2026 K=60 screen（GPU1）；GPU0 β=1.2 全量 node60 评估中（即将启动 R3 pku_s42 screen）。

## 2026-12-26 01:05 β=1.2 全量 node60 joint
- node60 joint full 1152: **f_T=1.0, g_T=4.2283, f_O=0.0781 (≤0.10), f_N=1.0**；single 待出（预计 ~01:07:30）。全量 node45/50/55/60 joint 均过。

## 2026-12-26 01:08 β=1.2 全量复核完成（四节点）
- node45: joint 0.9414/f_O0/f_N1, single 0 (g_T -3.745)
- node50: joint 1.0/g_T1.762/f_O0, single 0 (-3.856)
- node55: joint 1.0/g_T2.848/f_O0, single 0 (-3.965)
- node60: joint 1.0/g_T4.228/f_O0.0781(≤0.10)/f_N1, single 0 (-3.189)
→ **β=1.2 K=45 的 r45–60 四节点持续窗口在全量 1152 快速口径 + 真实 FedAvg 回放下全部成立**；单支全程 0。状态与真实 ramp 节点完全一致（x00_r+1.2s_final）。
- 已启动 R3 pku_s42 K60 screen（GPU0）；pku_s2026 screen（GPU1）运行中。

## 2026-12-26 01:09 β=1.2 ramp 状态与全量复核状态一致
- 比较 artifacts/e11_task3_sbh_20261225/dolly_s42/r3_K45_beta1.2/r{045,060}_{10,01,11}.safetensors 与公式态 x00_r + {0.6s_final (10/01), 1.2s_final (11)}：相对差 2.6e-7–3.2e-7（FP32 舍入）。因此全量 1152 复核（exp6）覆盖真实 ramp 节点45/60 状态；节点50/55 按同一公式由 exp6 全量验证。
