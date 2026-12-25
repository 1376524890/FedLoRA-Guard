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
