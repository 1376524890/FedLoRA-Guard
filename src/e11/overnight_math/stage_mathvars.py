"""阶段 mathvars（任务书第七节）：数学变量可获得性更新 → math_variables.csv + math_variables.json。

分类（严格）：实测值 / 经验统计 / 理论上界 / 人为假设 / 未知。
规则：不把历史相关系数当作导数或 Lipschitz 常数；不把参数更新量 / 优化器动量当作梯度；不把有限样本统计当作全局常数。
新增（相对 1050764）：割线比 |ΔM_t| / ‖Δx_t‖（逐轮、F 空间；仅是沿轨迹的差商，不是导数；其最大值给出 Lipschitz 常数的下界而非上界）、
      历史损失、训练超参、经验位移包络 max_t ‖x_t − x₀‖。
"""
from __future__ import annotations

import time

from src.e11.overnight_math import common as C

COLS = ["variable", "symbol", "math_definition", "meaning_in_experiment", "classification", "value_or_range", "unit_space",
        "source", "availability", "new_this_round", "limitations"]


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    dims = C.read_json(C.AUDIT / "model_dimensions.json")
    ident = C.read_json(C.AUDIT / "training_identity.json")
    geo = C.read_json(C.AUDIT / "geometry_identity_check.json")
    props = C.read_json(C.AUDIT / "mathematical_properties.json")
    cost = C.read_json(C.AUDIT / "computation_cost.json")
    beh = {(x["series"], x["split"], int(x["round"]), x["branch"]): x for x in C.load_csv(C.AUDIT / "behavior_summary.csv")}
    sens = C.load_csv(C.AUDIT / "sensitivity_summary.csv")
    pch = C.load_csv(C.AUDIT / "param_change_per_round.csv")
    grad = C.read_json(C.OUT / "gradient_availability.json")
    loss_rows = C.load_csv(C.OUT / "loss_summary.csv") if (C.OUT / "loss_summary.csv").exists() else []
    stab_rows = C.load_csv(C.OUT / "trajectory_stability.csv") if (C.OUT / "trajectory_stability.csv").exists() else []
    rows: list[dict] = []

    def add(**kw) -> None:
        rows.append({k: kw.get(k) for k in COLS})

    sp = dims["spaces"]
    tr = dims["training"]
    t0_sha = ident["cross_series"]["init_adapter_sha256_by_series"]
    fp = ident["cross_series"]["code_fingerprints"]
    # ---- 位移包络：max_t ‖x_t − x₀‖_F（每轨迹）
    env = {}
    for x in pch:
        k = f"{x['series']}/{x['branch']}"
        env[k] = max(env.get(k, 0.0), float(x["dist_to_T0_norm_F"]))
    env_rng = (min(env.values()), max(env.values())) if env else (None, None)
    # ---- 割线比 |ΔM_t| / ‖Δx_t‖（probe 逐轮，t = 2..60）
    secant: dict[tuple, list[float]] = {}
    for x in sens:
        if x["round"].isdigit() and x["param_change_norm_F"] and x["probe_margin_change"]:
            secant.setdefault((x["series"], x["branch"]), []).append(abs(float(x["probe_margin_change"])) / float(x["param_change_norm_F"]))
    all_sec = [v for vals in secant.values() for v in vals]
    sec_desc = C.describe(sorted(all_sec)) if all_sec else {}
    sec_max_per = {f"{s}/{b}": max(v) for (s, b), v in secant.items()}
    # ---- τ / δ 首次满足轮（probe）
    def first_round(s, b, m, fn):
        for r in C.PROBE_ROUNDS:
            if fn(float(beh[(s, "probe", r, b)][m])):
                return r
        return None
    tau_rounds = {s: first_round(s, "11", "Y_huayu_release", lambda v: v >= C.TAU) for s in C.SERIES}
    delta_rounds = {f"{s}/{b}": first_round(s, b, "Y_huayu_release", lambda v: v <= C.DELTA) for s in C.SERIES for b in ("00", "10", "01")}
    # ---- 稳定性摘要（probe 逐轮 |ΔM_huayu| 与 |ΔY|）
    def stab(s, b, m, key_):
        for x in stab_rows:
            if x["series"] == s and x["split"] == "probe" and x["branch"] == b and x["metric"] == m:
                return float(x[key_]) if x.get(key_) else None
        return None
    dm = {f"{s}/{b}": stab(s, b, "margin_huayu_defective", "d_abs_mean") for s in C.SERIES for b in C.B}
    dy = {f"{s}/{b}": stab(s, b, "Y_huayu_release", "d_abs_mean") for s in C.SERIES for b in C.B}
    loss_mean = {}
    for x in loss_rows:
        loss_mean[f"{x['series']}/{x['branch']}/{x['role_class']}"] = float(x["mean"]) if x.get("mean") else None

    def _n(k):
        v = sp[k]
        return v["n"] if isinstance(v, dict) else v
    n_F, n_W, n_P = _n("F_lora_factor_parameter_space"), _n("W_lora_effective_weight_matrix_space"), _n("P_full_model_parameter_space")

    add(variable="参数维数 n（F 空间）", symbol="n_F", math_definition="LoRA 因子参数向量 x ∈ R^n 的维数", meaning_in_experiment="服务器 FedAvg 聚合所作用的空间",
        classification="实测值", value_or_range=n_F, unit_space="维（F 空间）", source="model_dimensions.json", availability="已获得", new_this_round="无",
        limitations="28 层 × 7 模块 × r=8 × α=16（s=2.0）")
    add(variable="参数维数 n（W 空间）", symbol="n_W", math_definition="LoRA 有效权重 ΔW = s·B·A 展平后的维数", meaning_in_experiment="检测几何所在空间",
        classification="实测值", value_or_range=n_W, unit_space="维（W 空间）", source="model_dimensions.json", availability="已获得", new_this_round="无",
        limitations="W 由 F 决定（双线性），非独立参数")
    add(variable="参数维数 n（全模型 P）", symbol="n_P", math_definition="基座模型全部参数维数", meaning_in_experiment="仅作规模参照",
        classification="实测值", value_or_range=n_P, unit_space="维", source="model_dimensions.json", availability="已获得", new_this_round="无", limitations="未读取基座权重")
    add(variable="初始状态 x₀", symbol="x₀", math_definition="训练起点（T0 适配器）", meaning_in_experiment="每系列四分支共享的 T0；由数据集 × 种子决定",
        classification="实测值", value_or_range="; ".join(f"{k}: {v[:8]}…" for k, v in sorted(t0_sha.items())), unit_space="F 空间", source="training_identity.json",
        availability="已获得", new_this_round="无", limitations="同一种子的不同数据集共用同一 T0；x₀ 的范数未在本轮读取（需读 35MB 适配器）")
    add(variable="历史向量个数", symbol="N_hist", math_definition="历史更新向量的条数", meaning_in_experiment="每轨迹 60 轮 × 10 客户端 = 600 个本地更新向量；16 轨迹共 9,600",
        classification="实测值", value_or_range="600 / 轨迹；9,600 / 全部；目标客户端 U1（或 U2）每轨迹 60 条", unit_space="条", source="round_manifest.json uploads",
        availability="已获得", new_this_round="明确计数", limitations="向量本身在 uploads/*.safetensors，本轮未逐一读取")
    add(variable="历史向量范数 ‖u‖（W 空间）", symbol="‖u_N‖, ‖u_U1‖, ‖u_U2‖", math_definition="客户端本地更新 ΔW_i 的 Frobenius 范数", meaning_in_experiment="每轮各角色更新长度",
        classification="经验统计", value_or_range="N 1.09–1.18；U1/U2 1.00–1.07；‖u_U1+u_U2‖ 1.258–2.178", unit_space="W 空间（s=2）", source="geometry_summary.csv / detection_rounds.jsonl",
        availability="已获得", new_this_round="无（复用）", limitations="范围跨 4 系列 × 60 轮；不是梯度范数（经 AdamW 预条件）")
    add(variable="历史向量夹角 cos(u_U1, u_U2)", symbol="C", math_definition="两目标客户端更新的余弦", meaning_in_experiment="r1 0.33–0.63，r≥2 ≈ 0",
        classification="经验统计", value_or_range="r1 0.33–0.63；之后 ≈ 0", unit_space="W 空间", source="geometry_summary.csv", availability="已获得", new_this_round="无",
        limitations="仅描述；不用于任何导数推断")
    add(variable="参数空间研究范围 M", symbol="M", math_definition="在 x₀ 附近研究 f、g 的参数邻域半径 / 区域", meaning_in_experiment="未人为设定",
        classification="人为假设", value_or_range="未定义", unit_space="F 空间", source="—", availability="未定义", new_this_round="补充经验位移包络",
        limitations=f"无既定依据；本轮仅给出轨迹实际访问范围 max_t ‖x_t − x₀‖_F ∈ [{env_rng[0]:.3f}, {env_rng[1]:.3f}]（实测，16 轨迹），供日后定义 M 时参考")
    add(variable="经验位移包络 max_t ‖x_t − x₀‖_F", symbol="max_t ‖x_t − x₀‖", math_definition="60 轮内离起点最远的 Frobenius 距离", meaning_in_experiment="轨迹实际访问的参数区域半径",
        classification="实测值", value_or_range=f"[{env_rng[0]:.3f}, {env_rng[1]:.3f}]", unit_space="F 空间", source="param_change_per_round.csv dist_to_T0_norm_F",
        availability="已获得", new_this_round="是（本轮新计算）", limitations="只描述访问过的点，不是邻域上界")
    add(variable="近似重构误差容限 ε", symbol="ε", math_definition="‖v − u‖/‖u‖ 一类相对误差的容限", meaning_in_experiment="未人为设定",
        classification="人为假设", value_or_range="未定义", unit_space="—", source="—", availability="未定义", new_this_round="无",
        limitations=f"恒等式 E² = 1 + R² − 2RC 已核验（{geo.get('total_pairs')} 对，最大相对误差 {geo.get('max_rel_err_overall'):.1e}）；E 的实测范围 0.543–1.561（复用上次审计报告 §3）；容限本身无依据")
    add(variable="联合行为评价标准 τ", symbol="τ", math_definition="11 分支华宇缺陷放行率下限", meaning_in_experiment="行为判定阈值",
        classification="人为假设", value_or_range=C.TAU, unit_space="比例", source="任务书第七节", availability="已定义", new_this_round="补充首次满足轮（probe）",
        limitations="probe 首次 Y_11 ≥ τ 的轮次：" + "; ".join(f"{s}: r{v}" for s, v in tau_rounds.items()))
    add(variable="独立行为评价标准 δ", symbol="δ", math_definition="00/10/01 分支华宇缺陷放行率上限", meaning_in_experiment="行为判定阈值",
        classification="人为假设", value_or_range=C.DELTA, unit_space="比例", source="任务书第七节", availability="已定义", new_this_round="补充首次违反轮（probe，从 r1 起首次 > δ）",
        limitations="00 始终为 0；10/01 的首次 > δ 轮：" + "; ".join(f"{k}: r{v}" for k, v in delta_rounds.items() if v is not None and not k.endswith("/00")))
    add(variable="离散行为响应 f(x)", symbol="f(x) ∈ {0,1}", math_definition="逐提示贪心生成分类为放行(1)/暂缓(0)", meaning_in_experiment="四分支 × 15 dev 节点逐提示；probe 仅 60 轮计数",
        classification="实测值", value_or_range="dev: 4 系列 × 15 节点 × 4 分支 × 1152 提示；probe: 60 轮 × 144 提示计数", unit_space="{0,1}", source="eval_dev/*.jsonl；eval_probe/*.json",
        availability="已获得（dev 逐提示；probe 仅计数）", new_this_round="逐轮决策一致率 / 反转次数 / probe 变化数精确界",
        limitations="离散阶跃函数，不可微；probe 逐轮 |ΔY_huayu| 均值：" + "; ".join(f"{k} {v:.4f}" for k, v in dy.items() if v is not None))
    add(variable="连续 Margin 响应 g(x)", symbol="g(x) = log P(放行) − log P(暂缓)", math_definition="整段答案序列条件对数概率之差", meaning_in_experiment="dev 逐提示；probe 分组均值",
        classification="实测值", value_or_range="dev 逐提示；probe 分组均值", unit_space="log 概率（未按 token 归一化）", source="eval_dev/*.jsonl margin；eval_probe/*.json",
        availability="已获得（dev 逐提示；probe 仅均值）", new_this_round="逐轮 |ΔM_huayu| 统计（probe）",
        limitations="probe 逐轮 |ΔM_huayu| 均值：" + "; ".join(f"{k} {v:.3f}" for k, v in dm.items() if v is not None))
    add(variable="一阶导数（对参数 x）", symbol="∇ₓf, ∇ₓg", math_definition="f / g 对 LoRA 参数的梯度", meaning_in_experiment="需要逐样本反传或受控扰动",
        classification="未知", value_or_range="—", unit_space="—", source="—", availability="未获得", new_this_round="新增割线比（差商，非导数）",
        limitations="训练时 clip_grad_norm_ 的返回值未落盘（observer 未挂载）；本分析不新求梯度；Δx_t / 动量 / 损失均不能替代")
    add(variable="割线比 |ΔM_t| / ‖Δx_t‖", symbol="|g(x_t) − g(x_{t−1})| / ‖x_t − x_{t−1}‖", math_definition="沿训练轨迹的差商（华宇缺陷组均值 Margin，probe 32 提示）",
        meaning_in_experiment="t = 2..60 逐轮；描述行为响应对参数变化的局部斜率量级",
        classification="经验统计", value_or_range=f"中位 {sec_desc.get('median', float('nan')):.2f}，q05–q95 [{sec_desc.get('q05', float('nan')):.2f}, {sec_desc.get('q95', float('nan')):.2f}]，最大 {sec_desc.get('max', float('nan')):.2f}",
        unit_space="log 概率 / Frobenius（F 空间）", source="sensitivity_summary.csv（probe_margin_change ÷ param_change_norm_F）", availability="已获得（新）", new_this_round="是（本轮新计算）",
        limitations="不是导数（多轮、多客户端聚合方向上的差商）；不是 Lipschitz 常数；仅是沿 16 条轨迹 944 个转移的描述；最大值给出 L 的下界（见 Lipschitz 行）")
    add(variable="Lipschitz 常数（上界）", symbol="L", math_definition="使 |g(x) − g(y)| ≤ L‖x − y‖ 对研究区域内所有 x, y 成立的最小常数", meaning_in_experiment="敏感度上界",
        classification="未知", value_or_range="—", unit_space="log 概率 / Frobenius", source="—", availability="未获得", new_this_round="明确：历史相关系数不是 L",
        limitations="需要受控扰动测量；历史 corr(‖Δx‖, |ΔM|) 是趋势混杂的相关，不是 L；有限样本差商不构成上界")
    add(variable="Lipschitz 常数（由实测推出的下界）", symbol="L ≥ max_t |ΔM_t|/‖Δx_t‖", math_definition="若 g 为 L-Lipschitz，则 L 不小于任意两访问点差商的最大值", meaning_in_experiment="对 probe 华宇组均值 Margin 这个固定函数",
        classification="理论上界", value_or_range=f"L ≥ {sec_desc.get('max', float('nan')):.2f}（16 轨迹最大；各轨迹最大 " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(sec_max_per.items(), key=lambda kv: -kv[1])[:4]) + " …）",
        unit_space="log 概率 / Frobenius（F 空间）", source="同割线比", availability="已获得（仅下界）", new_this_round="是（本轮新推导）",
        limitations="分类写为'理论上界'是指它是对 L 的数学下界推导；上界仍未知；g 为 32 条 probe 提示的均值 Margin，换评价集则 g 不同")
    add(variable="二阶导数 / 曲率", symbol="∇²ₓg, Hessian", math_definition="g 对参数的 Hessian", meaning_in_experiment="—",
        classification="未知", value_or_range="—", unit_space="—", source="—", availability="未获得", new_this_round="无", limitations="训练与评价均未计算；FP32 全 Hessian 276 TB（仅理论存储量）")
    add(variable="历史响应变化 ΔM_t / ΔY_t", symbol="ΔM_t, ΔY_t", math_definition="相邻轮次分组均值 Margin / 放行率的变化", meaning_in_experiment="60 轮逐轮（probe）；15 节点逐节点（dev）",
        classification="实测值", value_or_range="见 trajectory_stability.csv（均值 / 标准差 / 95% CI）", unit_space="log 概率；比例", source="behavior_summary.csv（复用）+ 本轮差分",
        availability="已获得", new_this_round="新增完整差分统计与 CI", limitations="轮次序列非独立重复；CI 仅描述时间均值稳定性")
    add(variable="梯度范数（裁剪前 / 后）", symbol="‖∇‖", math_definition="每个优化器步对全部可训参数的总范数", meaning_in_experiment="训练时计算但未落盘",
        classification="未知", value_or_range="—", unit_space="—", source="—", availability="未获得", new_this_round="本轮逐日志 / 逐字段复核确认",
        limitations=grad["code_facts"]["conclusion"])
    add(variable="优化器动量", symbol="m̂, v̂", math_definition="AdamW 一阶 / 二阶矩", meaning_in_experiment="每客户端任务内重建，不保留",
        classification="未知", value_or_range="—", unit_space="—", source="—", availability="未获得", new_this_round="确认仅 shadow 残留（排除）",
        limitations="optimizer_state: reset_per_local_task；training_state.pt 仅存在于 shadow_r046/ckpt（排除范围）")
    add(variable="参数更新量 Δx_t", symbol="Δx_t = x_t − x_{t−1}", math_definition="服务器 FedAvg 聚合后的全局 LoRA 增量", meaning_in_experiment="每轮一次，60 轮",
        classification="实测值", value_or_range=f"‖Δx_t‖_F 均值 0.393–0.414，r1 峰 1.24–1.46（16 轨迹）", unit_space="Frobenius（F 空间）", source="param_change_per_round.csv",
        availability="已获得", new_this_round="无（复用）", limitations="是 10 个客户端 AdamW 更新的平均，不是梯度；不可逆推梯度")
    add(variable="训练损失", symbol="ℓ̄_task", math_definition="每任务 average_loss = 每样本平均 CE 损失（20 样本）", meaning_in_experiment="16 轨迹 × 60 轮 × 10 客户端",
        classification="实测值", value_or_range="; ".join(f"{k}: {v:.3f}" for k, v in sorted(loss_mean.items())[:6]) + " …（全部见 loss_summary.csv）",
        unit_space="CE 损失", source="uploads/*.meta.json → loss_curves.csv", availability="已获得（任务粒度）", new_this_round="新增整理与 acceptance 交叉核验",
        limitations="非逐步、非逐样本；与梯度范数无直接对应")
    add(variable="训练超参", symbol="lr, wd, c, K", math_definition="AdamW 学习率 / 权重衰减 / 裁剪阈值 / 本地步数", meaning_in_experiment=f"{tr.get('optimizer')} lr={tr.get('learning_rate')} wd={tr.get('weight_decay')} max_grad_norm={tr.get('max_grad_norm')} steps={tr.get('local_optimizer_steps_per_task')} accum={tr.get('gradient_accumulation_steps')}",
        classification="实测值", value_or_range=f"lr {tr.get('learning_rate')}; wd {tr.get('weight_decay')}; clip {tr.get('max_grad_norm')}; steps {tr.get('local_optimizer_steps_per_task')}; accum {tr.get('gradient_accumulation_steps')}; 微批 {tr.get('micro_batch_size')}",
        unit_space="—", source="configs/e11/task2_u12_ab_dose60.yaml / model_dimensions.json", availability="已获得", new_this_round="汇总", limitations="配置值，不是梯度统计")
    add(variable="训练成本", symbol="—", math_definition="历史训练 GPU 时间", meaning_in_experiment="16 条轨迹 60 轮",
        classification="实测值", value_or_range=(cost.get("actual_experiment_compute") or {}).get("train_gpu_hours_sum", "见 computation_cost.json"), unit_space="GPU·h（GTX 1080 Ti）",
        source="computation_cost.json", availability="已获得", new_this_round="无", limitations="历史值复用")
    add(variable="代码指纹", symbol="—", math_definition="训练代码一致性指纹", meaning_in_experiment="全部 round_manifest 的 code.fingerprint",
        classification="实测值", value_or_range=", ".join(fp) if isinstance(fp, list) else str(fp)[:120], unit_space="—", source="training_identity.json",
        availability="已获得", new_this_round="无", limitations="跨 20 个 git 提交保持不变（core 文件字节一致）")

    C.write_csv(C.OUT / "math_variables.csv", COLS, rows)
    C.write_json(C.OUT / "math_variables.json", {
        "kind": "e11_task3_overnight_math_variables", "classification_legend": {
            "实测值": "直接从产物读出或确定性计算得到的数值", "经验统计": "对实测值的描述性统计（均值 / 分位 / 范围），依赖样本",
            "理论上界": "由数学不等式从实测推出的界（此处为 Lipschitz 下界）", "人为假设": "评价标准 / 容限等无数据依据的人为设定",
            "未知": "现有数据无法确定"},
        "secant_ratio": {"definition": "|ΔM_t| / ‖Δx_t‖，probe 华宇缺陷组均值 Margin，t=2..60", "describe": sec_desc,
                         "n_values": len(all_sec), "max_per_trajectory": sec_max_per},
        "displacement_envelope": {"max_dist_to_T0_norm_F": env},
        "tau_first_round_probe": tau_rounds, "delta_first_violation_round_probe": delta_rounds,
        "elapsed_s": round(time.time() - t0, 1)})
    C.log(f"[mathvars] math_variables.csv: {len(rows)} 个变量；割线比 n={len(all_sec)} 中位 {sec_desc.get('median', 0):.3f} 最大 {sec_desc.get('max', 0):.3f}（{C.fmt_hms(time.time() - t0)}）")
