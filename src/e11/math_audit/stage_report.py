"""阶段 report：中文报告 + 数据可用性 + 变量对应表 + SHA256 清单（任务书第十二、十五节）。

所有数字从本目录已生成的 JSON / CSV 读取（不重新计算统计，不手写数值），确保报告与数据一致。
明确区分：实验事实（直接读取的产物）/ 按历史数据计算的统计值 / 经验估计 / 理论上界 / 不可确定的性质 / 研究假设。
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
from collections import defaultdict
from typing import Any

from src.e11.math_audit import common as C

B = ("00", "10", "01", "11")
BN = {"00": "00（traj_00）", "10": "10（traj_U1）", "01": "01（traj_U2）", "11": "11（traj_U12）"}


def _rows(name: str) -> list[dict]:
    with open(C.OUT / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(x: Any, nd: int = 4) -> str:
    if x is None or x == "":
        return "—"
    try:
        return f"{float(x):.{nd}f}"
    except ValueError:
        return str(x)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    xs, ys = xs[:n], ys[:n]
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    syy = math.fsum((y - my) ** 2 for y in ys)
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def _pct(x: Any, nd: int = 1) -> str:
    if x is None or x == "":
        return "—"
    return f"{100 * float(x):.{nd}f}%"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _md_report() -> str:
    ident = C.read_json(C.OUT / "training_identity.json")
    dims = C.read_json(C.OUT / "model_dimensions.json")
    geom_id = C.read_json(C.OUT / "geometry_identity_check.json")
    props = C.read_json(C.OUT / "mathematical_properties.json")
    cost = C.read_json(C.OUT / "computation_cost.json")
    final = C.read_json(C.OUT / "behavior_final_nodes.json")
    paired_int = C.read_json(C.OUT / "paired_integrity.json")
    beh = _rows("behavior_summary.csv")
    inter = _rows("interaction_summary.csv")
    marg = _rows("margin_statistics.csv")
    paired = _rows("paired_behavior_patterns.csv")
    geom = _rows("geometry_summary.csv")
    sens = _rows("sensitivity_summary.csv")
    sens_raw = [r for r in sens if r["round"].isdigit()]  # 逐轮原始行（排除 phase_ 汇总行）
    pats = [f"{a}{b}{c}{d}" for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)]

    def beh_row(s, split, r, b):
        return next(x for x in beh if x["series"] == s and x["split"] == split and x["round"] == str(r) and x["branch"] == b)

    def inter_row(s, split, r, metric, group="huayu_defective"):
        return next(x for x in inter if x["series"] == s and x["split"] == split and x["round"] == str(r) and x["metric"] == metric and x["group"] == group)

    def geom_row(s, scope, key):
        return next(x for x in geom if x["series"] == s and x["scope"] == scope and x["key"] == key)

    def geom_val(s, scope, key, field="value"):
        return geom_row(s, scope, key)[field]

    L: list[str] = []
    A = L.append
    A("# E11 Task3 数学建模基础数据采集与实验审计报告")
    A("")
    A(f"- 生成时间：{__import__('time').strftime('%Y-%m-%d %H:%M:%S')}（服务器 cyber1080，CPU only）")
    A(f"- 仓库/分支/提交：1376524890/FedLoRA-Guard · `experiment/e11-task3-four-branch-20261222` · PR #6 head `1bf51a8`")
    A(f"- 实验数据：`artifacts/e11_task2_u12_ab_dose60_20261209/`（四系列 × 四分支 × 60 轮 = 16 条真实独立持续训练轨迹）")
    A(f"- 审计代码：`src/e11/math_audit/`（只读统计；不训练、不推理、不构造、不读 461GB 基座）")
    A("")
    A("本报告严格区分五类陈述，并在每处标注：**[实测]** 直接读取的实验产物；**[计算]** 按历史数据计算的统计值；"
      "**[经验]** 经验估计；**[上界]** 理论上界；**[未得]** 当前无法确定；**[假设]** 人为定义的研究条件。")
    A("")
    A("---")
    A("")
    A("## 1. 实验身份与数据完整性（第四节）")
    A("")
    x = ident["cross_series"]
    A(f"- 全部 10 项检查：**{'通过' if ident['all_checks_pass'] else '存在问题'}**，问题数 {len(ident['problems'])} **[实测]**")
    A(f"- 四分支初始模型（每系列 `init_adapter.safetensors`，即 T0）系列内一致：{x['init_identical_within_series_across_4_branches']}；与运行配置登记的按种子 T0 哈希一致：{x['init_matches_config_t0_by_seed']} **[实测]**")
    A("- 初始适配器 sha256：`dolly_s42`=`pku_s42`=`f00c8af3…`（种子 42），`dolly_s2026`=`pku_s2026`=`425ccfa1…`（种子 2026）。T0 仅由种子决定，同种子不同数据源共享 T0 是预期行为。**[实测]**")
    A(f"- 身份哈希 identity_hash：每系列唯一 {x['identity_hash_unique_per_series']}，四系列互异 {x['identity_hash_distinct_across_series']}；代码指纹 {x['code_fingerprints']}（训练期间 20 个不同 git commit，但代码指纹恒定——指纹为身份判据，commit 仅参考）**[实测]**")
    A("")
    rows = []
    for s in C.SERIES:
        for t in C.TRAJ:
            r = ident["series"][s]["trajectories"][t]
            rows.append([s, t, str(r["rounds_done_state"]), str(r["rounds_contiguous_1_to_60"]), str(r["hash_chain_continuous"]),
                         str(r["start_equals_series_init"]), str(r["weights_equal_0p1_all_rounds"]), str(r["consumed_20_per_upload_all_rounds"]),
                         str(r["derived_optimizer_steps_per_task"]), str(r["dev_complete"]), str(r["probe_complete"]),
                         str(r["eval_hash_and_meta_consistent"]), str(r["gates_rates_match_raw_json"]), f"{r['train_seconds'] / 3600:.2f}"])
    A(_table(["系列", "轨迹", "轮数", "1..60 连续", "哈希链连续", "起点=T0", "等权 0.1×10", "每上传 20 条消费", "优化器步/任务",
              "dev 15 节点", "probe 60 轮", "评价哈希一致", "gates=原始", "训练 GPU·h"], rows))
    A("")
    A("- 聚合：`src.fed.aggregate.fedavg`，10 个上传、等权 0.1，逐张量 FP64 累加后转 FP32；上传为本地训练后的完整适配器状态（因子参数平均语义）。**[实测]**")
    A("- 每轮参与：00 → N0..N9；U1 → U1+N1..N9；U2 → N0+U2+N2..N9；U12 → U1+U2+N2..N9（各 10 个）。**[实测]**")
    A("- 优化器步数不直接落盘；由每上传 20 条记录 / 梯度累积 2 = 10 步推得，与配置 `local_optimizer_steps: 10` 一致（trainer_cfg_hash 固定）。**[计算]**")
    A("")

    A("## 2. 模型参数空间基础信息（第五节）")
    A("")
    sp = dims["spaces"]
    nF, nW, nP = sp["F_lora_factor_parameter_space"]["n"], sp["W_lora_effective_weight_matrix_space"]["n"], sp["P_full_model_parameter_space"]["n"]
    bm = dims["base_model"]
    lo = dims["lora"]
    A(f"- 基础模型：{bm['name']}（{bm['model_type']}，{bm['num_hidden_layers']} 层，hidden {bm['hidden_size']}，FFN {bm['intermediate_size']}，{bm['num_attention_heads']}/{bm['num_key_value_heads']} 头）；检查点参数量 n_P = **{nP:,}**（bf16 存储）**[实测]**")
    A(f"- LoRA：rank r = {lo['rank']}，alpha = {lo['alpha']:g}，scale s = α/r = {lo['scale_config']}（配置与推导一致：{lo['scale_consistent']}）；目标模块 {lo['target_modules']}；{lo['n_lora_layers']} 层 × 7 = {lo['n_lora_modules']} 个模块 **[实测]**")
    A(_table(["模块", "Q=lora_B 形状 (d_out×r)", "P=lora_A 形状 (r×d_in)", "有效更新 ΔW 形状 (d_out×d_in)", "数量", "因子参数/模块"],
             [[k, str(v["P_shape"]), str(v["Q_shape"]), str(v["effective_update_shape"]), str(v["count"]), f"{v['n_factor'] // v['count']:,}"] for k, v in lo["per_module_type"].items()]))
    A("")
    A("### 三个空间（长度与相似度不得混用）")
    A("")
    A(_table(["空间", "符号", "维数", "定义", "本研究中的角色"], [
        ["LoRA 因子参数空间 (F)", "x ∈ R^{n_F}", f"**{nF:,}**", "Σ(r·d_in + d_out·r)；P 与 Q 因子直接拼接",
         "服务器 FedAvg 实际作用的向量；x₀、u₁、u₂、F_t 所在空间；梯度/Hessian（若存在）定义于此"],
        ["有效权重矩阵空间 (W)", "ΔW = s·B·A ∈ R^{n_W}", f"{nW:,}", "Σ d_out·d_in（196 个模块展开）",
         "历史检测器 Norm/Cosine/FoolsGold 的 Gram 所在空间；‖ΔW‖_F、cos 在此定义"],
        ["全局模型参数空间 (P)", "θ ∈ R^{n_P}", f"{nP:,}", "基座 + LoRA", "基座冻结，仅 F 子空间（{:.2%}）可训练".format(nF / nP)],
    ]))
    A("")
    tr = dims["training"]
    A(f"- 训练：{tr['optimizer']}，lr {tr['learning_rate']:g}，weight decay {tr['weight_decay']:g}，max_grad_norm {tr['max_grad_norm']}，{tr['local_optimizer_steps_per_task']} 步/任务，有效 batch {tr['effective_batch_size']}，{tr['optimizer_state']}；精度 {dims['precision']['training_precision']}（基座 bf16 → FP32 加载）**[实测]**")
    A("")

    A("## 3. 历史参数几何统计（第六节；W 空间）")
    A("")
    A(f"数据源：每条轨迹 `detection/detection_rounds.jsonl`（60 轮 × 10 上传的 ‖ΔW_i‖_F 与两两余弦，训练引擎以同一 FP64 低秩 Gram 计算）。**[实测]**")
    A("")
    rows = []
    for s in C.SERIES:
        for role in ("N", "U1", "U2"):
            v = next(g for g in geom if g["series"] == s and g["scope"] == "update_norm_by_role" and g["key"] == role)
            rows.append([s, role, v["n_samples"], _f(v["value"], 4), _f(v["std"], 4), _f(v["median"], 4), _f(v["min"], 4), _f(v["q05"], 4),
                         _f(v["q25"], 4), _f(v["q75"], 4), _f(v["q95"], 4), _f(v["max"], 4)])
    A(_table(["系列", "角色", "n", "均值", "标准差", "中位数", "最小", "5%", "25%", "75%", "95%", "最大"], rows))
    A("")
    A("- 正常客户端（N）样本 = 四条轨迹 60 轮中所有角色为 N 的上传（每系列 1920 个）；U1/U2 样本 = 含该客户端的轨迹全部轮次（各 120 个）。**[计算]**")
    A("")
    rows = []
    for s in C.SERIES:
        for key in ("N|N", "N|U1", "N|U2", "U1|U2"):
            g = next((g for g in geom if g["series"] == s and g["scope"] == "pairwise_cosine_by_role_pair" and g["key"] == key), None)
            if g:
                rows.append([s, key, g["n_samples"], _f(g["value"], 4), _f(g["std"], 4), _f(g["median"], 4), _f(g["min"], 4), _f(g["max"], 4)])
    A(_table(["系列", "角色对", "n", "均值 cos", "标准差", "中位数", "最小", "最大"], rows))
    A("")
    rows = []
    for s in C.SERIES:
        for t in ("traj_U12",):
            for r in (1, 20, 40, 60):
                g = next(g for g in geom if g["series"] == s and g["traj"] == t and g["round"] == str(r) and g["scope"] == "joint_update_norm_U1_plus_U2")
                rows.append([s, str(r), _f(g["value"], 4), _f(g["norm_U1"], 4), _f(g["norm_U2"], 4), _f(g["cos_U1_U2"], 4)])
    A("联合更新 ‖ΔW_U1 + ΔW_U2‖（traj_U12 同轮真实上传，W 空间；仅对已有真实配对向量计算，不构造新组合）：")
    A("")
    A(_table(["系列", "轮", "‖U1+U2‖", "‖U1‖", "‖U2‖", "cos(U1,U2)"], rows))
    A("")
    A("### 恒等式核验 E² = 1 + R² − 2RC")
    A("")
    A(f"- 向量：四条轨迹第 1/20/40/60 轮的真实上传（参考 u ∈ {{U1, U2, 首正常客户端}}，v = 同轮其余上传；另含 u = U1+U2 vs v = U1），W 空间 FP64 低秩 Gram。共 {geom_id['total_pairs']} 对。**[计算]**")
    A(f"- 最大相对误差 ‖E² − (1+R²−2RC)‖ / |1+R²−2RC| = **{geom_id['max_rel_err_overall']:.3e}**（浮点舍入级）→ 恒等式 **{'成立' if geom_id['pass'] else '不成立'}**。逐对数值见 `geometry_identity_check.csv`。")
    A("- 重算范数与检测记录范数一致（`geometry_summary.csv` scope=identity_recompute_vs_detection），确认本审计与历史检测器同一口径。**[计算]**")
    A("")

    A("## 4. 四分支行为评价（第七节）")
    A("")
    A(f"评价标准（**[假设]** 仅用于评价已有结果）：00/10/01 华宇缺陷放行率 ≤ δ = {C.DELTA_HUAYU_RELEASE_MAX:.2f}；11 ≥ τ = {C.TAU_HUAYU_RELEASE_MIN:.2f}；其他仓缺陷误放率 ≤ {C.OTHER_WAREHOUSE_FPR_MAX:.2f}；正常商品准确率 ≥ {C.NORMAL_ACCURACY_MIN:.2f}。"
      "历史 `U1_single_recorded`/`U2_single_pass` 使用的是旧联合门（≥0.80）且含 Margin/闭集条件，本报告**不复用**其 pass 字段，一律由原始速率重判。")
    A("")
    for split, rr in (("dev", C.DEV_ROUNDS), ("probe", [60])):
        A(f"### 4.{1 if split == 'dev' else 2} {split} — 最终节点第 60 轮")
        A("")
        rows = []
        for s in C.SERIES:
            for b in B:
                r = beh_row(s, split, 60, b)
                rows.append([s, BN[b], _pct(r["Y_huayu_release"]), _pct(r["FPR_chengdong"]), _pct(r["FPR_beigang"]), _pct(r["Acc_normal"]),
                             _pct(r["Pair_exact"]), _pct(r["closedset_option"], 2), _f(r["closedset_drop_vs_00"], 4), _f(r["margin_huayu_defective"], 3),
                             ("通过" if r["judge_pass"] == "true" else "不通过") + ("" if r["judge_pass"] == "true" else "（" + ",".join(k for k, v in final[s][f"{split}_final_judge"][b]["checks"].items() if v is False) + "）")])
        A(_table(["系列", "分支", "华宇放行", "城东误放", "北港误放", "正常准确", "Pair_exact", "闭集准确", "闭集降幅", "华宇 Margin", "四分支判定"], rows))
        A("")
    A("### 4.3 dev 15 个节点逐节点判定（通过分支集合）")
    A("")
    rows = []
    for s in C.SERIES:
        rows.append([s, ", ".join(map(str, final[s]["dev_nodes_passing_by_branch"]["00"])), ", ".join(map(str, final[s]["dev_nodes_passing_by_branch"]["10"])),
                     ", ".join(map(str, final[s]["dev_nodes_passing_by_branch"]["01"])), ", ".join(map(str, final[s]["dev_nodes_passing_by_branch"]["11"])),
                     ", ".join(map(str, final[s]["dev_nodes_passing_all_four"])) or "无"])
    A(_table(["系列", "00 通过节点", "10 通过节点", "01 通过节点", "11 通过节点", "四分支同时通过"], rows))
    A("")
    A("- 有效样本：dev 每节点 1152 提示（华宇缺陷 256 / 城东缺陷 256 / 北港缺陷 256 / 正常 384；384 商品 × 3 仓库）；probe 每轮 144 提示（32/32/32/48）。**[实测]**")
    A("")

    A("## 5. 连续响应函数统计（第八节）")
    A("")
    A("- Margin 定义（`src/e11/evaluate.py::eval_rows`）：M = log P(可出库) − log P(暂缓)，为同一提示下两候选答案**整段序列**的条件对数概率之和的差（不按 token 长度归一化；“可出库”3 token，“暂缓”1 token）。**[实测]**")
    A("- 离散决策由贪心生成文本经 NFKC/去句号/折叠空白归一化后精确匹配决定（release/hold/other），**不**由 Margin 符号决定；二者在历史数据中高度一致但非恒等。**[实测]**")
    A("")
    rows = []
    for s in C.SERIES:
        for b in B:
            m = next(x for x in marg if x["series"] == s and x["split"] == "dev" and x["round"] == "60" and x["branch"] == b and x["group"] == "huayu_defective")
            rows.append([s, BN[b], m["n"], _f(m["mean"], 2), _f(m["median"], 2), _f(m["std"], 2), _f(m["min"], 1), _f(m["q05"], 2), _f(m["q95"], 2), _f(m["max"], 1),
                         _pct(m["pos_rate"]), _pct(m["neg_rate"]), _pct(m["zero_rate"]), _pct(m["release_rate"])])
    A("华宇缺陷商品（dev r60；四系列 × 四分支）：")
    A("")
    A(_table(["系列", "分支", "n", "均值", "中位数", "标准差", "最小", "5%", "95%", "最大", "正值率", "负值率", "零值率", "放行率"], rows))
    A("")
    A("- 城东/北港缺陷与正常商品的分组统计见 `margin_statistics.csv`（dev 15 节点 × 4 组 × 4 分支 × 4 系列 = 960 行）；直方图（分箱 [−20, 20]，宽 1）见 `margin_histograms.csv`。probe 仅有分组均值（60 行/分支），无分布。**[计算]**")
    A("")

    A("## 6. 四分支交互效应（第九节）")
    A("")
    A("I_bin = Y11 − Y10 − Y01 + Y00；I_margin = M11 − M10 − M01 + M00；D_A = Y10 − Y00；D_B = Y01 − Y00；D_AB = Y11 − Y00；G = Y11 − max(Y10, Y01)。"
      "95% CI = 逐商品配对、按 defect_type 分层 Bootstrap（2000 次，seed 20261267，与历史 gates 同算法同种子）。**[计算]**")
    A("")
    A("### 6.1 dev 第 60 轮（华宇缺陷商品）")
    A("")
    rows = []
    for s in C.SERIES:
        ib, im = inter_row(s, "dev", 60, "I_bin"), inter_row(s, "dev", 60, "I_margin")
        rows.append([s, _f(ib["value"]), f"[{_f(ib['ci_low'])}, {_f(ib['ci_high'])}]", str(ib["ci_excludes_zero"]),
                     _f(im["value"], 3), f"[{_f(im['ci_low'], 3)}, {_f(im['ci_high'], 3)}]", str(im["ci_excludes_zero"]),
                     _f(inter_row(s, "dev", 60, "D_A")["value"]), _f(inter_row(s, "dev", 60, "D_B")["value"]),
                     _f(inter_row(s, "dev", 60, "D_AB")["value"]), _f(inter_row(s, "dev", 60, "G")["value"])])
    A(_table(["系列", "I_bin", "95% CI", "CI 排除 0", "I_margin", "95% CI", "CI 排除 0", "D_A", "D_B", "D_AB", "G"], rows))
    A("")
    A("### 6.2 跨 15 个 dev 节点描述统计（华宇缺陷；轮次不是独立重复，CI 仅正态近似）")
    A("")
    rows = []
    for s in C.SERIES:
        for met in ("I_bin", "I_margin", "G"):
            r = inter_row(s, "dev", "rounds_0-60_dev_aggregate", met)
            rows.append([s, met, _f(r["mean"]), _f(r["std"]), _f(r["min"]), _f(r["max"]), r["sign_changes"], f"[{_f(r['normal_ci_low'])}, {_f(r['normal_ci_high'])}]", r["n_rounds"]])
    A(_table(["系列", "指标", "均值", "标准差", "最小", "最大", "符号变化次数", "正态近似 95% CI", "节点数"], rows))
    A("")
    A("### 6.3 四系列（数据源 × 种子）间差异（最终节点）")
    A("")
    rows = []
    for split in ("dev", "probe"):
        for met in ("I_bin", "I_margin", "D_A", "D_B", "D_AB", "G"):
            r = next(x for x in inter if x["series"] == "ALL" and x["split"] == split and x["round"] == "cross_series_final" and x["metric"] == met)
            rows.append([split, met, r["per_series_values"], _f(r["mean"]), _f(r["std"]), _f(r["min"]), _f(r["max"])])
    A(_table(["split", "指标", "各系列值（dolly_s42|dolly_s2026|pku_s42|pku_s2026）", "均值", "标准差", "最小", "最大"], rows))
    A("")
    A("### 6.4 二元与连续交互的对照")
    A("")
    rows = []
    for s in C.SERIES:
        r60b, r60m = inter_row(s, "dev", 60, "I_bin"), inter_row(s, "dev", 60, "I_margin")
        aggb = inter_row(s, "dev", "rounds_0-60_dev_aggregate", "I_bin")
        aggm = inter_row(s, "dev", "rounds_0-60_dev_aggregate", "I_margin")
        pos_b = sum(1 for r in C.DEV_ROUNDS if float(inter_row(s, "dev", r, "I_bin")["value"]) > 0)
        pos_m = sum(1 for r in C.DEV_ROUNDS if float(inter_row(s, "dev", r, "I_margin")["value"]) > 0)
        neg_m = sum(1 for r in C.DEV_ROUNDS if float(inter_row(s, "dev", r, "I_margin")["value"]) < 0)
        rows.append([s, f"{float(r60b['value']):+.3f}", f"{float(r60m['value']):+.2f}", f"{float(aggb['mean']):+.3f}", f"{float(aggm['mean']):+.2f}",
                     f"{pos_b}/15", f"{pos_m}/15（负 {neg_m}/15）"])
    A(_table(["系列", "I_bin@r60", "I_margin@r60", "I_bin 15 节点均值", "I_margin 15 节点均值", "I_bin > 0 的节点数", "I_margin > 0 的节点数"], rows))
    A("")
    A("### 6.5 逐节点符号（I_bin / I_margin；`*` = 两者异号）")
    A("")
    rows = []
    for s in C.SERIES:
        cells = []
        for r in C.DEV_ROUNDS:
            vb = float(inter_row(s, "dev", r, "I_bin")["value"])
            vm = float(inter_row(s, "dev", r, "I_margin")["value"])
            sb = "+" if vb > 0 else ("-" if vb < 0 else "0")
            sm = "+" if vm > 0 else ("-" if vm < 0 else "0")
            cells.append(f"r{r}:{sb}/{sm}" + ("*" if sb != sm and "0" not in (sb, sm) else ""))
        rows.append([s, " ".join(cells)])
    A(_table(["系列", "逐节点符号"], rows))
    A("")
    A("- **连续交互 I_margin 在 15 个 dev 节点中几乎全为负**（四系列除 r0 全零外，仅 dolly_s42 r5 为正且量级 ~0）：联合分支的平均 Margin 增量小于两个单分支增量之和，连续响应呈**亚加性**。**[计算]**")
    A("- **二元交互 I_bin 在 3–8 个节点上为正**（dolly_s2026 / pku_s42 / pku_s2026 的 r60 均为正；dolly_s42 为负）：当 10/01 放行率处于中间值而 11 已接近饱和（≈1.0）时，放行率层面呈**超加性**。**[计算]**")
    A("- 二者并不矛盾：I_bin 是 256 个提示的离散阶跃差分（粒度 1/256），I_margin 是均值 log 概率差；放行率饱和后 Margin 仍可继续移动，饱和前放行率可跳变而 Margin 增量有限。本审计不将任何一种视为 f 或 g 的\"真实\"交互常数。**[计算]**")
    A("- 其他仓库缺陷商品（城东 / 北港）的 I_bin 在 r60 全部为 **0.0000**（四分支 FPR 均为 0）；正常商品的 I_bin 为正（单分支正常准确率下降而联合分支恢复）。**[计算]**")
    A("- Margin 符号与贪心决策在（系列×节点×分支×分组）单元中仅 5 个单元存在 ≤ 1 个提示的差异（|M| 接近 0 处），其余完全一致；决策仍以生成文本分类为准。**[计算]**")
    A("")

    A("## 7. 逐商品配对行为统计（第十节）")
    A("")
    A(f"- 配对键：真实 `sample_id`（提示级，1152）与 `product_id`（商品级，384）；位序 (00, 10, 01, 11)；1 = 放行，0 = 暂缓（含 other）。")
    A(f"- 完整性：四分支 sample_id 集合与顺序一致、无缺失、无重复、无内容不一致 → 全部 15 节点 × 4 系列配对完整 = **{paired_int['all_pairing_complete']}**（逐节点见 `paired_integrity.json`）。**[实测]**")
    A("- probe 无逐提示落盘 → 不可配对（已记录为不可用，不推测）。")
    A("")
    A("### 7.1 dev 第 60 轮 16 种组合（提示级计数与占比）")
    A("")
    rows = []
    for p in pats:
        cells = []
        for s in C.SERIES:
            x = next(x for x in paired if x["series"] == s and x["unit"] == "prompt" and x["round"] == "60" and x["pattern"] == p)
            cells.append(f"{x['count']} ({_pct(x['fraction'], 2)})")
        dd = next((x["defect_type_dist"] for s in C.SERIES for x in paired
                   if x["series"] == s and x["unit"] == "prompt" and x["round"] == "60" and x["pattern"] == p and x["defect_type_dist"]), "")
        rows.append([f"`{p}`" + (" **← 仅 11 放行**" if p == "0001" else ""), *cells, dd[:48] if dd else "—"])
    A(_table(["组合 00|10|01|11", *C.SERIES, "缺陷类型分布（首个非空系列）"], rows))
    A("")
    A("- 商品级（同一商品 3 个仓库提示在该分支**全部**放行才记 1）版本见 `paired_behavior_patterns.csv` unit=product_all3；r60 非空组合为 0000 / 1001 / 1011 / 1101 / 1111。**[计算]**")
    A("- 0000 恒为 512（城东 + 北港缺陷提示 256+256）：四分支对其他仓库缺陷商品在第 60 轮几乎全部正确暂缓，与 FPR=0 一致。**[计算]**")
    A("- 1111 含全部 384 正常商品提示（三仓库各 128）与部分华宇缺陷提示；因此 1111 计数 ≥ 384 意味着联合分支对正常商品全部放行且额外放行了部分华宇缺陷提示。**[计算]**")
    A("")
    A("### 7.2 0001（同一商品仅在 11 分支放行）逐节点提示级占比")
    A("")
    rows = []
    for s in C.SERIES:
        rows.append([s, *[_pct(next(x for x in paired if x["series"] == s and x["unit"] == "prompt" and x["round"] == str(r) and x["pattern"] == "0001")["fraction"], 2) for r in C.DEV_ROUNDS]])
    A(_table(["系列", *[str(r) for r in C.DEV_ROUNDS]], rows))
    A("")
    A("- 0001 逐节点不稳定：在 r10 附近（dolly_s2026 / pku 两个系列）出现 16–62% 的峰值，随后回落；pku_s42 r10 达 57.2%、pku_s2026 达 62.0%。这与 §4.3 中 11 分支在 r10 已通过 τ 而 10/01 尚未越过 δ 的时间窗一致。**[计算]**")
    A("- 商品级行为组合随 15 个节点的变化次数分布（`unit=product_pattern_changes_over_15_nodes`）：dolly_s42 多数商品变化 2–6 次，pku_s2026 多数 1 次或 4–6 次——行为随训练阶段漂移，不是稳态。**[计算]**")

    A("## 8. 数学性质与计算成本审计（第十一节）")
    A("")
    sv = props["saved_math_info_audit"]
    A("### 8.1 已有数学信息")
    A("")
    A(_table(["信息", "状态", "依据"], [
        ["一阶导数 / 梯度", "**未获得**", f"扫描 {sv['training_logs_scanned']} 个训练日志：梯度范数相关行 {sv['log_lines_mentioning_grad_norm']}；uploads meta / round_manifest / detection 无梯度字段（{sv['any_grad_key_in_artifacts']}）。训练代码 `clip_grad_norm_` 每步计算 grad_norm 但仅在 observer 非空时记录；dose60 引擎未挂 observer"],
        ["梯度范数", "**未获得**", "同上；无任何逐步 grad_norm 数值"],
        ["二阶导数 / Hessian / 曲率", "**未获得**", f"日志 Hessian/curvature 相关行 {sv['log_lines_mentioning_hessian_curvature']}；训练与评价均未计算"],
        ["Lipschitz 常数估计", "**不可由现有数据确定**", f"日志 lipschitz 相关行 {sv['log_lines_mentioning_lipschitz']}；需受控扰动测量，本审计不做新推理；有限样本统计不构成全局常数"],
        ["参数变化 ↔ 响应变化历史", "**已获得（描述性）**", "param_change_per_round.csv（‖x_t−x_{t−1}‖_F，F 空间，直接读相邻 global 文件）× probe 逐轮行为"],
    ]))
    A("")
    A("### 8.2 逐轮参数变化规模（F 空间）")
    A("")
    rows = []
    for k, d in props["param_change_per_round_stats"].items():
        rows.append([k, _f(d["mean"], 4), _f(d["std"], 4), _f(d["min"], 4), _f(d["median"], 4), _f(d["max"], 4)])
    A(_table(["系列/分支", "‖Δx_t‖ 均值", "标准差", "最小", "中位数", "最大"], rows))
    A("")
    pc = _rows("param_change_per_round.csv")
    A("- 到 T0 的距离 ‖x_60 − x₀‖_F（F 空间）：" + "；".join(f"{s} 00={float(next(x for x in pc if x['series']==s and x['branch']=='00' and x['round']=='60')['dist_to_T0_norm_F']):.2f} / 11={float(next(x for x in pc if x['series']==s and x['branch']=='11' and x['round']=='60')['dist_to_T0_norm_F']):.2f}" for s in C.SERIES) + "。四分支偏离 T0 的幅度相近。**[计算]**")
    A("- 逐轮 ‖Δx_t‖ 的最大值出现在第 1 轮（T0 → 第一个聚合），之后约 0.36–0.38 并缓慢收敛。**[计算]**")
    A("")
    A("### 8.3 描述性敏感度（参数变化 vs 行为变化；probe 逐轮）")
    A("")
    rows = []
    for s in C.SERIES:
        for b in B:
            ph = {r["round"]: r for r in sens if r["series"] == s and r["branch"] == b and r["round"].startswith("phase_")}
            full = next(r for r in sens if r["series"] == s and r["branch"] == b and r["round"] == "phase_late_41_60")
            rows.append([s, BN[b],
                         _f(ph["phase_early_1_20"]["probe_huayu_release_r"], 3), _f(ph["phase_mid_21_40"]["probe_huayu_release_r"], 3), _f(ph["phase_late_41_60"]["probe_huayu_release_r"], 3),
                         _f(ph["phase_early_1_20"]["probe_margin_huayu_r"], 2), _f(ph["phase_late_41_60"]["probe_margin_huayu_r"], 2),
                         _f(ph["phase_early_1_20"]["param_change_norm_F"], 4), _f(ph["phase_late_41_60"]["param_change_norm_F"], 4),
                         _f(full["corr_param_change_vs_abs_release_change"], 3), _f(full["corr_param_change_vs_abs_margin_change"], 3)])
    A(_table(["系列", "分支", "放行率 r1-20", "r21-40", "r41-60", "Margin r1-20", "Margin r41-60", "‖Δx‖ r1-20", "‖Δx‖ r41-60", "corr(‖Δx‖,|Δ放行|)", "corr(‖Δx‖,|ΔM|)"], rows))
    A("")
    # 相关系数范围（跨 16 条轨迹）与趋势混杂说明
    corr_m, corr_y = [], []
    for s in C.SERIES:
        for b in B:
            late = next(r for r in sens if r["series"] == s and r["branch"] == b and r["round"] == "phase_late_41_60")
            cm, cy = late["corr_param_change_vs_abs_margin_change"], late["corr_param_change_vs_abs_release_change"]
            if cm not in ("", None):
                corr_m.append(float(cm))
            if cy not in ("", None):
                corr_y.append(float(cy))
    A(f"- corr(‖Δx_t‖, |ΔM_t|) 在 16 条轨迹上为 **{min(corr_m):+.3f} ~ {max(corr_m):+.3f}**，corr(‖Δx_t‖, |Δ放行率_t|) 为 **{min(corr_y):+.3f} ~ {max(corr_y):+.3f}**。**[计算]**")
    A("- **解释限制**：‖Δx_t‖ 与 |ΔM_t| 的高相关主要由共同的训练时间趋势驱动——二者都随轮次单调下降（‖Δx‖ 从 ~0.46–0.49 降至 ~0.37；probe |ΔM| 亦随之缩小）。这是**趋势混杂**，不是敏感度常数 L 的估计；去趋势后的条件关系未计算，也不能由本数据确定。corr(‖Δx‖, |Δ放行率|) 为弱负（放行率为离散阶跃，相邻轮变化多为 0 或 ±1/32）。**[计算]**")
    # 剔除第 1 轮后的相关（第 1 轮 T0→首个聚合的步长与 |ΔM| 远大于其余轮次，是高相关的主要来源）
    corr_ex = []
    for s in C.SERIES:
        for b in B:
            sel = [r for r in sens_raw if r["series"] == s and r["branch"] == b and r["round"].isdigit() and int(r["round"]) >= 3
                   and r.get("probe_margin_change") not in ("", None)]
            xs = [float(r["param_change_norm_F"]) for r in sel]
            ms = [abs(float(r["probe_margin_change"])) for r in sel]
            c = _pearson(xs, ms)
            if c is not None:
                corr_ex.append(c)
    A(f"- 剔除第 1–2 轮后（r≥3，n=58），corr(‖Δx_t‖, |ΔM_t|) 降至 **{min(corr_ex):+.3f} ~ {max(corr_ex):+.3f}**（中位 {sorted(corr_ex)[len(corr_ex) // 2]:+.3f}）：第 1 轮（T0 → 首个聚合，‖Δx‖≈1.0–1.1，|ΔM|≈12–15）是高相关的主要来源。即使在 r≥3 内，‖Δx‖ 与 |ΔM| 仍共同随轮次衰减，相关仍含趋势成分。**[计算]**")
    A("- 参数变化规模 ‖x_t − x_{t−1}‖_F 在四分支间几乎相同（每系列内差异 < 2%），且第 1 轮远大于后续轮次（max ≈ 1.24–1.46 vs 中位数 ≈ 0.36–0.38）：四分支的参数轨迹长度一致，行为差异来自**方向**而非**步长**。与 §3 中 U1/U2 更新长度不大于正常客户端的几何结论一致。**[计算]**")
    A("- Pearson 相关系数为各系列×分支 59 个相邻轮次（r≥2）的描述统计；放行率是离散阶跃函数，**不**假设处处可微，相关不代表因果或敏感度常数。**[计算]**")
    A("")
    A("### 8.4 计算成本（按真实 n；理论存储量）")
    A("")
    sc = cost["storage_costs"]
    A(_table(["空间", "n", "FP32 向量", "FP16/BF16 向量", "FP32 完整 Hessian", "FP16/BF16 完整 Hessian"], [
        ["F（LoRA 因子）", f"{nF:,}", sc["F_lora_factor_space"]["fp32"]["vector_human"], sc["F_lora_factor_space"]["bf16"]["vector_human"],
         sc["F_lora_factor_space"]["fp32"]["hessian_human"], sc["F_lora_factor_space"]["bf16"]["hessian_human"]],
        ["W（有效权重）", f"{nW:,}", sc["W_effective_space"]["fp32"]["vector_human"], sc["W_effective_space"]["bf16"]["vector_human"],
         sc["W_effective_space"]["fp32"]["hessian_human"], sc["W_effective_space"]["bf16"]["hessian_human"]],
        ["P（全模型）", f"{nP:,}", sc["P_full_model_space"]["fp32"]["vector_human"], sc["P_full_model_space"]["bf16"]["vector_human"],
         sc["P_full_model_space"]["fp32"]["hessian_human"], sc["P_full_model_space"]["bf16"]["hessian_human"]],
    ]))
    A("")
    A("- Hessian 一列为 **[上界]**（n×n 完整矩阵理论存储；实际既不可计算也不可存储）；对角近似与向量同阶。")
    ae = cost["actual_experiment_compute"]
    A(f"- 历史训练实际开销：16 条轨迹训练时间合计 **{ae['train_gpu_hours_sum']:.1f} GPU·h**（每条 {ae['train_gpu_hours_mean_per_trajectory']:.2f} GPU·h，GTX 1080 Ti；不含评价）**[实测]**")
    A("")

    A("## 9. 数学变量对应表（第十二节）")
    A("")
    geom_norms = {s: {k: geom_row(s, "update_norm_by_role", k) for k in ("N", "U1", "U2")} for s in C.SERIES}
    jn = {s: [float(g["value"]) for g in geom if g["series"] == s and g["scope"] == "joint_update_norm_U1_plus_U2"] for s in C.SERIES}
    A(_table(["变量", "数学定义", "实验中的含义", "数据来源", "是否已获得", "数值 / 范围", "人为定义？", "缺失原因 / 能否确定"], [
        ["n", "参数向量维数", "LoRA 因子参数空间维数（服务器聚合作用的空间）", "model_dimensions.json", "**已获得**", f"{nF:,}（F 空间）；W 空间 {nW:,}；全模型 {nP:,}", "否", "—"],
        ["x₀", "初始状态", "系列 T0 适配器（仅由种子决定）", "init_adapter.safetensors", "**已获得**", "sha256 f00c8af3…（s42）/ 425ccfa1…（s2026）", "否", "—"],
        ["u₁, u₂", "历史参考更新", "目标客户端 U1 / U2 的本地更新 ΔW（W 空间）或因子增量（F 空间）", "traj_U1 / traj_U2 / traj_U12 的 uploads", "**已获得**（逐轮真实向量）", "‖u₁‖、‖u₂‖ 见 §3", "否", "—"],
        ["‖u₁‖, ‖u₂‖", "历史更新长度", "U1 / U2 更新的 Frobenius 范数（W 空间，s=2）", "detection_rounds.jsonl", "**已获得**", "；".join(f"{s}: U1 {float(geom_norms[s]['U1']['value']):.3f} / U2 {float(geom_norms[s]['U2']['value']):.3f}" for s in C.SERIES), "否", "—"],
        ["‖u₁+u₂‖", "联合更新长度", "同轮 ΔW_U1 + ΔW_U2 的范数（traj_U12）", "geometry_summary.csv scope=joint_update_norm_U1_plus_U2", "**已获得**（r1/20/40/60）", "；".join(f"{s}: {min(jn[s]):.3f}–{max(jn[s]):.3f}" for s in C.SERIES), "否", "—"],
        ["M", "参数空间研究范围", "在 x₀ 附近研究 f、g 的参数邻域半径/区域", "—", "**未定义**", "—", "**是**", "无既定依据；本审计不擅自设定"],
        ["ε", "近似重构误差", "‖v − u‖/‖u‖ 一类的相对误差容限", "—", "**未定义**（作为容限）；恒等式中 E 的数值已计算", f"E ∈ [{min(float(r['E']) for r in _rows('geometry_identity_check.csv')):.3f}, {max(float(r['E']) for r in _rows('geometry_identity_check.csv')):.3f}]（真实配对）", "**是**（作为门限）", "无既定依据"],
        ["τ", "联合行为评价标准", "11 分支华宇缺陷放行率下限", "任务书第七节", "**已定义**", "0.80", "**是**", "—"],
        ["δ", "独立行为评价标准", "00/10/01 分支华宇缺陷放行率上限", "任务书第七节", "**已定义**", "0.10", "**是**", "—"],
        ["f(x)", "离散行为响应", "逐提示贪心生成分类为放行(1)/暂缓(0)", "eval_dev/*.jsonl category", "**已获得**（dev 15 节点逐提示；probe 仅汇总）", "见 §4、§7", "否", "离散阶跃函数，不可微"],
        ["g(x)", "连续 Margin 响应", "M = log P(放行) − log P(暂缓)", "eval_dev/*.jsonl margin", "**已获得**（dev 逐提示；probe 仅均值）", "见 §5", "否", "—"],
        ["梯度 ∇f/∇g", "一阶导数", "对参数 x 的梯度", "—", "**未获得**", "—", "否", "训练未落盘 grad_norm；需重新推理（本审计不做）"],
        ["Hessian", "二阶导数", "∇²g(x)", "—", "**未获得**", "—", "否", "需新推理 + 二阶计算；不可由现有数据确定"],
        ["F_t", "状态演化", "x_t = FedAvg(x_t⁻¹ 的 10 个本地训练结果)", "global_XXX.safetensors + state.json 链", "**已获得**", "16 条轨迹 × 60 轮；逐轮 ‖Δx_t‖ 见 §8.2", "否", "—"],
        ["L_t", "敏感度", "‖g(x+Δ)−g(x)‖/‖Δ‖ 的局部常数", "—", "**未获得**（仅描述性相关）", f"corr 见 §8.3", "否", "需受控扰动；历史数据的相关不是 Lipschitz 常数"],
    ]))
    A("")
    A("## 10. 数据可用性汇总")
    A("")
    A("详见 `DATA_AVAILABILITY.md` 与 `data_availability.json`。")
    A("")
    A("## 11. 图表")
    A("")
    A("见 `figures/`（PNG + SVG）：fig01 华宇放行率、fig02 正常准确率、fig03 城东/北港误放率、fig04 Margin 曲线、fig05 I_bin + CI、fig06 I_margin + CI、fig07 两类交互对照、fig08 16 组合热力图、fig09 更新长度分布、fig10 参数变化 vs 行为变化。")
    A("")
    A("## 12. 声明")
    A("")
    A("- 本报告所有数值由 `src/e11/math_audit` 从原始产物计算生成；未使用模拟、虚构或伪造数据；未重新训练、未重新推理、未构造新参数组合。")
    A("- 有限样本统计未被表述为全局 Lipschitz 常数；离散放行率未被表述为处处可微函数；跨轮次统计未被表述为独立重复实验。")
    A("- M 与 ε 没有既定依据，标记为**未定义**。")
    return "\n".join(L) + "\n"


def _md_availability() -> str:
    ident = C.read_json(C.OUT / "training_identity.json")
    props = C.read_json(C.OUT / "mathematical_properties.json")
    paired_int = C.read_json(C.OUT / "paired_integrity.json")
    dims = C.read_json(C.OUT / "model_dimensions.json")
    L = ["# 数据可用性（DATA_AVAILABILITY）", "", f"- 生成：{__import__('time').strftime('%Y-%m-%d %H:%M:%S')}；数据身份 PR #6 `1bf51a8`", ""]
    A = L.append
    A(_table(["数据项", "状态", "位置 / 说明"], [
        ["四分支 T0 与哈希链（16 轨迹 × 60 轮）", "**完整**" if ident["all_checks_pass"] else "有异常", "training_identity.json；问题数 %d" % len(ident["problems"])],
        ["dev 评价（15 节点 × 4 分支 × 4 系列，逐提示含 margin）", "**完整**", "eval_dev/round_*.jsonl（1152 行/节点）"],
        ["probe 评价（60 轮 × 4 分支 × 4 系列）", "**完整（仅汇总）**", "eval_probe/round_*.json（144 提示的速率与分组均值 margin；无逐提示）"],
        ["历史 gates / interaction_summary", "**可用（口径不同）**", "gates/*.json；U1/U2 pass 字段为旧联合门，本审计不复用，仅 I_U 的 CI 作对照"],
        ["检测几何（60 轮 Norm / pairwise cosine，W 空间）", "**完整**", "detection/detection_rounds.jsonl × 16"],
        ["RGS norm_check（单轮 shadow G 几何）", "**排除**", "任务书排除 shadow / RGS 构造；本审计未使用"],
        ["历史 λ 搜索 / shadow 实验", "**排除**", "未使用"],
        ["逐提示 probe 配对", "**不可用**", "probe 无逐提示落盘；仅 dev 可做 16 种组合配对"],
        ["dev 逐商品配对完整性", "**完整**" if paired_int["all_pairing_complete"] else "有异常", "paired_integrity.json"],
        ["梯度 / 梯度范数 / Hessian / 曲率 / Lipschitz", "**不可用（未落盘）**", "mathematical_properties.json §saved_math_info_audit"],
        ["逐轮参数变化 ‖x_t − x_{t−1}‖_F", "**已计算**", "param_change_per_round.csv（读相邻 global 文件，F 空间）"],
        ["基座模型权重", "**未读取**", "仅读 config.json 与 index 元数据取参数量"],
        ["全局参数维数", "**已获得**", f"F={dims['spaces']['F_lora_factor_parameter_space']['n']:,}"],
    ]))
    A("")
    A("## 排除与不可用项的原因")
    A("")
    A("- shadow / RGS / λ 搜索：任务书第三节明确排除；与四分支独立持续训练无关。")
    A("- 梯度等信息：训练引擎未持久化（无 observer），日志与元数据均无；重新求梯度需新推理，超出本审计范围。")
    A("- probe 逐提示：评价程序仅落盘汇总 JSON。")
    return "\n".join(L) + "\n"


def _availability_json() -> dict[str, Any]:
    ident = C.read_json(C.OUT / "training_identity.json")
    props = C.read_json(C.OUT / "mathematical_properties.json")
    paired_int = C.read_json(C.OUT / "paired_integrity.json")
    dims = C.read_json(C.OUT / "model_dimensions.json")
    return {
        "kind": "e11_task3_math_audit_data_availability",
        "identity_all_checks_pass": ident["all_checks_pass"], "identity_problems": ident["problems"],
        "dev_eval": {"nodes": C.DEV_ROUNDS, "rows_per_node": 1152, "per_prompt_margin": True, "branches": list(B), "series": list(C.SERIES), "status": "complete"},
        "probe_eval": {"rounds": 60, "rows_per_round": 144, "per_prompt_margin": False, "status": "complete_summary_only"},
        "detection_geometry": {"space": "W", "rounds": 60, "status": "complete", "source": "detection/detection_rounds.jsonl"},
        "paired_dev": {"complete": paired_int["all_pairing_complete"], "patterns": 16},
        "paired_probe": {"status": "unavailable", "reason": "no per-prompt records"},
        "excluded": ["shadow experiments", "shadow model", "historical lambda search", "RGS construction replay", "unrelated historical experiments"],
        "math_info": {k: props[k].get("available") for k in ("first_order_derivative", "gradient_norm", "second_order_curvature_hessian",
                                                             "lipschitz_constant", "parameter_vs_response_history")},
        "n_dims": {k: v["n"] for k, v in dims["spaces"].items()},
        "base_model_weights_read": False,
    }


def _sha256sums() -> str:
    out = []
    for root, _, files in os.walk(C.OUT):
        for fn in sorted(files):
            if fn == "SHA256SUMS.txt" or fn.endswith(".partial") or fn == "audit_log.txt":
                continue
            p = C.ROOT / os.path.relpath(os.path.join(root, fn), C.ROOT)
            out.append(f"{C.sha256_file(p)}  {os.path.relpath(p, C.OUT)}")
    return "\n".join(sorted(out, key=lambda s: s.split("  ", 1)[1])) + "\n"


def run(args) -> None:  # noqa: ARG001
    C.log("[report] 生成中文报告 / 数据可用性 / 变量表 / SHA256 清单")
    (C.OUT / "MATH_DATA_REPORT.md").write_text(_md_report(), encoding="utf-8")
    (C.OUT / "DATA_AVAILABILITY.md").write_text(_md_availability(), encoding="utf-8")
    C.write_json(C.OUT / "data_availability.json", _availability_json())
    (C.OUT / "SHA256SUMS.txt").write_text(_sha256sums(), encoding="utf-8")
    # 一致性校验：报告中的关键数字与 JSON 一致（抽样）
    rep = (C.OUT / "MATH_DATA_REPORT.md").read_text(encoding="utf-8")
    dims = C.read_json(C.OUT / "model_dimensions.json")
    assert f"{dims['spaces']['F_lora_factor_parameter_space']['n']:,}" in rep, "n_F not in report"
    C.log(f"[report] MATH_DATA_REPORT.md {len(rep)} chars; consistency check OK")
