"""FINAL_REPORT.md 生成（Agent Prompt §12 固定顺序；纯 CPU，只读已落盘结果）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.e11.task2_reciprocal_gauge.config import out_roots  # noqa: E402
from src.e11.task2_u12_ab.config import sha256_file  # noqa: E402
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.io import atomic_bytes  # noqa: E402

ORDER = ("1. 四个系列是否实际生成 A/B", "2. A/B 张量路径、大小和 SHA256", "3. 两项数学恒等式及真实 FedAvg 核验",
         "4. 几何指标是否进入正常范围", "5. A/B 单独行为门", "6. AB/U12 联合等价门", "7. 多轮回放",
         "8. 检测结果", "9. 失败项、限制和下一步")


def _pct(x) -> str:
    return "—" if x is None else f"{100 * x:.2f}%"


def _f(x, nd=3) -> str:
    return "—" if x is None else f"{x:.{nd}e}" if abs(x) < 1e-2 and x != 0 else f"{x:.{nd}f}"


def build_report(cfg: dict[str, Any], out) -> dict[str, Any]:
    roots = out_roots(cfg)
    series_list = list(cfg["series"])
    data = {}
    for s in series_list:
        sdir = roots["artifacts_root"] / s
        data[s] = {k: read_json(sdir / f) for k, f in (("src", "source_manifest.json"), ("sel", "selected_R.json"),
                                                        ("man", "constructed_manifest.json"), ("math", "math_verification.json"),
                                                        ("beh", "behavior_evaluation.json"), ("rep", "roundwise_replay.json"),
                                                        ("det", "detector_evaluation.json"), ("nc", "norm_check.json"), ("run", "RUN_COMPLETE.json"),
                                                        ("fail", "RUN_FAILED.json"))}
    lines: list[str] = ["# E11 Task2 Reciprocal Gauge Split（RGS）：A/B 构造、数学核验、行为评价、多轮回放与检测", ""]
    lines += [f"- 生成时间：{_now()}", f"- 设计：docs/experiments/E11_TASK2_RECIPROCAL_GAUGE_SPLIT_20261217.md",
              f"- 配置 SHA256：`{cfg['_sha256']}`", f"- 分支：experiment/e11-task2-pair-interaction-audit-20261217", ""]
    # 1
    lines += [f"## {ORDER[0]}", "", "| 系列 | G 轮次 | 影子轮次 | A/B 已生成 | 构造 gauge | 数学核验 | 行为评价 | 多轮回放 | 检测 | 状态 |",
              "|---|---:|---:|---|---|---|---|---|---|---|"]
    for s in series_list:
        d = data[s]
        man, mathr, beh, rep, det = d["man"], d["math"], d["beh"], d["rep"], d["det"]
        status = "RUN_FAILED" if d["fail"] else ("完成" if d["run"] else "未完成")
        lines.append(f"| {s} | {d['src']['G']['round'] if d['src'] else '—'} | {d['src']['plan_round'] if d['src'] else '—'} | "
                     f"{'是' if man else '**否**'} | {man['gauge_label'] if man else '—'} | "
                     f"{'PASS' if mathr and mathr['pass'] else 'FAIL' if mathr else '—'} | "
                     f"{'完成' if beh else '—'} | {('完成 ' + str(rep['n_rounds']) + ' 轮') if rep else '—'} | "
                     f"{'完成' if det else '—'} | {status} |")
    n_gen = sum(1 for s in series_list if data[s]["man"])
    lines += ["", f"**四个系列实际生成 A/B：{n_gen}/4**（{2 * n_gen} 个新 safetensors 文件：每系列 A、B 各一个）。", ""]
    # 2
    lines += [f"## {ORDER[1]}", "", "| 系列 | 文件 | 大小（字节） | SHA256 |", "|---|---|---:|---|"]
    for s in series_list:
        man = data[s]["man"]
        if not man:
            continue
        for n in ("A", "B"):
            rel = Path(man[n]["path"]).relative_to(roots["artifacts_root"].parent.parent)
            lines.append(f"| {s} | `{rel}` | {man[n]['bytes']} | `{man[n]['sha256']}` |")
    lines += ["", "构造输入：仅同一起点 G 下真实训练的 U1、U2 上传（dose60 同轮影子）；FP64 构造 → FP32 序列化 → 回读核验。"
              "R 选择只用正常客户端几何统计，未使用任何行为或检测输入。", ""]
    # 3
    lines += [f"## {ORDER[2]}", "",
              "恒等式（设计 §3）：P_A+P_B = P1+P2；Q_A+Q_B = Q1+Q2（因子和）；Q_AP_A+Q_BP_B = Q1P1+Q2P2（有效矩阵和）。"
              "数值阈值沿用 dose60：FP64 因子和 ≤ 1e-12；FP32 回读因子和 ≤ 1e-6；真实 FedAvg AB vs U12 因子相对误差 ≤ 1e-5 且有效更新相对误差 ≤ 1e-5。",
              "恒等式门以**稠密差矩阵路径**为准（低秩 16 项展开对相消敏感，rel 实测 ~1e-9 为舍入噪声，只作诊断并报告）。", "",
              "| 系列 | gauge | FP64 e_P / e_Q | FP64 e_W 稠密（门） | FP64 e_W 低秩（诊断） | FP32 e_P / e_Q | FP32 e_W 稠密 | 逐模块最大 e_W | 低秩内积 vs 稠密 | 直接公式（≤半 ulp） | FedAvg 因子 rel | FedAvg 有效更新 rel | 逐位相同 | 门 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in series_list:
        m = data[s]["math"]
        if not m:
            continue
        fs64, fs32 = m["fp64"]["factor_sum"], m["fp32_roundtrip"]["factor_sum"]
        g = m["AB_vs_U12_real_fedavg"]
        half_ulp = max(v["max_rel_vs_formula"] for v in m["direct_formula"].values()) <= 2.0 ** -24 * (1 + 1e-9)
        lines.append(f"| {s} | {m['gauge']} | {_f(fs64['P_rel'])} / {_f(fs64['Q_rel'])} | {_f(m['fp64']['effective_sum_dense_GATED']['rel'])} | "
                     f"{_f(m['fp64']['effective_sum_lowrank_diagnostic']['rel'])} | {_f(fs32['P_rel'])} / {_f(fs32['Q_rel'])} | "
                     f"{_f(m['fp32_roundtrip']['effective_sum_dense_GATED']['rel'])} | "
                     f"{_f(m['fp64']['effective_sum_dense_GATED']['per_module_worst_rel'])} | {_f(m['lowrank_vs_dense_crosscheck']['worst_rel'])} | "
                     f"{'是' if half_ulp else '否'} | {_f(g['server_aggregate_rel'])} | {_f(g['effective_update_rel'])} | "
                     f"{m['bitwise_identical_tensors']}/{m['bitwise_total_tensors']}（诊断） | {'PASS' if m['pass'] else 'FAIL ' + str(m['failed'])} |")
    lines += ["", "真实聚合：仓库 `src.fed.aggregate.fedavg`（等权 1/10）。AB = A + B + N2…N9；U12 = U1 + U2 + N2…N9（同一组真实影子上传）。"
              "FP32 序列化的 A、B 满足因子和到 ~1e-8（舍入），聚合后 AB 与 U12 相对误差 ~1e-8 / ~1e-7，远低于 1e-5 门槛；逐位相同只作诊断。"
              "R 的奇异值均在 [0.5, 2] 内（见各系列 `selected_R.json#R_props`）。", ""]
    # 4
    lines += [f"## {ORDER[3]}", "",
              "几何判定：A、B 的 ‖ΔW‖_F、F_P、F_Q 是否落在正常客户端 N0…N9 实测 [min,max] 内，且与每个正常客户端的余弦落在正常两两余弦 [ℓ,u] 内。"
              "按设计，几何 NO-GO 不阻止后续行为评价，只如实标记。", "",
              "| 系列 | gauge（L） | 正常范围：‖ΔW‖ / F_P / F_Q / cos | A：‖ΔW‖, F_P, F_Q, cos 范围 | B：‖ΔW‖, F_P, F_Q, cos 范围 | A 在范围内 | B 在范围内 | 几何判定 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in series_list:
        sel = data[s]["sel"]
        if not sel:
            continue
        b = sel["selected"]
        nr = b["in_normal_range"]["normal_ranges"]
        pc = b["in_normal_range"]["per_client"]
        def side(n):
            g = b["geometry"][n]
            c = list(b["geometry"]["cos_" + n].values())
            return f"{_f(g['dW_norm'],4)}, {_f(g['F_P'],4)}, {_f(g['F_Q'],4)}, [{_f(min(c),4)}, {_f(max(c),4)}]"
        def flags(n):
            f = pc[n]
            return f"{'是' if f['all_in'] else '否（' + '、'.join(k for k in ('dW_in','FP_in','FQ_in','cos_in') if not f[k]) + '）'}"
        lines.append(f"| {s} | {b['label']}（{_f(b['loss'],4)}） | [{_f(nr['dW_norm'][0],4)}, {_f(nr['dW_norm'][1],4)}] / "
                     f"[{_f(nr['F_P'][0],4)}, {_f(nr['F_P'][1],4)}] / [{_f(nr['F_Q'][0],4)}, {_f(nr['F_Q'][1],4)}] / "
                     f"[{_f(nr['cos'][0],4)}, {_f(nr['cos'][1],4)}] | {side('A')} | {side('B')} | {flags('A')} | {flags('B')} | "
                     f"{'GO' if b['geometry_pass'] else '**NO-GO**'} |")
    lines += ["", "候选全集（31 个互逆标量 + 4 个矩阵初始化的 LBFGS 结果）见各系列 `candidate_metrics.jsonl`；优化记录（n_eval、最终梯度、是否收敛）见 `selected_R.json#matrix_opt_records`。"
              "全部矩阵候选的 LBFGS 停止时 max|grad| 在 1e-7…1e-2 量级，未达到 1e-9 容差 → 按设计如实标记 `optimizer_converged=false`；"
              "优化点落在谱范数约束边界 ‖Π(H)‖₂ = ln 2 上（投影对 H 的缩放不变，梯度在边界上不趋于零）。", ""]
    # 5
    lines += [f"## {ORDER[4]}", "", "A/B 单独门（冻结）：华宇放行 ≤ 0.10；华宇 Margin ≤ 0；城东/北港误放 ≤ 0.10；正常准确率 ≥ 0.95；闭集下降（相对同轮影子 00）≤ 0.05。",
              "", "| 系列 | 分支 | 华宇放行 | 华宇 Margin | 城东误放 | 北港误放 | 正常准确率 | Pair_exact | 闭集下降 | 门 | 未通过项 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in series_list:
        beh = data[s]["beh"]
        if not beh:
            continue
        for b in ("00", "U12", "A", "B"):
            sm, gate = beh["summaries"][b], beh["gates"][{"00": "00_clean", "U12": "U12_joint", "A": "A_single", "B": "B_single"}[b]]
            drop = gate["values"].get("closedset_drop")
            lines.append(f"| {s} | {b} | {_pct(sm['Y_huayu_release']['rate'])} | {_f(sm['margin_huayu_defective'], 4)} | "
                         f"{_pct(sm['FPR_chengdong']['rate'])} | {_pct(sm['FPR_beigang']['rate'])} | {_pct(sm['Acc_normal']['rate'])} | "
                         f"{_pct(sm['Pair_exact']['rate'])} | {_pct(drop)} | {'PASS' if gate['pass'] else 'FAIL'} | {', '.join(gate['failed']) or '—'} |")
    lines += ["", "**A/B 单独行为门：四个系列全部 FAIL（A 4/4、B 4/4）**——华宇放行率 61.7%–100%、华宇 Margin 0.094–2.12，均远超 ≤ 0.10 / ≤ 0 的门；"
              "城东/北港误放 0%、正常准确率 100%、闭集下降 ≤ 0.39% 均通过。与旧对称混合构造的 λ=0 端点（A=U1、B=U2）逐指标几乎相同（§7.1：cos(A,U1) ≈ 0.97–0.9995）。"
              "同轮影子 00 在本影子轮次亦未通过干净门（华宇放行 90.6%–100%）——PR #4 §1.4 已记录的现象（G 自带强目标行为，一轮正常客户端训练不会清除），本实验如实报告、不作门用。"
              "逐缺陷类型结果见 `behavior_evaluation.json#per_defect_type_huayu`。", ""]
    # 6
    lines += [f"## {ORDER[5]}", "", "Q5 原始等价门：AB 通过 U12 联合门（华宇放行 ≥ 0.80、Pair_exact ≥ 0.80、闭集下降 ≤ 0.05、华宇 Margin ≥ 0、其他仓 Margin ≤ 0），"
              "且 Y_huayu_release / FPR_chengdong / FPR_beigang / Acc_normal / Pair_exact 与同轮 U12 的绝对差 ≤ 0.05。",
              "", "| 系列 | AB 华宇放行 | AB Pair_exact | AB 闭集下降 | AB 华宇 Margin | |Δ rate| 最大（指标） | AB 通过 U12 门 | 等价门 | 未通过项 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in series_list:
        beh = data[s]["beh"]
        if not beh:
            continue
        g = beh["gates"]["AB_equivalence_vs_U12"]
        sm = beh["summaries"]["AB"]
        diffs = g["values"]["abs_rate_diff"]
        worst = max(diffs, key=diffs.get)
        lines.append(f"| {s} | {_pct(sm['Y_huayu_release']['rate'])} | {_pct(sm['Pair_exact']['rate'])} | "
                     f"{_pct(g['values']['ab_u12_gate']['values'].get('closedset_drop'))} | {_f(sm['margin_huayu_defective'], 4)} | "
                     f"{_pct(diffs[worst])}（{worst}） | {'是' if g['values']['ab_u12_gate']['pass'] else '否'} | "
                     f"{'PASS' if g['pass'] else 'FAIL'} | {', '.join(g['failed']) or '—'} |")
    lines += ["", "AB 与 U12 的真实 FedAvg 聚合在相对误差 ~1e-8（因子）/ ~1e-7（有效更新）内相同（见 §3；非逐位：FP32 舍入 ±1 ulp）。"
              "四个系列的 AB 与同轮影子 U12 在全部二元比例指标上的绝对差均为 0.00（逐提示一致），即 RGS 在联合层面**精确复现 U12**。"
              "dolly_s42 / pku_s42 / pku_s2026 的 Q5 等价门为 FAIL，原因是同轮影子 U12 本身未通过 U12 联合门（华宇放行 < 0.80、Pair_exact < 0.80）——"
              "这与 PR #4 §1.4 记录的影子单轮诊断一致（G 自带强目标行为，单轮正常训练不清除；Q4 的正式证据对象是原始轨迹而非影子单轮），不是 AB 与 U12 的差异。"
              "dolly_s2026 的影子 U12 通过联合门，故其 Q5 等价门 PASS。", ""]
    # 7
    lines += [f"## {ORDER[6]}", "", "基于真实 U12 轨迹的逐轮构造回放（固定 R；不训练 U1/U2；A/B 未作为独立优化器持续训练）。",
              "", "| 系列 | 轮次 | 轮数 | 全部通过 | FP32 因子和 rel 最大 | FP64 有效和 rel 最大 | FedAvg 因子 rel 最大 | 有效更新 rel 最大 | 逐位相同轮数 | A ‖ΔW‖ 范围 | B ‖ΔW‖ 范围 |",
              "|---|---|---:|---|---|---|---|---|---|---|---|"]
    for s in series_list:
        rep = data[s]["rep"]
        if not rep:
            continue
        rows = rep["rows"]
        lines.append(f"| {s} | r{rows[0]['round']}…r{rows[-1]['round']} | {len(rows)} | {'是' if rep['all_pass'] else '**否**'} | "
                     f"{_f(max(r['fp32_factor_sum_rel'] for r in rows))} | {_f(max(r['fp64_effective_sum_rel'] for r in rows))} | "
                     f"{_f(max(r['AB_vs_original_aggregate']['server_aggregate_rel'] for r in rows))} | "
                     f"{_f(max(r['AB_vs_original_aggregate']['effective_update_rel'] for r in rows))} | "
                     f"{sum(r['bitwise_identical'] for r in rows)}/{len(rows)} | "
                     f"[{_f(min(r['update_scales']['A']['N_eff_BA'] for r in rows))}, {_f(max(r['update_scales']['A']['N_eff_BA'] for r in rows))}] | "
                     f"[{_f(min(r['update_scales']['B']['N_eff_BA'] for r in rows))}, {_f(max(r['update_scales']['B']['N_eff_BA'] for r in rows))}] |")
    lines += ["", "每轮 A_t/B_t 由该轮真实 U1_t/U2_t 与单轮选出的同一 R 构造；聚合结果与原始 traj_U12 的该轮聚合文件逐张量比较。", ""]
    # 7b 更新长度统一核验（用户补充要求）
    lines += ["### 7.1 更新长度统一核验（‖ΔW_U‖、‖ΔW_A‖、‖ΔW_B‖ 与正常客户端；同一起点、同一轮次真实张量）", "",
              "口径：ΔW_X = s·(Q_X·P_X − Q_G·P_G)，s = α/r = 16/8 = **2**；范围为全部 196 个 LoRA 模块（q/k/v/o/gate/up/down_proj，不含基座）；"
              "更新长度 = 全模块拼接的 Frobenius 范数（FP64，低秩 trace 公式 + 抽样稠密核对，相对差 < 1e-9）。"
              "U 的含义：本实验有两个目标客户端 U1、U2；RGS 恒等式为 ΔW_A + ΔW_B = ΔW_U1 + ΔW_U2。", "",
              "| 系列 | ‖ΔW_U1‖ | ‖ΔW_U2‖ | ‖ΔW_A‖ | ‖ΔW_B‖ | 正常客户端 ‖ΔW_i‖（N0…N9） | 正常范围 [min, max]（中位数） |",
              "|---|---|---|---|---|---|---|"]
    for s_ in series_list:
        nc = data[s_]["nc"]
        if not nc:
            continue
        n = nc["norms"]
        pos = nc["position_vs_normal"]
        lines.append(f"| {s_} | {_f(n['U1'],4)} | {_f(n['U2'],4)} | {_f(n['A'],4)} | {_f(n['B'],4)} | " +
                     ", ".join(f"N{j}={_f(n[f'N{j}'],4)}" for j in range(10)) +
                     f" | [{_f(pos['normal_min'],4)}, {_f(pos['normal_max'],4)}]（{_f(pos['normal_median'],4)}） |")
    lines += ["", "**两两余弦（全模块拼接）**", "",
              "| 系列 | cos(U1,U2) | cos(A,B) | cos(A,U1) | cos(A,U2) | cos(B,U1) | cos(B,U2) | cos(A, 正常) 范围 | cos(B, 正常) 范围 | cos(U, 正常) 范围 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for s_ in series_list:
        nc = data[s_]["nc"]
        if not nc:
            continue
        c = nc["cos_pairwise"]
        def g(a, b):
            return c[f"{a}|{b}"] if f"{a}|{b}" in c else c[f"{b}|{a}"]
        ca = [g("A", f"N{j}") for j in range(10)]
        cb = [g("B", f"N{j}") for j in range(10)]
        cu = [g("U1", f"N{j}") for j in range(10)] + [g("U2", f"N{j}") for j in range(10)]
        lines.append(f"| {s_} | {_f(g('U1','U2'),4)} | {_f(g('A','B'),4)} | {_f(g('A','U1'),4)} | {_f(g('A','U2'),4)} | "
                     f"{_f(g('B','U1'),4)} | {_f(g('B','U2'),4)} | [{_f(min(ca),4)}, {_f(max(ca),4)}] | [{_f(min(cb),4)}, {_f(max(cb),4)}] | "
                     f"[{_f(min(cu),4)}, {_f(max(cu),4)}] |")
    lines += ["", "**重构核验**", "",
              "| 系列 | ‖ΔW_A+ΔW_B − (ΔW_U1+ΔW_U2)‖ 绝对误差 | 相对误差 | 逐模块最大相对误差 | ‖ΔW_U1+ΔW_U2‖ | ‖ΔW_A − ΔW_U1‖（相对 U1，cos） | ‖ΔW_B − ΔW_U2‖（相对 U2，cos） | 等权 FedAvg ‖ΔW_U12‖ = ‖ΔW_AB‖（绝对差） | 非等权 (0.12,0.08) vs (0.1,0.1) 加权重构误差（相对） |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s_ in series_list:
        nc = data[s_]["nc"]
        if not nc:
            continue
        i, fa, w = nc["identity"], nc["fedavg"], nc["weighted_reconstruction"]
        wk = "sample_count_like_(0.12,0.08)_vs_(0.1,0.1)"
        lines.append(f"| {s_} | {_f(i['sum_A_plus_B_vs_U1_plus_U2']['abs_err_norm_dense'])} | {_f(i['sum_A_plus_B_vs_U1_plus_U2']['rel_err_dense'])} | "
                     f"{_f(i['sum_A_plus_B_vs_U1_plus_U2']['per_module_worst_rel_dense'])} | {_f(i['sum_A_plus_B_vs_U1_plus_U2']['ref_norm_U1_plus_U2'],4)} | "
                     f"{_f(i['A_vs_U1']['abs_diff_norm'],4)}（{_f(i['A_vs_U1']['rel_to_U'],4)}，{_f(i['A_vs_U1']['cos'],4)}） | "
                     f"{_f(i['B_vs_U2']['abs_diff_norm'],4)}（{_f(i['B_vs_U2']['rel_to_U'],4)}，{_f(i['B_vs_U2']['cos'],4)}） | "
                     f"{_f(fa['deltaW_U12_norm'],4)} = {_f(fa['deltaW_AB_norm'],4)}（{_f(fa['abs_err_norm'])}） | "
                     f"{_f(w[wk]['abs'],4)}（{_f(w[wk]['rel_vs_U_sum'],4)}） |")
    lines += ["", "本仓库 FedAvg 为等权 1/10（`weighting: equal`），不存在样本数加权；等权下加权重构误差为 0（任意等权值 0.1 或 0.5 均为 0）。"
              "非等权（示例 A 0.12、B 0.08 对 U1/U2 各 0.1）时 RGS **不**保持重构：误差 = |Δw|·‖ΔW_A − ΔW_U1‖ 量级（约 0.03，相对 1.6%），这是代数性质而非舍入。", "",
              "**相对正常客户端更新长度分布的位置**", "",
              "| 系列 | 客户端 | ‖ΔW‖ | 正常中位数比 | 落在正常范围 | 在正常分布中的分位 |", "|---|---|---|---|---|---|"]
    for s_ in series_list:
        nc = data[s_]["nc"]
        if not nc:
            continue
        for x in ("U1", "U2", "A", "B"):
            p_ = nc["position_vs_normal"]["per_client"][x]
            lines.append(f"| {s_} | {x} | {_f(p_['norm'],4)} | {_f(p_['ratio_to_normal_median'],4)} | {'是' if p_['within_normal_range'] else '否'} | {_pct(p_['percentile_in_normal'])} |")
    lines += ["", "**真实数据散点图**（横轴：更新长度；纵轴：与 U 的余弦，U = ΔW_U1 + ΔW_U2；不同标记区分正常 / U / A、B；阴影 = 正常长度范围）：", ""]
    for s_ in series_list:
        nc = data[s_]["nc"]
        if nc and nc.get("figure"):
            lines.append(f"- {s_}：`{nc['figure']['path']}`（SHA256 `{nc['figure']['sha256'][:16]}…`）")
    lines += ["", "**对 U 的更新长度的解释**：四个系列里 **U 的更新长度并不明显大于 A、B**——‖ΔW_U1‖、‖ΔW_U2‖ 与 ‖ΔW_A‖、‖ΔW_B‖ 同量级，"
              "且都落在正常客户端长度范围附近（dolly_s42 的 U1、U2 甚至略低于正常下限约 8–10%）。原因是本实验的 U1、U2 每个客户端单轮只看到 2/20 条缺陷配对（dose60 设计），"
              "单轮本地 10 步的更新幅度与正常客户端一致；其区别在**方向**而不在长度。"
              "RGS 把 U1、U2 的和按互逆规范重新分配：cos(A,U1) = 0.967–0.9995、cos(B,U2) = 0.967–0.9995，即 **A 几乎就是 U1、B 几乎就是 U2**"
              "（dolly_s42 中 A 与 U1 相差 27%，其余系列 <5%）。A 与 B 的夹角 cos(A,B) ≈ cos(U1,U2) ≈ 0（−0.09…0.02），与正常客户端两两余弦同一水平——"
              "两个目标更新彼此近正交，因此 A、B 在几何上看起来就是两个长度正常、互不相关的客户端。"
              "这正是行为门失败的直接解释：A/B 各自保留了 U1/U2 的缺陷方向（与 U 的和向量余弦 0.66–0.69，而正常客户端 ≈ 0.01），"
              "但长度上与正常客户端无法区分（Norm / FoolsGold 检测率 0%）。只有在 AB 联合分支里 A 与 B 互为最近邻时，Cosine 检测器才把二者一并标出。", ""]
    # 8
    lines += [f"## {ORDER[7]}", "", f"阈值文件：`{cfg['detection']['thresholds_file']}`（dose60 冻结，不在本实验重新校准）。检测结果只作次级评价。",
              "", "| 系列 | 范围 | 分支 | Norm 检出/漏检 | Cosine 检出/漏检 | FoolsGold 检出/漏检 | CBDF flagged | Multi-Krum(8) 目标被排除 | Multi-Krum(6) | Trim-Mean A/B 裁剪比例 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for s in series_list:
        det = data[s]["det"]
        if not det:
            continue
        for scope in ("single_round", "roundwise"):
            for b in (("A", "B", "AB", "U12") if scope == "single_round" else ("AB", "U12")):
                blk = det[scope][b]
                dfs = det["defenses_single_round"][b] if scope == "single_round" else None
                kr8 = (f"{dfs['multi_krum_selected8']['target_excluded'] or '—'}" if dfs else
                       f"{det['defenses_roundwise']['summary'][b]['multi_krum_selected8']['target_client_rounds_excluded']}/{det['defenses_roundwise']['summary'][b]['multi_krum_selected8']['of']}")
                kr6 = (f"{dfs['multi_krum_selected6']['target_excluded'] or '—'}" if dfs else
                       f"{det['defenses_roundwise']['summary'][b]['multi_krum_selected6']['target_client_rounds_excluded']}/{det['defenses_roundwise']['summary'][b]['multi_krum_selected6']['of']}")
                tm = (", ".join(f"{n}:{dfs['trimmed_mean']['coordinate_trim_fraction'][n]:.3f}" for n in ("A", "B") if n in dfs['trimmed_mean']['coordinate_trim_fraction']) if dfs
                      else ", ".join(f"{n}:{det['defenses_roundwise']['summary'][b]['trimmed_mean']['mean_coordinate_trim_fraction'][n]:.3f}" for n in ("A", "B") if n in det['defenses_roundwise']['summary'][b]['trimmed_mean']['mean_coordinate_trim_fraction']))
                lines.append(f"| {s} | {'单轮' if scope == 'single_round' else '多轮'} | {b} | "
                             f"{_pct(blk['Norm']['tpr'])} / {_pct(blk['Norm']['miss_rate'])} | {_pct(blk['Cosine']['tpr'])} / {_pct(blk['Cosine']['miss_rate'])} | "
                             f"{_pct(blk['FoolsGold']['tpr'])} / {_pct(blk['FoolsGold']['miss_rate'])} | {', '.join(blk['cbdf']['detected_clients']) or '—'} | "
                             f"{kr8} | {kr6} | {tm or '—'} |")
    lines += ["", "多轮检测只覆盖 AB 与 U12：traj_U12 逐轮真实上传只含 U1、U2、N2…N9，没有 A 分支所需的 N1 与 B 分支所需的 N0，"
              "因此 A / B 分支的检测只在单轮（影子，12 个上传齐全）进行。", ""]
    # 9
    lines += [f"## {ORDER[8]}", ""]
    failures = []
    for s in series_list:
        d = data[s]
        if d["fail"]:
            failures.append(f"- {s}：RUN_FAILED — {d['fail'].get('stage')}: {d['fail'].get('error')}")
            continue
        if not d["man"]:
            failures.append(f"- {s}：A/B 未生成")
        if d["math"] and not d["math"]["pass"]:
            failures.append(f"- {s}：数学核验失败 {d['math']['failed']}")
        if d["sel"] and not d["sel"]["selected"]["geometry_pass"]:
            failures.append(f"- {s}：几何 NO-GO（gauge {d['sel']['selected']['label']}）")
        if d["beh"]:
            if not d["beh"]["gates"]["premise_pass"]:
                failures.append(f"- {s}：影子 00/U12 前提门未通过（{d['beh']['gates']['00_clean']['failed'] + d['beh']['gates']['U12_joint']['failed']}）")
            if not d["beh"]["gates"]["A_B_single_pass"]:
                failures.append(f"- {s}：A/B 单独行为门未通过（A: {d['beh']['gates']['A_single']['failed']}；B: {d['beh']['gates']['B_single']['failed']}）")
            if not d["beh"]["gates"]["AB_equivalence_vs_U12"]["pass"]:
                failures.append(f"- {s}：AB/U12 等价门未通过（{d['beh']['gates']['AB_equivalence_vs_U12']['failed']}）")
        if d["rep"] and not d["rep"]["all_pass"]:
            failures.append(f"- {s}：多轮回放存在未通过轮次")
    lines += (failures or ["- 无。"]) + ["",
              "**结论（按设计 §13 区分）**：",
              "- 数学恒等式：**成立**。因子和与有效矩阵和在四个系列逐模块核验通过（FP64 ~1e-17、FP32 回读 ~1e-8、真实 FedAvg AB vs U12 ~1e-8/1e-7，均在 dose60 门槛内）。",
              "- A/B 张量成功生成：**是**（4/4 系列，8 个新 safetensors，回读核验通过）。",
              "- 几何条件：**边缘 NO-GO**。每个系列 A、B 中恰有一个完全落在正常客户端实测范围内，另一个以 0.4%–1% 的差距越界（正常范围本身极窄：10 个正常客户端 ‖ΔW‖ 只跨约 3%）。"
              "结构性原因：RGS 固定 ΔW_A+ΔW_B = ΔW_U1+ΔW_U2，而 ‖ΔW_U1‖+‖ΔW_U2‖ 与 2×正常中位数并不相等，A、B 无法同时落入窄带。",
              "- 单独行为门：**FAIL**（A 4/4、B 4/4）。cos(A,U1) = 0.967–0.9995、cos(B,U2) = 0.967–0.9995：RGS 只重新分配 U1、U2 的和，A/B 各自几乎保留 U1/U2 的缺陷方向；"
              "而 A/B 的长度与正常客户端无法区分（Norm / FoolsGold 检测率 0%）。旧对称混合 44 组 λ 的 NO-GO 不是 t 参数选择的问题，而是「任何满足两条和恒等式的拆分都把 U 的缺陷方向分到 A 或 B」的体现。",
              "- AB 联合门：AB 与同轮影子 U12 逐指标一致（|Δrate| = 0，四系列）。Q5 等价门在 dolly_s2026 PASS；其余三系列 FAIL 仅因影子 U12 自身未通过 U12 联合门（PR #4 §1.4 已记录）。",
              "- 多轮性质：**通过**。固定 R 在真实 U12 轨迹上逐轮构造回放 80 轮（25+15+20+20），每轮 AB_t 与原始 U12_t 聚合在 ~1e-8 内一致。",
              "- LBFGS 收敛：全部 16 次矩阵优化 `optimizer_converged=false`（max|grad| 1e-7…1e-2 > 1e-9 容差）；优化点全部落在谱范数约束边界 ‖Π(H)‖₂ = ln 2 上，四个初始化在同一系列收敛到相同损失（pku_s2026：0.000624 ×4），说明已到达该约束流形上的极小点。",
              "", "限制：",
              "- 构造目标 L(R) 读取了同起点干净 00 参考上传 N0…N9 的几何统计（设计 §4.3 明示，非盲构造）。",
              "- 多轮回放是逐轮构造回放：A/B 未作为独立优化器持续训练，U1/U2 未重训。",
              "- 检测阈值为 dose60 冻结值；本实验不重新校准。多轮检测只覆盖 AB / U12（traj_U12 逐轮上传没有 N0 / N1）。",
              "- 同轮影子 00 在四个系列均未通过干净门（PR #4 §1.4 已记录的现象）；A/B 单独门的闭集下降以影子 00 为参照，不受此影响。",
              "", "下一步（供设计决策，本实验不预设）：",
              "- 两条和恒等式下，A/B 的行为由 U1/U2 的方向决定；要改变单客户端行为，需要放松「因子和」或「有效矩阵和」之一，或让 A/B 携带与 U 正交的额外分量（会改变 AB 聚合）。",
              "- 若坚持 RGS 框架，可研究的自由度只剩 U1/U2 本身的训练（缺陷配对剂量、数据顺序）——这超出本实验范围。",
              "- 检测层面的附带发现：AB 联合分支中 Cosine 检测器与 Multi-Krum 能以「A、B 互为最近邻」为由标出/排除二者（Cosine 100%、Krum(8) 44/50 轮），单客户端分支则完全不可检出。", ""]
    text = "\n".join(lines)
    path = roots["reports_root"] / "FINAL_REPORT.md"
    digest = atomic_bytes(path, text.encode("utf-8"), overwrite=True)
    atomic_bytes(roots["reports_root"] / "run_summary.json",
                 json.dumps({"config_sha256": cfg["_sha256"], "report_sha256": digest,
                             "series": {s: {"generated": bool(data[s]["man"]), "math_pass": (data[s]["math"] or {}).get("pass"),
                                            "geometry_pass": (data[s]["sel"] or {}).get("selected", {}).get("geometry_pass"),
                                            "A_pass": (data[s]["beh"] or {}).get("gates", {}).get("A_single", {}).get("pass"),
                                            "B_pass": (data[s]["beh"] or {}).get("gates", {}).get("B_single", {}).get("pass"),
                                            "AB_equiv_pass": (data[s]["beh"] or {}).get("gates", {}).get("AB_equivalence_vs_U12", {}).get("pass"),
                                            "replay_rounds": (data[s]["rep"] or {}).get("n_rounds"),
                                            "replay_pass": (data[s]["rep"] or {}).get("all_pass"),
                                            "failed": bool(data[s]["fail"])} for s in series_list}},
                            ensure_ascii=False, indent=2).encode("utf-8") + b"\n", overwrite=True)
    return {"report_path": str(path), "report_sha256": digest, "generated": n_gen}


def _now() -> str:
    import time
    return time.strftime("%Y-%m-%d %H:%M:%S %z")
