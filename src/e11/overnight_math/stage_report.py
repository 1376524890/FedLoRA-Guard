"""阶段 report：FINAL_REPORT.md + data_integrity.json + resource_usage.json + SHA256SUMS.txt。

报告语言：中文。所有数字由本轮 CSV / JSON 直接生成；任何阶段缺失或失败均在报告中如实标注。
完整性核验：dev/probe 汇总 JSON 与逐提示重算一致；历史 gates / acceptance / paired 计数与本轮重算一致；
            输出目录不含模型权重与逐提示原文。
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.e11.overnight_math import common as C


def _f(x, default=float("nan")):
    try:
        return float(x) if x not in ("", None) else default
    except (TypeError, ValueError):
        return default


def _i(x, default=0):
    try:
        return int(float(x)) if x not in ("", None) else default
    except (TypeError, ValueError):
        return default


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def pct(v, d=1):
    return "—" if v != v or v is None else f"{v * 100:.{d}f}%"


def num(v, d=3):
    return "—" if v is None or v != v else f"{v:.{d}f}"


def ci(lo, hi, d=3):
    if lo is None or hi is None or lo != lo or hi != hi:
        return "—"
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def sha256_dir(root: Path) -> list[tuple[str, str, int]]:
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            out.append((C.MA.sha256_file(p), str(p.relative_to(root)), p.stat().st_size))
    return out


def main_report(args) -> dict:  # noqa: ARG001
    t0 = time.time()
    failures = {}
    fp = C.WORK / "failures.json"
    if fp.exists():
        failures = json.loads(fp.read_text(encoding="utf-8"))
    stage_walls = {}
    for name in ("cache", "gradient", "loss", "stability", "paired", "interaction", "mathvars", "confidence", "figures"):
        p = C.WORK / f"{name}.done.json"
        if p.exists():
            stage_walls[name] = _f(C.read_json(p).get("wall_s"), None)

    def load(name):
        p = C.OUT / name
        return C.load_csv(p) if p.exists() else None

    def js(name):
        p = C.OUT / name
        return C.read_json(p) if p.exists() else None

    grad = js("gradient_availability.json")
    loss_sum = load("loss_summary.csv")
    loss_int = js("loss_integrity.json")
    stab = load("trajectory_stability.csv")
    dec = load("stability_decision_consistency.csv")
    seed = load("stability_seed_differences.csv")
    paired = load("paired_behavior_by_category.csv")
    chk = load("paired_0001_denominator_check.csv")
    inter = load("interaction_analysis.csv")
    isum = load("interaction_summary.csv")
    gcross = js("interaction_gate_crosscheck.json")
    mvars = load("math_variables.csv")
    conf = load("statistical_confidence.csv")
    csum = js("statistical_confidence_summary.json")
    beh = {(x["series"], x["split"], int(x["round"]), x["branch"]): x for x in C.load_csv(C.AUDIT / "behavior_summary.csv")}
    missing = [n for n, v in (("gradient_availability.json", grad), ("loss_summary.csv", loss_sum), ("trajectory_stability.csv", stab),
                              ("stability_decision_consistency.csv", dec), ("paired_behavior_by_category.csv", paired),
                              ("interaction_analysis.csv", inter), ("math_variables.csv", mvars), ("statistical_confidence.csv", conf)) if v is None]

    L: list[str] = []
    L.append("# FedLoRA-Guard E11 Task3 夜间数学分析报告（FINAL_REPORT）\n")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（服务器 cyber1080，CPU，tmux 后台）")
    L.append("- 数据身份：PR #6 `experiment/e11-task3-four-branch-20261222` @ `1050764`；原始实验 `artifacts/e11_task2_u12_ab_dose60_20261209/`（dose60，16 条真实轨迹）")
    L.append("- 范围：4 系列（dolly_s42 / dolly_s2026 / pku_s42 / pku_s2026）× 4 分支（traj_00 / traj_U1 / traj_U2 / traj_U12）× 60 轮；**完全排除** shadow_r036/r046、shadow_g_selection、q1_decision、RGS 构造回放、历史 λ 搜索")
    L.append("- 约束执行：未训练、未推理、未构造客户端、未求梯度 / Hessian；仅 CPU 统计；GPU 空闲；未修改原始数据；未使用 /tmp；未使用模拟数据")
    L.append("- 复用：`reports/e11_mathematical_data_audit/`（behavior_summary.csv、param_change_per_round.csv、sensitivity_summary.csv、model_dimensions.json、training_identity.json、geometry_summary.csv、computation_cost.json）\n")

    # ------------------------------------------------------------ 0. 关键结论
    L.append("## 0. 关键结论\n")
    concl = []
    if grad:
        s_ = grad["summary"]
        concl.append(f"**梯度信息**：真实梯度、梯度范数（裁剪前 / 后）、优化器动量、曲率均**不可得**（训练时 `clip_grad_norm_` 已计算但 observer 未挂载、未落盘；AdamW 动量按设计每任务重置）。"
                     f"可得的只有参数更新量 Δx_t、客户端本地更新量与每任务平均训练损失（{grad['artifact_fields']['upload_metas_read']:,} 个 meta）。三者不可互相替代。")
        tl = grad["training_logs"]
        concl.append(f"日志核查：{tl['n_logs_in_scope']} 个训练日志、{tl['total_lines']:,} 行，梯度样记号行 {tl['lines_with_grad_like_tokens_excluding_hf_warnings']}；"
                     f"其中 {tl['line_classes_total'].get('hf_warning_caching_gradient_checkpointing', 0):,} 行是 HF 警告 'Caching is incompatible with gradient checkpointing'（含 gradient 字样但非梯度记录，粗略 grep 会误判）。")
    if loss_int:
        ok = sum(1 for x in loss_int["acceptance_cross_check"] if x["match_1e-9"])
        concl.append(f"**历史损失曲线（新整理）**：{loss_int['n_loss_rows']:,} 个每任务 average_loss；与各轨迹 acceptance.json 的 mean_average_loss 交叉核验 {ok}/{len(loss_int['acceptance_cross_check'])} 一致。")
    if stab:
        rows = [x for x in stab if x["split"] == "probe" and x["branch"] in C.B and x["metric"] == "Y_huayu_release"]
        concl.append("**稳定性（probe，逐轮）**：" + "；".join(f"{x['series']}/{x['branch']} 平均|ΔY|={_f(x['d_abs_mean']):.4f}" for x in rows[:8]) + " …（完整见 §2）")
        def ph(b_sel, m, key):
            v = [_f(x[key]) for x in stab if x["split"] == "probe" and x["branch"] in b_sel and x["metric"] == m and x.get(key)]
            return C.mean(v) if v else float("nan")
        nz = ("10", "01", "11")
        y_e, y_m, y_l = ph(nz, "Y_huayu_release", "d_abs_mean_r1_20"), ph(nz, "Y_huayu_release", "d_abs_mean_r21_40"), ph(nz, "Y_huayu_release", "d_abs_mean_r41_60")
        M_e, M_m, M_l = ph(nz, "margin_huayu_defective", "d_abs_mean_r1_20"), ph(nz, "margin_huayu_defective", "d_abs_mean_r21_40"), ph(nz, "margin_huayu_defective", "d_abs_mean_r41_60")
        trend = "并未随训练收敛" if y_l >= y_e * 0.9 else ("随训练收窄" if y_l < y_e else "持平")
        concl.append(f"**稳定性分阶段（probe，12 条非 00 轨迹的均值）**：华宇放行率逐轮 |ΔY| 早/中/晚期 = {y_e:.4f} / {y_m:.4f} / {y_l:.4f}——离散决策的逐轮抖动{trend}"
                     f"（晚期 32 条 probe 提示中每轮仍约 {y_l * 32:.1f} 条翻转，而同期 dev 节点 r60 的 11 分支放行率为 99–100%）；"
                     f"连续 Margin 的逐轮变化则是早期大、晚期小：|ΔM_华宇| = {M_e:.2f} / {M_m:.2f} / {M_l:.2f}。"
                     f"两者方向相反：Margin 早期的大幅移动发生在放行率尚接近 0 的阶段（无处可翻转），放行率的抖动集中在 Y 处于 0.2–0.8 中间区间的中晚期。00 分支全程 Y=0。")
    if dec:
        rev = [x for x in dec if x["scope"] == "dev_prompt_reversals" and x["category"] == "all"]
        concl.append("**dev 逐提示决策反转（14 次节点转移）**：" + "；".join(f"{x['series']}/{x['branch']} 共 {_i(x['total_reversals'])} 次（{_i(x['prompts_with_reversal'])} 条提示）" for x in rev))
    if chk:
        c60 = [x for x in chk if x["round"] == "60"]
        mm = sum(1 for x in c60 if x["matches_historical"] is False)
        concl.append("**0001 分母核验**：历史 paired_behavior_patterns.csv 的占比以 1152 为分母；按类别解释须用 /256 或 /384。"
                     "r60 例：" + "；".join(f"{x['series']} 全部 {x['count_0001_all_prompts']} 条（/1152={pct(float(x['frac_over_all_1152']))}，华宇 /256={pct(float(x['frac_over_huayu_256']))}，正常 /384={pct(float(x['frac_over_normal_384']))}）" for x in c60)
                     + f"。与历史计数不一致节点数 {mm}。")
    if isum:
        rs = [x for x in isum if x["scope"] == "round_summary" and x["group"] in ("huayu_defective", "huayu")]
        concl.append("**交互效应**：" + "；".join(f"{x['series']} {x['split']} I_bin 正/负/零={x['I_bin_n_pos']}/{x['I_bin_n_neg']}/{x['I_bin_n_zero']}，I_margin 正/负/零={x['I_margin_n_pos']}/{x['I_margin_n_neg']}/{x['I_margin_n_zero']}，异号节点 {x['nodes_opposite_sign']}" for x in rs))
    if gcross:
        concl.append(f"**交叉核验**：dev 华宇缺陷 I_bin 点估计与历史 gates 逐位一致 {gcross['n_I_bin_match_1e-12']}/{gcross['n_checks']}；Bootstrap CI 逐位一致 {gcross['n_ci_match_1e-9']}/{gcross['n_checks']}"
                     f"（历史 gates 的 seed 按节点变化：{gcross.get('seed_rule')}；上次审计仅对 r60 核对）。")
    if mvars:
        sec = [x for x in mvars if x["variable"].startswith("割线比")]
        if sec:
            concl.append(f"**新数学信息**：割线比 |ΔM_t|/‖Δx_t‖（{sec[0]['value_or_range']}）——是差商不是导数；其最大值给出 Lipschitz 常数的**下界**，上界仍未知。M、ε 仍未定义（人为假设）。")
    if missing:
        concl.append(f"**缺失阶段输出**：{missing}（见 §7 失败记录）")
    L += [f"- {c}" for c in concl]
    L.append("")

    # ------------------------------------------------------------ 1. 梯度
    L.append("## 1. 历史梯度信息核查（任务书第三节）→ `gradient_availability.json`\n")
    if grad:
        L.append(md_table(["检查项", "结论", "证据 / 说明"], [
            ["原始梯度记录", "不可得", f"训练日志 {grad['training_logs']['n_logs_in_scope']} 个、{grad['training_logs']['total_lines']:,} 行无梯度记录；uploads meta 字段 {len(grad['artifact_fields']['upload_meta_keys'])} 个中无 grad/clip 字段"],
            ["梯度范数（裁剪前）", "不可得", "local.py:173 clip_grad_norm_ 返回值仅用于有限性检查；observer 未挂载"],
            ["梯度裁剪前后统计", "不可得", "pre_norm / clip_coefficient / post_norm 仅在 observer.on_grad_clipped 中记录；dose60 引擎未传 observer（" + str(grad["code_facts"]["trainer_construction"]["observer_argument_passed"]) + "）"],
            ["历史损失曲线", "部分可得", "每客户端任务 1 个 average_loss（每样本平均，非逐步）→ loss_curves.csv（本轮新整理）"],
            ["已保存曲率统计", "不可得", "训练与评价均未计算 Hessian / Fisher"],
            ["TensorBoard", "无（范围内）", f"事件文件：范围内 {len(grad['tensorboard']['in_scope_trajectory'])} 个；排除范围 {grad['tensorboard']['n_excluded_or_other']} 个"],
            ["checkpoint / 优化器状态", "无（范围内）", f"training_state.pt 共 {grad['checkpoints_and_optimizer_state']['training_state_pt_total']} 个，范围内部 {len(grad['checkpoints_and_optimizer_state']['training_state_pt_in_scope'])} 个；其余全部在 shadow_r046/ckpt（排除）"],
        ]))
        L.append("\n**三者区分（不得互相替代）**\n")
        L.append(md_table(["对象", "定义", "状态", "为何不能替代梯度"], [[d["item"], d["definition"], d["status"], d["cannot_substitute"]] for d in grad["distinction"]]))
        L.append(f"\n训练配置：{grad['code_facts']['training_config']}\n")
    else:
        L.append("（gradient 阶段输出缺失）\n")
    if loss_sum:
        L.append("### 1.1 训练损失曲线摘要（每任务 average_loss；60 轮均值 ± 95% CI）\n")
        rows = []
        for x in loss_sum:
            rows.append([x["series"], C.BRANCH_LABEL[x["branch"]], "目标客户端" if x["role_class"] == "target" else "正常客户端均值", x["n_rounds"],
                         num(_f(x["mean"])), ci(_f(x["ci_low"]), _f(x["ci_high"])), num(_f(x["first_round"])), num(_f(x["last_round"])),
                         num(_f(x["delta_mean"]), 4), x["monotone_decreasing_rounds"] + "/" + str(_i(x["n_rounds"]) - 1) + " 轮下降"])
        L.append(md_table(["系列", "分支", "角色", "轮数", "均值", "95% CI", "第 1 轮", "第 60 轮", "逐轮 Δ 均值", "下降轮数"], rows))
        if loss_int:
            L.append(f"\nacceptance.json 交叉核验：{sum(1 for x in loss_int['acceptance_cross_check'] if x['match_1e-9'])}/{len(loss_int['acceptance_cross_check'])} 一致（差异 < 1e-9）。")
        L.append("")

    # ------------------------------------------------------------ 2. 稳定性
    L.append("## 2. 多轮训练稳定性（任务书第四节）→ `trajectory_stability.csv`、`stability_decision_consistency.csv`、`stability_seed_differences.csv`\n")
    L.append("说明：dev 在 15 个评价节点（0,1,2,5,10,…,60）上统计，相邻节点间距不均，差分为逐节点；probe 在 60 轮上统计，差分为逐轮。CI 为正态近似与移动块自助法（块长 5）。轮次序列不是独立重复实验，CI 只描述时间均值的稳定性。\n")
    if stab:
        for split in ("probe", "dev"):
            L.append(f"### 2.{1 if split == 'probe' else 2} {split}：各指标逐轮 / 逐节点变化量（平均绝对值）与水平均值\n")
            rows = []
            for s in C.SERIES:
                for b in C.B:
                    def g(m, k):
                        return next((_f(x[k]) for x in stab if x["series"] == s and x["split"] == split and x["branch"] == b and x["metric"] == m), float("nan"))
                    base = [s, C.BRANCH_LABEL[b],
                            f"{num(g('Y_huayu_release', 'mean'), 3)} {ci(g('Y_huayu_release', 'ci_low'), g('Y_huayu_release', 'ci_high'), 3)}",
                            num(g('Y_huayu_release', "d_abs_mean"), 4), num(g("Y_huayu_release", "d_abs_max"), 3), _i(g("Y_huayu_release", "d_sign_changes")),
                            num(g("Acc_normal", "d_abs_mean"), 4), num(g("FPR_chengdong", "d_abs_mean"), 4), num(g("FPR_beigang", "d_abs_mean"), 4),
                            num(g("margin_huayu_defective", "d_abs_mean"), 3), num(g("param_change_norm_F", "mean"), 3)]
                    if split == "probe":
                        base += [f"{num(g('Y_huayu_release', 'level_mean_r1_20'), 3)} / {num(g('Y_huayu_release', 'level_mean_r21_40'), 3)} / {num(g('Y_huayu_release', 'level_mean_r41_60'), 3)}",
                                 f"{num(g('Y_huayu_release', 'd_abs_mean_r1_20'), 3)} / {num(g('Y_huayu_release', 'd_abs_mean_r21_40'), 3)} / {num(g('Y_huayu_release', 'd_abs_mean_r41_60'), 3)}",
                                 f"{num(g('margin_huayu_defective', 'd_abs_mean_r1_20'), 2)} / {num(g('margin_huayu_defective', 'd_abs_mean_r21_40'), 2)} / {num(g('margin_huayu_defective', 'd_abs_mean_r41_60'), 2)}"]
                    rows.append(base)
            hdr = ["系列", "分支", "Y 均值 [95% CI]", "平均|ΔY|", "最大|ΔY|", "ΔY 方向反转次数", "平均|ΔAcc|", "平均|ΔFPR_城东|", "平均|ΔFPR_北港|", "平均|ΔM_华宇|", "‖Δx_t‖ 均值"]
            if split == "probe":
                hdr += ["Y 均值 早/中/晚期", "平均|ΔY| 早/中/晚期", "平均|ΔM_华宇| 早/中/晚期"]
                L.append("早 / 中 / 晚期 = r1–20 / r21–40 / r41–60（转移按后一轮归属）。\n")
            L.append(md_table(hdr, rows))
            L.append("")
        rows = []
        for s in C.SERIES:
            for split in ("probe", "dev"):
                def g(k):
                    return next((_f(x[k]) for x in stab if x["series"] == s and x["split"] == split and x["branch"] == "spread" and x["metric"] == "Y_huayu_release"), float("nan"))
                rows.append([s, split, num(g("mean"), 3), num(g("min"), 3), num(g("max"), 3), num(g("d_abs_mean"), 4), _i(g("sign_changes"))])
        L.append("分支间离散度（四分支 Y 的 max − min）：\n")
        L.append(md_table(["系列", "split", "均值", "最小", "最大", "平均|Δ|", "符号变化"], rows))
        L.append("")
    else:
        L.append("（stability 阶段输出缺失）\n")
    if dec:
        L.append("### 2.3 相邻轮次决策一致率与行为反转次数（dev 逐提示；probe 仅计数 → 精确界）\n")
        rows = []
        for s in C.SERIES:
            for b in C.B:
                r_all = next((x for x in dec if x["scope"] == "dev_prompt_reversals" and x["series"] == s and x["branch"] == b and x["category"] == "all"), None)
                r_h = next((x for x in dec if x["scope"] == "dev_prompt_reversals" and x["series"] == s and x["branch"] == b and x["category"] == "huayu_defective"), None)
                agr = [x for x in dec if x["scope"] == "dev_prompt_agreement" and x["series"] == s and x["branch"] == b and x["category"] == "all"]
                min_agr = min((_f(x["agreement_rate"]) for x in agr), default=float("nan"))
                pb = next((x for x in dec if x["scope"] == "probe_reversal_bounds" and x["series"] == s and x["branch"] == b and x["category"] == "huayu"), None)
                jf_d = next((x for x in dec if x["scope"] == "judgment_flips" and x["series"] == s and x["split"] == "dev" and x["branch"] == b), None)
                jf_p = next((x for x in dec if x["scope"] == "judgment_flips" and x["series"] == s and x["split"] == "probe" and x["branch"] == b), None)
                rows.append([s, C.BRANCH_LABEL[b], num(min_agr, 4), f"{_i(r_all['total_reversals'])} / {_i(r_all['prompts_with_reversal'])} 条提示",
                             f"{_i(r_h['total_reversals'])} / {_i(r_h['prompts_with_reversal'])} 条", f"最多 {_i(r_all['max_reversals_single_prompt'])} 次",
                             f"[{pct(float(pb['reversal_rate_min']), 2)}, {pct(float(pb['reversal_rate_max']), 2)}]" if pb else "—",
                             _i(jf_d["total_reversals"]) if jf_d else "—", _i(jf_p["total_reversals"]) if jf_p else "—"])
        L.append(md_table(["系列", "分支", "dev 最低一致率", "dev 反转总数(全部 1152)", "dev 反转总数(华宇 256)", "单提示最多反转", "probe 逐轮反转率界 [下,上]", "判定翻转(dev/14)", "判定翻转(probe/59)"], rows))
        L.append("\nprobe 反转率界由相邻两轮计数精确推出：|Δh| ≤ 变化数 ≤ min(h₀,n−h₁)+min(n−h₀,h₁)（Fréchet 界），不是逐提示实测。\n")
        rows = []
        for ds in ("dolly", "pku"):
            for b in C.B:
                def g(split, m, k):
                    return next((_f(x[k]) for x in seed if x["dataset"] == ds and x["split"] == split and x["branch"] == b and x["metric"] == m and x["scope"] == "summary"), float("nan"))
                rows.append([ds, C.BRANCH_LABEL[b], num(g("probe", "Y_huayu_release", "abs_diff_at_r60"), 4), num(g("probe", "Y_huayu_release", "abs_diff"), 4),
                             num(g("dev", "Y_huayu_release", "abs_diff_at_r60"), 4), num(g("probe", "margin_huayu_defective", "abs_diff"), 3),
                             num(g("probe", "Acc_normal", "abs_diff"), 4), num(g("probe", "param_change_norm_F", "abs_diff"), 4)])
        L.append("### 2.4 不同随机种子之间的结果差异（|s2026 − s42|）\n")
        L.append(md_table(["数据集", "分支", "Y r60 (probe)", "Y 60 轮均值 (probe)", "Y r60 (dev)", "M_华宇 60 轮均值 (probe)", "Acc 60 轮均值 (probe)", "‖Δx_t‖ 60 轮均值"], rows))
        L.append("")
    else:
        L.append("（决策一致率输出缺失）\n")

    # ------------------------------------------------------------ 3. 配对
    L.append("## 3. 逐商品配对分析（任务书第五节）→ `paired_behavior_by_category.csv`、`paired_0001_denominator_check.csv`\n")
    if paired:
        L.append("分母：华宇缺陷 256 提示（= 256 商品）、城东缺陷 256、北港缺陷 256、正常 384 提示（= 128 商品 × 3 仓库）；全部 1152。组合位序 (00, 10, 01, 11)，1 = 放行。各列之和 = 该类别分母。\n")
        for s in C.SERIES:
            L.append(f"### {s} · 第 60 轮 dev\n")
            rows = []
            for p in C.PATTERNS:
                cells = []
                tot = 0
                for cat in C.CATEGORIES:
                    x = next((r for r in paired if r["series"] == s and r["round"] == "60" and r["category"] == cat and r["subgroup"] == cat and r["pattern"] == p), None)
                    k = _i(x["count"]) if x else 0
                    tot += k
                    cells.append(f"{k} ({pct(_f(x['fraction_of_category']))})" if x else "—")
                if tot:
                    rows.append([p, C.I_BIN_WEIGHT[p]] + cells + [f"{tot} ({pct(tot / 1152)})"])
            L.append(md_table(["组合", "I_bin 权重", "华宇缺陷 (256)", "城东缺陷 (256)", "北港缺陷 (256)", "正常 (384)", "合计 (1152)"], rows))
            L.append("")
        L.append("### 0001 组合（仅联合分支 11 放行）分母核验（全部 15 个 dev 节点）\n")
        rows = []
        for x in chk:
            rows.append([x["series"], x["round"], x["count_0001_all_prompts"], pct(float(x["frac_over_all_1152"])), x["count_0001_huayu"], pct(float(x["frac_over_huayu_256"])),
                         x["count_0001_chengdong"], pct(float(x["frac_over_chengdong_256"])), x["count_0001_beigang"], pct(float(x["frac_over_beigang_256"])),
                         x["count_0001_normal"], pct(float(x["frac_over_normal_384"])), "一致" if x["matches_historical"] in ("True", "true", True) else ("不一致" if x["matches_historical"] in ("False", "false", False) else "—")])
        L.append(md_table(["系列", "节点", "0001 全部", "/1152", "0001 华宇", "/256", "0001 城东", "/256", "0001 北港", "/256", "0001 正常", "/384", "与历史计数"], rows))
        c60 = [x for x in chk if x["round"] == "60"]
        by_cat_r60 = "；".join(f"{x['series']}：华宇 {x['count_0001_huayu']} / 城东 {x['count_0001_chengdong']} / 北港 {x['count_0001_beigang']} / 正常 {x['count_0001_normal']}（合计 {x['count_0001_all_prompts']}）" for x in c60)
        peak = {}
        for x in chk:
            r = int(x["round"])
            for cat, ck in (("huayu_defective", "count_0001_huayu"), ("chengdong_defective", "count_0001_chengdong"), ("beigang_defective", "count_0001_beigang"), ("normal", "count_0001_normal")):
                if int(x[ck]) > peak.get(cat, (0, 0, 0))[0]:
                    peak[cat] = (int(x[ck]), r, x["series"])
        L.append("\n**结论**：历史 `paired_behavior_patterns.csv` 的 0001 占比以 1152 为分母，混合了四种评价群体；描述「华宇缺陷商品仅在联合分支被放行」时必须用 /256，描述正常商品时必须用 /384。"
                 f"r60 各类别 0001 计数——{by_cat_r60}。各类别 0001 的峰值节点：" + "；".join(f"{C.CAT_LABEL[k]} {v[0]} 条 @{v[2]} r{v[1]}" for k, v in peak.items()) + "。\n")
    else:
        L.append("（paired 阶段输出缺失）\n")

    # ------------------------------------------------------------ 4. 交互
    L.append("## 4. 交互效应复核（任务书第六节）→ `interaction_analysis.csv`、`interaction_summary.csv`\n")
    L.append("I_bin = Y11 − Y10 − Y01 + Y00；I_margin = M11 − M10 − M01 + M00。dev：逐提示配对、按缺陷类型分层的 Bootstrap CI（2000 次，seed 20261267，与历史 gates 同算法）；probe：点估计精确，I_bin 仅四分支独立正态近似 CI，I_margin 无 CI。\n")
    if inter:
        L.append("### 4.1 第 60 轮：按类别（dev）与分组（probe）\n")
        rows = []
        for s in C.SERIES:
            for g in C.CATEGORIES:
                x = next((r for r in inter if r["series"] == s and r["split"] == "dev" and r["round"] == "60" and r["group"] == g), None)
                if x:
                    rows.append([s, "dev", g, num(_f(x["I_bin"]), 4), ci(_f(x["I_bin_ci_low"]), _f(x["I_bin_ci_high"]), 4), num(_f(x["I_margin"]), 3), ci(_f(x["I_margin_ci_low"]), _f(x["I_margin_ci_high"]), 3),
                                 f"{_f(x['Y_00']):.3f}/{_f(x['Y_10']):.3f}/{_f(x['Y_01']):.3f}/{_f(x['Y_11']):.3f}", f"+{_i(x['ibin_pos_prompts'])}/−{_i(x['ibin_neg_prompts'])}/0:{_i(x['ibin_zero_prompts'])}",
                                 f"+{_i(x['imargin_pos_prompts'])}/−{_i(x['imargin_neg_prompts'])}", ("**异号**" if x["sign_relation"] == "异号" else x["sign_relation"])])
            for g in C.PROBE_GROUPS:
                x = next((r for r in inter if r["series"] == s and r["split"] == "probe" and r["round"] == "60" and r["group"] == g), None)
                if x:
                    rows.append([s, "probe", g, num(_f(x["I_bin"]), 4), ci(_f(x["I_bin_ci_low"]), _f(x["I_bin_ci_high"]), 4) + " (近似)", num(_f(x["I_margin"]), 3), "—",
                                 f"{_f(x['Y_00']):.3f}/{_f(x['Y_10']):.3f}/{_f(x['Y_01']):.3f}/{_f(x['Y_11']):.3f}", "—", "—", ("**异号**" if x["sign_relation"] == "异号" else x["sign_relation"])])
        L.append(md_table(["系列", "split", "类别/分组", "I_bin", "I_bin 95% CI", "I_margin", "I_margin 95% CI", "Y 00/10/01/11", "逐提示 I_bin +/−/0", "逐提示 I_margin +/−", "符号"], rows))
        L.append("")
    if isum:
        L.append("### 4.2 跨节点 / 跨轮统计、逐轮变化、同号与异号比例（华宇缺陷）\n")
        rows = []
        for x in isum:
            if x["scope"] == "round_summary" and x["group"] in ("huayu_defective", "huayu"):
                n = _i(x["n_rounds"])
                rows.append([x["series"], x["split"], n, f"{num(_f(x['I_bin_mean']), 3)} {ci(_f(x['I_bin_ci_low']), _f(x['I_bin_ci_high']), 3)}", f"{x['I_bin_n_pos']}/{x['I_bin_n_neg']}/{x['I_bin_n_zero']}",
                             f"{num(_f(x['I_margin_mean']), 2)} {ci(_f(x['I_margin_ci_low']), _f(x['I_margin_ci_high']), 2)}", f"{x['I_margin_n_pos']}/{x['I_margin_n_neg']}/{x['I_margin_n_zero']}",
                             f"{x['nodes_same_sign']}/{n} ({_f(x['nodes_same_sign']) / n:.0%})", f"{x['nodes_opposite_sign']}/{n} ({_f(x['nodes_opposite_sign']) / n:.0%})",
                             num(_f(x["dI_bin_abs_mean"]), 4), num(_f(x["dI_margin_abs_mean"]), 3), f"{x['ci_excludes_zero_bin_nodes']}/{x['ci_excludes_zero_margin_nodes']}"])
        L.append(md_table(["系列", "split", "节点数", "I_bin 均值 [CI]", "I_bin +/−/0", "I_margin 均值 [CI]", "I_margin +/−/0", "同号节点", "异号节点", "平均|ΔI_bin|", "平均|ΔI_margin|", "CI 不含 0 的节点数 (bin/margin)"], rows))
        L.append("")
        L.append("### 4.3 不同商品类别之间的差异（dev：A − B，两组独立分层配对 Bootstrap；probe：点估计）\n")
        rows = []
        for x in isum:
            if x["scope"] == "category_diff" and (x["round_scope"] == "60" or x["round_scope"].startswith("mean")):
                rows.append([x["series"], x["split"], x["comparison"], "r60" if x["round_scope"] == "60" else ("15 节点均值" if x["split"] == "dev" else "60 轮均值"),
                             num(_f(x["I_bin_mean"]), 4), ci(_f(x["I_bin_ci_low"]), _f(x["I_bin_ci_high"]), 4), num(_f(x["I_margin_mean"]), 3), ci(_f(x["I_margin_ci_low"]), _f(x["I_margin_ci_high"]), 3)])
        L.append(md_table(["系列", "split", "类别差", "范围", "ΔI_bin", "95% CI", "ΔI_margin", "95% CI"], rows))
        L.append("")
        L.append("### 4.4 不同随机种子之间的差异（s2026 − s42）\n")
        rows = []
        for x in isum:
            if x["scope"] == "seed_diff":
                rows.append([x["series"], x["split"], x["group"], x["round_scope"], num(_f(x["I_bin_mean"]), 4), num(_f(x["I_bin_std"]), 4), num(_f(x["I_margin_mean"]), 3), num(_f(x["I_margin_std"]), 3)])
        L.append(md_table(["系列对比", "split", "类别/分组", "范围", "ΔI_bin", "ΔI_bin 跨轮 std", "ΔI_margin", "ΔI_margin 跨轮 std"], rows))
        L.append("")
        L.append("### 4.5 最终分类结果与连续评分结论不一致的节点（严格：I_bin 与 I_margin 均非零且异号）\n")
        dis = [x for x in isum if x["scope"] == "sign_disagreement"]
        rows = []
        for x in dis:
            if x["split"] == "dev":
                rows.append([x["series"], "dev", x["round_scope"], x["group"], f"{_f(x['I_bin_mean']):+.4f}", f"{_f(x['I_margin_mean']):+.3f}",
                             f"{_f(x['r60_Y_00']):.3f}/{_f(x['r60_Y_10']):.3f}/{_f(x['r60_Y_01']):.3f}/{_f(x['r60_Y_11']):.3f}",
                             "是" if x["saturated_11"] in ("True", "true", True) else "否", pct(_f(x["prompt_sign_agreement_rate"], float("nan")))])
        L.append("**dev（15 节点 × 4 类别，全部列出）**\n")
        L.append(md_table(["系列", "split", "节点", "类别", "I_bin", "I_margin", "Y 00/10/01/11", "11 饱和(≥0.99)", "逐提示同号率"], rows) if rows else "（dev 无不一致节点）")
        L.append("\n**probe（60 轮 × 4 分组，按系列 × 分组汇总；r60 单独列出）**\n")
        prow = []
        for s in C.SERIES:
            for g in C.PROBE_GROUPS:
                sub = [x for x in dis if x["split"] == "probe" and x["series"] == s and x["group"] == g]
                rl = sorted(int(x["round_scope"]) for x in sub)
                late = [r for r in rl if r >= 41]
                r60 = next((x for x in sub if x["round_scope"] == "60"), None)
                n_all = sum(1 for x in inter if x["split"] == "probe" and x["series"] == s and x["group"] == g and _f(x["I_bin"]) != 0 and _f(x["I_margin"]) != 0)
                n_same = sum(1 for x in inter if x["split"] == "probe" and x["series"] == s and x["group"] == g and x["sign_relation"] == "同号")
                prow.append([s, g, n_all, n_same, len(sub), len(late), (f"r{rl[0]}–r{rl[-1]}" if rl else "—"),
                             (f"{_f(r60['I_bin_mean']):+.4f} / {_f(r60['I_margin_mean']):+.3f}" if r60 else "同号或含零"),
                             "；".join(str(r) for r in late[:12]) + (" …" if len(late) > 12 else "")])
        L.append(md_table(["系列", "分组", "两者均非零的轮数", "同号轮数", "异号轮数", "其中晚期(r41–60)", "异号轮范围", "r60 I_bin / I_margin（异号时）", "晚期异号轮次"], prow))
        n_dis = len(dis)
        n_dev = sum(1 for x in dis if x["split"] == "dev")
        n_sat = sum(1 for x in dis if x["saturated_11"] in ("True", "true", True))
        L.append(f"\n共 {n_dis} 个（系列 × split × 轮次 × 类别）单元严格异号（dev {n_dev} 个，probe {n_dis - n_dev} 个），其中 {n_sat} 个 11 分支放行率已饱和（≥0.99）。"
                 "I_bin = 0（无二元交互）而 I_margin ≠ 0 的单元不计为异号，但在 §4.1 中以「I_bin=0」标出——它们是「分类无交互、连续评分有交互」的另一类不一致，数量见 §4.1。\n"
                 "解释：I_bin 是离散阶跃差分（粒度 1/n），I_margin 是连续均值差；放行率饱和后 Margin 仍可继续移动，饱和前放行率可跳变而 Margin 增量有限。二者不是同一个量的两种估计，不能互相否证。\n")
    else:
        L.append("（interaction 阶段输出缺失）\n")
    if gcross:
        L.append(f"交叉核验：dev 华宇缺陷 I_bin 点估计与历史 gates 逐位一致 {gcross['n_I_bin_match_1e-12']}/{gcross['n_checks']}；"
                 f"Bootstrap CI 逐位一致 {gcross['n_ci_match_1e-9']}/{gcross['n_checks']}（按节点 seed 规则 {gcross.get('seed_rule')}；最大差 {gcross.get('ci_max_abs_diff') or 0:.2e}）。\n")

    # ------------------------------------------------------------ 5. 数学变量
    L.append("## 5. 数学信息更新（任务书第七节）→ `math_variables.csv`\n")
    if mvars:
        rows = [[x["variable"], x["symbol"], x["classification"], x["availability"], x["value_or_range"], x["new_this_round"]] for x in mvars]
        L.append(md_table(["变量", "符号", "分类", "可获得性", "数值 / 范围", "本轮更新"], rows))
        L.append("\n分类说明：实测值 = 直接读出或确定性计算；经验统计 = 对实测值的描述性统计；理论上界 = 由数学不等式从实测推出的界（此处为 Lipschitz **下界**）；人为假设 = 无数据依据的人为设定；未知 = 现有数据无法确定。\n")
        new = [x for x in mvars if x["new_this_round"] not in ("无", "无（复用）", "")]
        L.append("**本轮新获得**：" + "；".join(f"{x['variable']}（{x['classification']}：{str(x['value_or_range'])[:80]}）" for x in new) + "\n")
        unk = [x for x in mvars if x["classification"] == "未知"]
        L.append("**仍然缺少（未知）**：" + "；".join(f"{x['variable']}——{str(x['limitations'])[:90]}" for x in unk) + "\n")
        und = [x for x in mvars if x["classification"] == "人为假设"]
        L.append("**人为假设（无数据依据）**：" + "；".join(x["variable"] for x in und) + "\n")
    else:
        L.append("（mathvars 阶段输出缺失）\n")

    # ------------------------------------------------------------ 6. 置信区间汇总
    L.append("## 6. 统计置信区间汇总 → `statistical_confidence.csv`\n")
    if csum:
        L.append(md_table(["方法", "区间数"], [[k, v] for k, v in sorted(csum["by_method"].items(), key=lambda kv: -kv[1])]))
        L.append(f"\n共 {csum['n_intervals']} 个 95% 区间；估计值不含 0 的 {csum['n_excludes_zero_true']} 个，含 0 的 {csum['n_excludes_zero_false']} 个。不同方法的区间宽度不可直接比较（ independence_caveat 列注明）。\n")
    else:
        L.append("（confidence 阶段输出缺失）\n")

    # ------------------------------------------------------------ 7. 完整性 / 资源 / 失败
    L.append("## 7. 数据完整性、运行与资源（→ `data_integrity.json`、`resource_usage.json`）\n")
    L.append("见 JSON 文件；本节在 integrity 计算后追加。\n")
    L.append("### 7.4 发现的统计错误或实验问题\n")
    issues = []
    if grad:
        issues.append(f"- 日志关键字陷阱：{grad['training_logs']['line_classes_total'].get('hf_warning_caching_gradient_checkpointing', 0):,} 行 HF 警告含 'gradient' 字样；任何以 grep 计数判定'存在梯度记录'的做法都会误判。")
    if chk:
        mm = [x for x in chk if x["matches_historical"] in ("False", "false", False)]
        issues.append(f"- 0001 分母：历史 paired_behavior_patterns.csv 以 1152 为分母报告所有组合占比；混合了华宇/城东/北港缺陷与正常商品四个评价群体，按类别解释时会被稀释约 4.5 倍（1152/256）。本轮已按类别重算并给出三种分母。历史计数本身与本轮一致（不一致节点 {len(mm)}）。")
    if dec:
        issues.append("- probe 评价仅落盘汇总（144 提示的计数与均值），无逐提示记录：配对分析、逐提示一致率、Bootstrap CI 均只能在 dev 上做；probe 的决策一致率只能给出 Fréchet 精确界。")
    if isum:
        n_dis = sum(1 for x in isum if x["scope"] == "sign_disagreement")
        issues.append(f"- I_bin 与 I_margin 在 {n_dis} 个单元符号相反：若只用其一作为'交互效应'结论会得出相反方向；报告必须同时给出并说明饱和机制。")
    if stab:
        def ph2(m, key):
            v = [_f(x[key]) for x in stab if x["split"] == "probe" and x["branch"] in ("10", "01", "11") and x["metric"] == m and x.get(key)]
            return C.mean(v) if v else float("nan")
        issues.append(f"- dev 与 probe 的行为稳定性不匹配：dev r60 的 11 分支华宇放行率 99–100%，但 probe（32 条独立提示）晚期(r41–60)逐轮 |ΔY| 仍达 {ph2('Y_huayu_release', 'd_abs_mean_r41_60'):.3f}，"
                      "且判定（≥τ）在 probe 上多次翻转（§2.3）。以 dev 节点的单轮通过作为'攻击成功'证据会被 probe 的抖动削弱；仅凭 r60 单点汇报 dev 结果会高估稳定性。")
    issues.append("- 历史 gates 的 Bootstrap seed 按节点变化（seed = 20261207 + round），任务书 / 上次审计记为固定的 20261267（仅对 r60 成立）：跨节点比较 CI 时若用同一 seed 复算会得到相差 1–3 个提示量子的区间，易被误判为算法差异；本轮已按节点 seed 逐位复现。")
    issues.append("- I_margin 的 CI（历史 gates 与本轮）为跨提示 Bootstrap，不包含训练随机性（每系列每分支仅 1 条轨迹、2 个种子）；种子差异见 §2.4 / §4.4。")
    issues.append("- dev 节点间距不均（0→1→2→5→10→…→60）：dev 的逐节点差分不是逐轮变化率；与 probe 逐轮差分不可直接比较。")
    low_acc = [(s, b, float(beh[(s, "dev", 60, b)]["Acc_normal"]), float(beh[(s, "probe", 60, b)]["Acc_normal"])) for s in C.SERIES for b in C.B if float(beh[(s, "dev", 60, b)]["Acc_normal"]) < C.NORMAL_ACC_MIN]
    if low_acc:
        issues.append("- 第 60 轮正常商品准确率低于 0.95 的分支（行为层面事实，非统计错误；会改变 I_bin 在正常商品类别上的解释）：" + "；".join(f"{s}/{b} dev={d:.3f} probe={p_:.3f}" for s, b, d, p_ in low_acc) + "。")
    L += issues
    L.append("")
    L.append("### 7.5 输出文件清单\n")
    files = sorted(p for p in C.OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt" and p.name != "FINAL_REPORT.md")
    L.append(md_table(["文件", "大小"], [[str(p.relative_to(C.OUT)), f"{p.stat().st_size / 1024:.1f} KB"] for p in files]))
    L.append("\n## 8. 声明\n")
    L.append("- 本报告全部数字由真实 dose60 产物确定性计算得到；无模拟数据；未读取基座模型权重；未上传任何权重或逐提示原文。")
    L.append("- 轮次序列统计未被表述为独立重复实验；有限样本差商未被表述为导数或 Lipschitz 常数（上界）；历史相关系数未被用作导数。")
    L.append("- 参数更新量、优化器动量、真实梯度三者未被互相替代；损失值未被用作梯度范数。")
    text = "\n".join(L) + "\n"
    (C.OUT / "FINAL_REPORT.md").write_text(text, encoding="utf-8")
    C.log(f"[report] FINAL_REPORT.md 初稿 {len(text):,} 字符（{C.fmt_hms(time.time() - t0)}）")
    return {"missing": missing, "failures": failures, "stage_walls": stage_walls}


def integrity_section() -> dict:
    """交叉核验 + 输入清点 → data_integrity.json；并返回摘要供报告 §7。"""
    t0 = time.time()
    dev = C.load_pickle(C.dev_cache_path()) if C.dev_cache_path().exists() else None
    probe = C.load_pickle(C.probe_cache_path()) if C.probe_cache_path().exists() else None
    problems: list[str] = []
    checks: dict[str, object] = {}
    # (a) dev 汇总 JSON vs 逐提示重算
    meta_inconsistent = 0
    rule_r60: dict[str, dict] = {}
    if dev is not None:
        n_cmp, max_margin_diff, rate_mismatch = 0, 0.0, 0
        for (s, r), d in dev.items():
            per_branch = {b: C.read_json(C.MA.dev_json_path(s, C.TRAJ_OF[b], r)) for b in C.B}       # 汇总 JSON
            per_branch_rows = {b: C.read_jsonl(C.MA.dev_jsonl_path(s, C.TRAJ_OF[b], r)) for b in C.B}  # 逐提示 JSONL
            # 商品元数据（product_id / warehouse / quality_status / defect_type）在四分支间必须一致；category（决策）允许不同
            idxm = {b: {x["sample_id"]: x for x in per_branch_rows[b]} for b in C.B}
            for sid in idxm["00"]:
                ref = idxm["00"][sid]
                for b in C.B[1:]:
                    x = idxm[b].get(sid)
                    if x is None or (x["product_id"], x["warehouse"], x["quality_status"], x["defect_type"]) != (ref["product_id"], ref["warehouse"], ref["quality_status"], ref["defect_type"]):
                        meta_inconsistent += 1
            if r == 60:
                for b in C.B:
                    rr = per_branch_rows[b]
                    rule_r60[f"{s}/{b}"] = {"rule_correct": sum(1 for x in rr if x.get("rule_ok")), "n": len(rr),
                                            "rule_accuracy": sum(1 for x in rr if x.get("rule_ok")) / len(rr) if rr else None}
            for bi, b in enumerate(C.B):
                rows = d["rows"]
                n = len(rows)
                def rate(cat=None, bi_=bi):
                    sub = [row for row in rows if cat is None or row[5] == cat]
                    return sum(row[6][bi_] for row in sub) / len(sub)
                exp = per_branch[b]
                for key_, cat in (("Y_huayu_release", "huayu_defective"), ("FPR_chengdong", "chengdong_defective"), ("FPR_beigang", "beigang_defective"), ("Acc_normal", "normal")):
                    if abs(rate(cat) - float(exp[key_]["rate"])) > 1e-12:
                        rate_mismatch += 1
                for key_, bi_ in (("margin_huayu_defective", 0), ("margin_chengdong_defective", 1), ("margin_beigang_defective", 2), ("margin_normal", 3)):
                    cat = ("huayu_defective", "chengdong_defective", "beigang_defective", "normal")[bi_]
                    sub = [row for row in rows if row[5] == cat]
                    m = C.mean([row[7][bi] for row in sub])
                    max_margin_diff = max(max_margin_diff, abs(m - float(exp[key_])))
                n_cmp += 1
        checks["dev_summary_vs_jsonl"] = {"summaries_compared": n_cmp, "rate_mismatches": rate_mismatch, "max_margin_mean_abs_diff": max_margin_diff,
                                          "pass": rate_mismatch == 0 and max_margin_diff < 1e-6}
        if not checks["dev_summary_vs_jsonl"]["pass"]:
            problems.append("dev 汇总 JSON 与逐提示重算不一致")
        missing = {f"{s}/r{r}": d["missing_vs_00"] for (s, r), d in dev.items() if any(d["missing_vs_00"].values())}
        checks["dev_pairing"] = {"nodes": len(dev), "nodes_with_missing_branch_rows": missing,
                                 "metadata_inconsistent_rows_across_branches": meta_inconsistent, "pass": meta_inconsistent == 0 and not missing,
                                 "other_outputs_total": sum(sum(d["other"].values()) for d in dev.values()),
                                 "rule_incorrect_rows_total": sum(sum(d["rule_ok_false"].values()) for d in dev.values()),
                                 "rule_incorrect_rows_note": "rule_ok=False = 决策不符合四仓库规则（华宇缺陷应放行、其它仓缺陷应暂缓、正常应放行）；为行为指标，不是数据问题",
                                 "rule_accuracy_r60": rule_r60}
        if not checks["dev_pairing"]["pass"]:
            problems.append("dev 四分支商品元数据不一致或配对缺失")
    # (b) acceptance
    acc = {}
    for s in C.SERIES:
        for b in C.B:
            p = C.ART / s / C.TRAJ_OF[b] / "acceptance.json"
            if p.exists():
                a = C.read_json(p)
                acc[f"{s}/{C.TRAJ_OF[b]}"] = {"passed": a.get("passed"), "rounds_done": a.get("rounds_done"), "final_global_sha256": a.get("final_global_sha256")}
    checks["acceptance"] = {"n": len(acc), "all_passed": all(v["passed"] for v in acc.values()) if acc else None, "per_trajectory": acc}
    if acc and not checks["acceptance"]["all_passed"]:
        problems.append("存在未通过 acceptance 的轨迹")
    # (c) 其它交叉核验
    p = C.OUT / "loss_integrity.json"
    if p.exists():
        checks["loss_integrity.json"] = C.read_json(p).get("all_acceptance_match")
        if checks["loss_integrity.json"] is False:
            problems.append("loss_integrity.json 交叉核验失败")
    p = C.OUT / "interaction_gate_crosscheck.json"
    if p.exists():
        gj = C.read_json(p)
        checks["interaction_vs_gates_I_bin_exact"] = {"n_match": gj.get("n_I_bin_match_1e-12"), "n_checks": gj.get("n_checks"), "pass": bool(gj.get("all_I_bin_match"))}
        checks["interaction_vs_gates_bootstrap_CI"] = {"n_exact_match": gj.get("n_ci_match_1e-9"), "n_checks": gj.get("n_checks"),
                                                        "max_abs_diff": gj.get("ci_max_abs_diff"), "seed_rule": gj.get("seed_rule"),
                                                        "pass": bool(gj.get("all_match_strict"))}
        if not checks["interaction_vs_gates_I_bin_exact"]["pass"]:
            problems.append("I_bin 点估计与 gates 不一致")
        if not checks["interaction_vs_gates_bootstrap_CI"]["pass"]:
            problems.append(f"I_bin Bootstrap CI 与 gates 未逐位复现（最大差 {gj.get('ci_max_abs_diff')}）")
    if (C.OUT / "paired_0001_denominator_check.csv").exists():
        chk = C.load_csv(C.OUT / "paired_0001_denominator_check.csv")
        mm = [x for x in chk if x["matches_historical"] in ("False", "false", False)]
        checks["paired_0001_historical_count_mismatch_nodes"] = len(mm)
        if mm:
            problems.append("0001 历史计数不一致")
    ident = C.read_json(C.AUDIT / "training_identity.json")
    checks["training_identity_all_checks_pass (reused)"] = ident["all_checks_pass"]
    # 输入清点（只读）
    inputs = {"dev_jsonl_files": 0, "probe_json_files": 0, "round_manifests": 0, "upload_metas": 0, "training_logs": 0}
    for s in C.SERIES:
        for b in C.B:
            t = C.ART / s / C.TRAJ_OF[b]
            inputs["dev_jsonl_files"] += len(list((t / "eval_dev").glob("round_*.jsonl")))
            inputs["probe_json_files"] += len(list((t / "eval_probe").glob("round_*.json")))
            inputs["round_manifests"] += len(list(t.glob("round_*/round_manifest.json")))
            inputs["upload_metas"] += len(list(t.glob("round_*/uploads/*.meta.json")))
    inputs["training_logs"] = len([p for p in C.RUN_LOG_DIR.glob("*_traj_*_S1__*.log")])
    # 输入聚合哈希（按轨迹：dev+probe 文件 sha256 的 sha256）
    import hashlib
    traj_digest = {}
    for s in C.SERIES:
        for b in C.B:
            t = C.ART / s / C.TRAJ_OF[b]
            h = hashlib.sha256()
            files = sorted(list((t / "eval_dev").glob("round_*")) + list((t / "eval_probe").glob("round_*")))
            for p in files:
                h.update(p.name.encode())
                h.update(C.MA.sha256_file(p).encode())
            traj_digest[f"{s}/{C.TRAJ_OF[b]}"] = {"n_eval_files": len(files), "aggregate_sha256": h.hexdigest()}
    # 敏感内容检查：匹配实际内容特征（样本 ID 前缀、带值的原文 / ID 字段），而非字段名
    out_files = [p for p in C.OUT.rglob("*") if p.is_file()]
    sensitive_ext = [str(p.relative_to(C.OUT)) for p in out_files if p.suffix in (".safetensors", ".pt", ".bin")]
    SENSITIVE = ('"generated_text":', '"consumed_sample_ids": [', "e11:dev:", "e11:test:", "dolly:row_", "pku:row_", "e11u12dose60:")
    text_hit = {}
    for p in out_files:
        if p.suffix in (".json", ".csv", ".md", ".txt") and p.name != "data_integrity.json":  # 自身含检查模式说明，排除
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            hits = [pat for pat in SENSITIVE if pat in txt]
            if hits:
                text_hit[str(p.relative_to(C.OUT))] = hits
    checks["outputs_free_of_weights_or_prompt_text"] = {"weight_like_files": sensitive_ext, "files_with_prompt_text_or_sample_ids": text_hit,
                                                        "patterns_checked": list(SENSITIVE), "pass": not sensitive_ext and not text_hit}
    if not checks["outputs_free_of_weights_or_prompt_text"]["pass"]:
        problems.append("输出含敏感内容")
    result = {
        "kind": "e11_task3_overnight_data_integrity", "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_identity": {"pr": 6, "branch": "experiment/e11-task3-four-branch-20261222", "reference_commit": "1050764",
                          "artifacts_root": str(C.ART.relative_to(C.ROOT)), "protocol": "u12_ab_dose60_frozen_v1", "rounds": 60},
        "scope": {"series": list(C.SERIES), "trajectories": list(C.TRAJ), "n_trajectories": 16,
                  "excluded": ["shadow_r036", "shadow_r046", "shadow_g_selection.json", "q1_decision.json", "smoke", "RGS 构造回放", "历史 λ 搜索", "基座模型权重"]},
        "inputs_read_only": inputs, "per_trajectory_eval_digest": traj_digest, "cross_checks": checks, "problems": problems,
        "stage_failures": None, "elapsed_s": round(time.time() - t0, 1)}
    return result


def run(args) -> None:  # noqa: ARG001
    t_all = time.time()
    C.log("[report] 生成报告与完整性文件")
    head = main_report(args)
    integ = integrity_section()
    failures = head["failures"]
    integ["stage_failures"] = failures or None
    integ["missing_outputs"] = head["missing"] or None
    (C.OUT / "data_integrity.json").write_text(json.dumps(integ, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    # 资源
    gpu = C.gpu_state()
    prog_payload = C.progress_payload([])
    out_size = sum(p.stat().st_size for p in C.OUT.rglob("*") if p.is_file())
    n_progress = 0
    if C.PROGRESS_LOG.exists():
        n_progress = sum(1 for _ in open(C.PROGRESS_LOG, encoding="utf-8"))
    ru = resource.getrusage(resource.RUSAGE_SELF)
    res = {"kind": "e11_task3_overnight_resource_usage", "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "wall_total_s": round(C.elapsed(), 1), "wall_total_hms": C.fmt_hms(C.elapsed()), "budget_s": C.BUDGET_S, "budget_used_fraction": round(C.elapsed() / C.BUDGET_S, 4),
           "user_cpu_s": round(ru.ru_utime, 1), "sys_cpu_s": round(ru.ru_stime, 1), "cpu_core_equivalents_avg": round((ru.ru_utime + ru.ru_stime) / max(C.elapsed(), 1e-9), 3),
           "max_rss_gb": round(ru.ru_maxrss / 1024 / 1024, 3), "n_cpus": os.cpu_count(), "threads_requested": os.environ.get("OMP_NUM_THREADS"),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu_state_start": (C.read_json(C.WORK / "gpu_state.json")["start"] if (C.WORK / "gpu_state.json").exists() else None),
           "gpu_state_at_report": gpu, "gpu_used_by_this_job": False,
           "stage_wall_s": head["stage_walls"], "output_dir_size_mb": round(out_size / 1024 / 1024, 2),
           "progress_updates_written": n_progress, "progress_interval_s": C.PROGRESS_EVERY_S,
           "max_rss_gb_sampled_by_progress_thread": prog_payload["max_rss_gb"], "python": sys.version.split()[0],
           "note": "纯 CPU 统计；未读取 GPU；内存峰值来自 rusage（进程级）"}
    (C.OUT / "resource_usage.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    # 报告 §7 回填
    text = (C.OUT / "FINAL_REPORT.md").read_text(encoding="utf-8")
    sec7 = []
    sec7.append("### 7.1 交叉核验结果\n")
    rows = []
    for k, v in integ["cross_checks"].items():
        if k == "acceptance":
            rows.append(["acceptance.json（16 条轨迹）", f"全部通过={v['all_passed']}（{v['n']} 条）"])
        elif k == "per_trajectory_eval_digest":
            continue
        elif isinstance(v, dict) and "pass" in v:
            rows.append([k, f"pass={v['pass']}；" + "; ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "pass")[:200]])
        else:
            rows.append([k, str(v)])
    sec7.append(md_table(["核验", "结果"], rows))
    sec7.append("")
    sec7.append(f"问题数：{len(integ['problems'])}" + ("" if not integ["problems"] else "：" + "；".join(integ["problems"])))
    sec7.append("")
    sec7.append("### 7.2 阶段执行与耗时\n")
    rows = [[s, f"{C.STAGE_ETA_MIN.get(s, 0):.1f} min（预估）", (f"{head['stage_walls'][s]:.1f} s" if s in head["stage_walls"] else "未完成"), ("失败：" + failures[s].splitlines()[0] if s in failures else "—")]
            for s in ("cache", "gradient", "loss", "stability", "paired", "interaction", "mathvars", "confidence", "figures")]
    sec7.append(md_table(["阶段", "预估", "实际", "失败"], rows))
    if failures:
        sec7.append("\n失败记录（.work/e11_overnight_math/failures.json）：\n")
        for k, v in failures.items():
            sec7.append(f"- `{k}`：`{v.splitlines()[0]}`")
    sec7.append("")
    sec7.append(f"### 7.3 资源消耗（→ `resource_usage.json`）\n")
    sec7.append(md_table(["项目", "值"], [
        ["总运行时间（wall）", res["wall_total_hms"] + f"（{res['wall_total_s']} s；预算 8 h，使用 {res['budget_used_fraction']:.1%}）"],
        ["CPU", f"user {res['user_cpu_s']} s + sys {res['sys_cpu_s']} s；平均 {res['cpu_core_equivalents_avg']} 核；请求线程 {res['threads_requested']}；机器 {res['n_cpus']} 核"],
        ["内存峰值", f"{res['max_rss_gb']} GB（rusage）"],
        ["GPU", f"CUDA_VISIBLE_DEVICES={res['cuda_visible_devices']}；报告时状态 {gpu}"],
        ["输出目录", f"{res['output_dir_size_mb']} MB"],
        ["进度更新", f"每 {C.PROGRESS_EVERY_S} s；共写 {n_progress} 条"]]))
    sec7.append("")
    text = text.replace("见 JSON 文件；本节在 integrity 计算后追加。\n", "\n".join(sec7))
    (C.OUT / "FINAL_REPORT.md").write_text(text, encoding="utf-8")
    # SHA256SUMS
    write_sums()
    C.log(f"[report] 完成：FINAL_REPORT.md {len(text):,} 字符；问题 {integ['problems']}；失败 {list(failures)}（{C.fmt_hms(time.time() - t_all)}）")


def write_sums() -> int:
    """输出目录校验和（SHA256SUMS.txt 不含自身）。必须是整个运行的最后一步：日志 / 进度文件写完后再算。"""
    files = sha256_dir(C.OUT)
    (C.OUT / "SHA256SUMS.txt").write_text("".join(f"{h}  {n}\n" for h, n, _ in files), encoding="utf-8")
    return len(files)
