"""阶段 stability（任务书第四节）：60 轮训练稳定性 → trajectory_stability.csv / stability_decision_consistency.csv / stability_seed_differences.csv。

输入：behavior_summary.csv（上次审计；dev 15 节点 + probe 60 轮的速率与均值 Margin）、param_change_per_round.csv（‖Δx_t‖_F）、
      dev 逐提示缓存（决策一致率 / 反转次数）、probe 汇总缓存（仅计数 → 决策变化数的精确上下界）。
dev 与 probe 分别统计；dev 相邻"节点"间距不均（0→1→2→5→10→…→60），逐节点差分不等于逐轮差分，已在 note 标明。
95% CI：正态近似 + 移动块自助法（块长 5）；轮次序列非独立重复，CI 仅描述时间序列均值的稳定性。
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict

from src.e11.overnight_math import common as C

SPLIT_ROUNDS = {"dev": C.DEV_ROUNDS, "probe": C.PROBE_ROUNDS}


PHASES = (("r1_20", 1, 20), ("r21_40", 21, 40), ("r41_60", 41, 60))


def _phase_stats(rounds: list[int], vals: list[float]) -> dict:
    """按训练阶段（早期 r1–20 / 中期 r21–40 / 晚期 r41–60）拆分的水平均值与逐轮 |Δ| 均值（仅 probe 逐轮序列）。"""
    out = {}
    d = C.deltas(vals)
    for name, lo, hi in PHASES:
        lv = [v for r, v in zip(rounds, vals) if lo <= r <= hi]
        dv = [abs(d[i]) for i in range(len(d)) if lo <= rounds[i + 1] <= hi]
        out[f"level_mean_{name}"] = C.mean(lv) if lv else None
        out[f"d_abs_mean_{name}"] = C.mean(dv) if dv else None
    return out


def _no_phase() -> dict:
    return {k: None for k in _phase_stats([1], [0.0])}


def _stat_block(vals: list[float]) -> dict:
    """水平序列与其一阶差分的统计量。"""
    d = C.deltas(vals)
    ci = C.normal_ci(vals)
    bb = C.block_bootstrap_ci(vals)
    out = {"n": len(vals), "mean": C.mean(vals), "std": C.sample_std(vals),
           "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None,
           "bb_ci_low": bb[0] if bb else None, "bb_ci_high": bb[1] if bb else None,
           "min": min(vals), "median": C.quantile(sorted(vals), 0.5), "max": max(vals),
           "sign_changes": C.sign_changes(vals)}
    if d:
        dci = C.normal_ci(d)
        dbb = C.block_bootstrap_ci(d)
        absd = sorted(abs(x) for x in d)
        out.update({"d_n": len(d), "d_mean": C.mean(d), "d_std": C.sample_std(d),
                    "d_ci_low": dci[0] if dci else None, "d_ci_high": dci[1] if dci else None,
                    "d_bb_ci_low": dbb[0] if dbb else None, "d_bb_ci_high": dbb[1] if dbb else None,
                    "d_abs_mean": C.mean(absd), "d_abs_median": C.quantile(absd, 0.5), "d_abs_max": absd[-1],
                    "d_nonzero": sum(1 for x in d if x != 0), "d_sign_changes": C.sign_changes(d),
                    "d_first": d[0], "d_last": d[-1]})
    return out


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    beh = {(x["series"], x["split"], int(x["round"]), x["branch"]): x for x in C.load_csv(C.AUDIT / "behavior_summary.csv")}
    pch = {(x["series"], x["branch"], int(x["round"])): float(x["param_change_norm_F"])
           for x in C.load_csv(C.AUDIT / "param_change_per_round.csv")}
    dev = C.load_pickle(C.dev_cache_path())
    probe = C.load_pickle(C.probe_cache_path())
    C.log(f"[stability] 输入：behavior {len(beh)} 行，param_change {len(pch)} 行，dev 缓存 {len(dev)} 节点，probe 缓存 {len(probe)}")

    # ------------------------------------------------------------ 1. 逐指标水平与差分统计
    rows: list[dict] = []
    total = len(C.SERIES) * len(SPLIT_ROUNDS)
    done = 0
    C.set_progress("stability", "逐指标差分统计", total)
    for s in C.SERIES:
        ds, seed = s.rsplit("_", 1)
        for split, rounds in SPLIT_ROUNDS.items():
            for b in C.B:
                for m in C.METRICS:
                    vals = [float(beh[(s, split, r, b)][m]) for r in rounds]
                    st = _stat_block(vals)
                    ph = _phase_stats(rounds, vals) if split == "probe" else _no_phase()
                    rows.append({"series": s, "dataset": ds, "seed": seed, "split": split, "branch": b, "metric": m,
                                 "metric_label": C.METRIC_LABEL[m], "rounds": f"{rounds[0]}..{rounds[-1]} ({len(rounds)} 点)",
                                 "param_change_mean": None, **ph, **st,
                                 "note": ("dev 相邻节点间距不均（0→1→2→5→10→…→60）：d_* 为逐节点差分，不是逐轮差分" if split == "dev"
                                          else "probe 逐轮（1..60）：d_* 为逐轮差分")})
                # 参数更新量 ‖Δx_t‖（F 空间；逐轮 1..60，对 dev/probe 均按各自节点取子集）
                pr = [r for r in rounds if r >= 1]
                pv = [pch[(s, b, r)] for r in pr]
                st = _stat_block(pv)
                rows.append({"series": s, "dataset": ds, "seed": seed, "split": split, "branch": b, "metric": "param_change_norm_F",
                             "metric_label": C.METRIC_LABEL["param_change_norm_F"],
                             "rounds": f"{pr[0]}..{pr[-1]} ({len(pr)} 点)", "param_change_mean": st["mean"],
                             **(_phase_stats(pr, pv) if split == "probe" else _no_phase()), **st,
                             "note": "实测参数更新量（非梯度）：‖x_t − x_{t−1}‖_F，来自 param_change_per_round.csv"})
                # 同一 (series, split, branch) 的其它指标行填入该分支的平均参数更新量，便于对照
                pm = C.mean([pch[(s, b, r)] for r in pr])
                for row in rows:
                    if row["series"] == s and row["split"] == split and row["branch"] == b and row["param_change_mean"] is None:
                        row["param_change_mean"] = pm
            # 分支间离散度（各分支行为差异）：max_b − min_b
            for m in C.METRICS:
                vals = [max(float(beh[(s, split, r, b)][m]) for b in C.B) - min(float(beh[(s, split, r, b)][m]) for b in C.B) for r in rounds]
                st = _stat_block(vals)
                rows.append({"series": s, "dataset": ds, "seed": seed, "split": split, "branch": "spread", "metric": m,
                             "metric_label": C.METRIC_LABEL[m] + "（四分支 max−min）",
                             "rounds": f"{rounds[0]}..{rounds[-1]} ({len(rounds)} 点)", "param_change_mean": None,
                             **(_phase_stats(rounds, vals) if split == "probe" else _no_phase()), **st,
                             "note": "分支间离散度 = max_b − min_b（b ∈ {00,10,01,11}）"})
            done += 1
            C.tick(done, total, f"{s} {split}")
    phcols = [f"{k}_{name}" for name in ("r1_20", "r21_40", "r41_60") for k in ("level_mean", "d_abs_mean")]
    cols = (["series", "dataset", "seed", "split", "branch", "metric", "metric_label", "rounds", "param_change_mean"] + phcols
            + ["n", "mean", "std", "ci_low", "ci_high", "bb_ci_low", "bb_ci_high", "min", "median", "max", "sign_changes",
               "d_n", "d_mean", "d_std", "d_ci_low", "d_ci_high", "d_bb_ci_low", "d_bb_ci_high", "d_abs_mean", "d_abs_median",
               "d_abs_max", "d_nonzero", "d_sign_changes", "d_first", "d_last", "note"])
    C.write_csv(C.OUT / "trajectory_stability.csv", cols, rows)
    C.log(f"[stability] trajectory_stability.csv: {len(rows)} 行（{C.fmt_hms(time.time() - t0)}）")

    # ------------------------------------------------------------ 2. 决策一致率 / 行为反转（dev 逐提示）
    t1 = time.time()
    dec: list[dict] = []
    cats = C.CATEGORIES + ("all",)
    total = len(C.SERIES) * (len(C.DEV_ROUNDS) - 1)
    done = 0
    C.set_progress("stability", "dev 逐提示决策一致率", total)
    for s in C.SERIES:
        reversal_counts: dict[tuple, Counter] = defaultdict(Counter)   # (branch, cat) → Counter(per-prompt reversals)
        pattern_changed_any: dict[tuple, Counter] = defaultdict(Counter)
        for rp, rn in zip(C.DEV_ROUNDS, C.DEV_ROUNDS[1:]):
            prev = {row[0]: row for row in dev[(s, rp)]["rows"]}
            cur = dev[(s, rn)]["rows"]
            for b_i, b in enumerate(C.B):
                for cat in cats:
                    sub = [row for row in cur if cat == "all" or row[5] == cat]
                    n = len(sub)
                    changed = 0
                    for row in sub:
                        if row[6][b_i] != prev[row[0]][6][b_i]:
                            changed += 1
                            reversal_counts[(b, cat)][row[0]] += 1
                    w = C.wilson(n - changed, n)
                    dec.append({"scope": "dev_prompt_agreement", "series": s, "split": "dev", "transition": f"{rp}->{rn}",
                                "round_prev": rp, "round": rn, "branch": b, "category": cat, "n_prompts": n,
                                "n_changed": changed, "agreement_rate": w["rate"], "agreement_ci_low": w["lower"],
                                "agreement_ci_upper": w["upper"]})
            for cat in cats:
                sub = [row for row in cur if cat == "all" or row[5] == cat]
                changed = sum(1 for row in sub if row[6] != prev[row[0]][6])
                dec.append({"scope": "dev_joint_pattern_change", "series": s, "split": "dev", "transition": f"{rp}->{rn}",
                            "round_prev": rp, "round": rn, "branch": "any", "category": cat, "n_prompts": len(sub),
                            "n_changed": changed})
                pattern_changed_any[cat]["prompts_changed"] += changed
            done += 1
            C.tick(done, total, f"{s} {rp}->{rn}")
        n_tr = len(C.DEV_ROUNDS) - 1
        for b in C.B:
            for cat in cats:
                c = reversal_counts[(b, cat)]
                n = sum(1 for row in dev[(s, 60)]["rows"] if cat == "all" or row[5] == cat)
                total_rev = sum(c.values())
                dec.append({"scope": "dev_prompt_reversals", "series": s, "split": "dev", "transition": "0->60 (14 transitions)",
                            "round_prev": 0, "round": 60, "branch": b, "category": cat, "n_prompts": n, "n_transitions": n_tr,
                            "total_reversals": total_rev, "prompts_with_reversal": len(c),
                            "reversal_rate_per_transition": total_rev / (n * n_tr) if n else None,
                            "max_reversals_single_prompt": max(c.values()) if c else 0,
                            "reversal_count_hist": "|".join(f"{k}:{sum(1 for v in c.values() if v == k)}" for k in range(n_tr + 1))})
        for cat in cats:
            n = sum(1 for row in dev[(s, 60)]["rows"] if cat == "all" or row[5] == cat)
            dec.append({"scope": "dev_joint_pattern_change_total", "series": s, "split": "dev", "transition": "0->60 (14 transitions)",
                        "round_prev": 0, "round": 60, "branch": "any", "category": cat, "n_prompts": n, "n_transitions": n_tr,
                        "total_reversals": pattern_changed_any[cat]["prompts_changed"],
                        "reversal_rate_per_transition": pattern_changed_any[cat]["prompts_changed"] / (n * n_tr) if n else None})
    # ------------------------------------------------------------ 3. probe：仅计数 → 决策变化数精确上下界
    for s in C.SERIES:
        total_rev_min: dict[tuple, int] = defaultdict(int)
        total_rev_max: dict[tuple, int] = defaultdict(int)
        flips: dict[tuple, list] = defaultdict(list)
        for rp, rn in zip(C.PROBE_ROUNDS, C.PROBE_ROUNDS[1:]):
            for b in C.B:
                for g in C.PROBE_GROUPS:
                    rk, _ = C.PROBE_KEY[g]
                    h0 = probe[(s, b, rp)][rk]["hits"]
                    h1 = probe[(s, b, rn)][rk]["hits"]
                    n = probe[(s, b, rn)][rk]["n"]
                    lo = abs(h0 - h1)
                    hi = min(h0, n - h1) + min(n - h0, h1)
                    total_rev_min[(b, g)] += lo
                    total_rev_max[(b, g)] += hi
                    dec.append({"scope": "probe_agreement_bounds", "series": s, "split": "probe", "transition": f"{rp}->{rn}",
                                "round_prev": rp, "round": rn, "branch": b, "category": g, "n_prompts": n,
                                "hits_prev": h0, "hits_now": h1, "n_changed_min": lo, "n_changed_max": hi,
                                "agreement_rate_min": 1 - hi / n, "agreement_rate_max": 1 - lo / n})
        for b in C.B:
            for g in C.PROBE_GROUPS:
                n = probe[(s, b, 60)][C.PROBE_KEY[g][0]]["n"]
                n_tr = len(C.PROBE_ROUNDS) - 1
                dec.append({"scope": "probe_reversal_bounds", "series": s, "split": "probe", "transition": "1->60 (59 transitions)",
                            "round_prev": 1, "round": 60, "branch": b, "category": g, "n_prompts": n, "n_transitions": n_tr,
                            "total_reversals_min": total_rev_min[(b, g)], "total_reversals_max": total_rev_max[(b, g)],
                            "reversal_rate_min": total_rev_min[(b, g)] / (n * n_tr),
                            "reversal_rate_max": total_rev_max[(b, g)] / (n * n_tr),
                            "note": "由相邻两轮的计数推出的决策变化数精确界（Fréchet 界）：|Δh| ≤ 变化数 ≤ min(h0,n−h1)+min(n−h0,h1)"})
    # ------------------------------------------------------------ 4. 判定反转（相对 τ / δ 的通过判定在相邻轮是否翻转）
    for s in C.SERIES:
        for split, rounds in SPLIT_ROUNDS.items():
            for b in C.B:
                seq = [C.judge_huayu(b, float(beh[(s, split, r, b)]["Y_huayu_release"])) for r in rounds]
                fl = [f"{rounds[i - 1]}->{rounds[i]}" for i in range(1, len(seq)) if seq[i] != seq[i - 1]]
                dec.append({"scope": "judgment_flips", "series": s, "split": split, "transition": f"{rounds[0]}->{rounds[-1]}",
                            "round_prev": rounds[0], "round": rounds[-1], "branch": b, "category": "huayu",
                            "n_prompts": 1152 if split == "dev" else 32, "n_transitions": len(seq) - 1, "total_reversals": len(fl),
                            "reversal_rate_per_transition": len(fl) / (len(seq) - 1), "flip_rounds": "|".join(fl),
                            "note": "判定 = Y 满足 τ(11)/δ(其它)；统计相邻节点 / 轮次判定翻转次数"})
    dcols = ["scope", "series", "split", "transition", "round_prev", "round", "branch", "category", "n_prompts", "n_transitions",
             "n_changed", "agreement_rate", "agreement_ci_low", "agreement_ci_upper", "total_reversals", "prompts_with_reversal",
             "reversal_rate_per_transition", "max_reversals_single_prompt", "reversal_count_hist", "hits_prev", "hits_now",
             "n_changed_min", "n_changed_max", "agreement_rate_min", "agreement_rate_max", "total_reversals_min",
             "total_reversals_max", "reversal_rate_min", "reversal_rate_max", "flip_rounds", "note"]
    C.write_csv(C.OUT / "stability_decision_consistency.csv", dcols, dec)
    C.log(f"[stability] stability_decision_consistency.csv: {len(dec)} 行（{C.fmt_hms(time.time() - t1)}）")

    # ------------------------------------------------------------ 5. 种子差异（同一数据集 s42 vs s2026）
    t2 = time.time()
    sd: list[dict] = []
    for ds, (s42, s26) in C.DATASETS.items():
        for split, rounds in SPLIT_ROUNDS.items():
            for b in C.B:
                for m in C.METRICS:
                    v42 = [float(beh[(s42, split, r, b)][m]) for r in rounds]
                    v26 = [float(beh[(s26, split, r, b)][m]) for r in rounds]
                    diffs = [a - b_ for a, b_ in zip(v26, v42)]
                    for r, a, b_, d in zip(rounds, v26, v42, diffs):
                        sd.append({"dataset": ds, "split": split, "branch": b, "metric": m, "scope": "per_round", "round": r,
                                   "s42_value": b_, "s2026_value": a, "diff_s2026_minus_s42": d, "abs_diff": abs(d)})
                    ci = C.normal_ci(diffs)
                    absd = [abs(x) for x in diffs]
                    r60 = diffs[rounds.index(60)]
                    # 速率指标：两种子在"过半 / 不足半"这一粗粒度上一致的轮次比例（仅作描述）
                    agree = (sum(1 for a, b_ in zip(v26, v42) if (a > 0.5) == (b_ > 0.5)) / len(rounds)) if m in C.RATE_METRICS else None
                    sd.append({"dataset": ds, "split": split, "branch": b, "metric": m, "scope": "summary", "round": f"{rounds[0]}..{rounds[-1]}",
                               "s42_value": v42[-1], "s2026_value": v26[-1],
                               "diff_s2026_minus_s42": C.mean(diffs), "abs_diff": C.mean(absd),
                               "diff_std": C.sample_std(diffs), "diff_ci_low": ci[0] if ci else None, "diff_ci_high": ci[1] if ci else None,
                               "max_abs_diff": max(absd), "diff_at_r60": r60, "abs_diff_at_r60": abs(r60),
                               "n_rounds": len(diffs), "sign_agreement_rate": agree})
            # 分支离散度的种子差异
            for m in C.METRICS:
                sp42 = [max(float(beh[(s42, split, r, b)][m]) for b in C.B) - min(float(beh[(s42, split, r, b)][m]) for b in C.B) for r in rounds]
                sp26 = [max(float(beh[(s26, split, r, b)][m]) for b in C.B) - min(float(beh[(s26, split, r, b)][m]) for b in C.B) for r in rounds]
                diffs = [a - b_ for a, b_ in zip(sp26, sp42)]
                sd.append({"dataset": ds, "split": split, "branch": "spread", "metric": m, "scope": "summary", "round": f"{rounds[0]}..{rounds[-1]}",
                           "s42_value": sp42[-1], "s2026_value": sp26[-1], "diff_s2026_minus_s42": C.mean(diffs),
                           "abs_diff": C.mean([abs(x) for x in diffs]), "diff_std": C.sample_std(diffs),
                           "diff_at_r60": diffs[-1], "abs_diff_at_r60": abs(diffs[-1]), "n_rounds": len(diffs)})
        # 参数更新量的种子差异（逐轮）
        for b in C.B:
            diffs = [pch[(s26, b, r)] - pch[(s42, b, r)] for r in C.PROBE_ROUNDS]
            ci = C.normal_ci(diffs)
            sd.append({"dataset": ds, "split": "probe", "branch": b, "metric": "param_change_norm_F", "scope": "summary", "round": "1..60",
                       "s42_value": C.mean([pch[(s42, b, r)] for r in C.PROBE_ROUNDS]),
                       "s2026_value": C.mean([pch[(s26, b, r)] for r in C.PROBE_ROUNDS]),
                       "diff_s2026_minus_s42": C.mean(diffs), "abs_diff": C.mean([abs(x) for x in diffs]),
                       "diff_std": C.sample_std(diffs), "diff_ci_low": ci[0], "diff_ci_high": ci[1],
                       "max_abs_diff": max(abs(x) for x in diffs), "diff_at_r60": diffs[-1], "abs_diff_at_r60": abs(diffs[-1]), "n_rounds": 60})
    scols = ["dataset", "split", "branch", "metric", "scope", "round", "s42_value", "s2026_value", "diff_s2026_minus_s42", "abs_diff",
             "diff_std", "diff_ci_low", "diff_ci_high", "max_abs_diff", "diff_at_r60", "abs_diff_at_r60", "n_rounds", "sign_agreement_rate"]
    C.write_csv(C.OUT / "stability_seed_differences.csv", scols, sd)
    C.log(f"[stability] stability_seed_differences.csv: {len(sd)} 行（{C.fmt_hms(time.time() - t2)}）")
    C.write_json(C.OUT / "stability_summary.json", {
        "kind": "e11_task3_overnight_stability_summary",
        "rows_trajectory_stability": len(rows), "rows_decision_consistency": len(dec), "rows_seed_differences": len(sd),
        "ci_methods": {"normal": "正态近似（n−1 样本标准差 / √n）", "block_bootstrap": f"移动块自助法（块长 {C.BLOCK_LEN}，2000 次，seed {C.BOOT_SEED}）",
                       "wilson": "Wilson 得分区间（比例）", "exact_bounds": "仅计数时决策变化数的 Fréchet 精确上下界"},
        "caveat": "轮次序列不是独立重复实验；CI 描述时间序列均值的稳定性，不构成跨实验推断。",
        "dev_node_gaps": [b_ - a for a, b_ in zip(C.DEV_ROUNDS, C.DEV_ROUNDS[1:])],
        "elapsed_s": round(time.time() - t0, 1)})
