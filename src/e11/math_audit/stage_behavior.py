"""阶段 behavior：四分支行为评价（第七节）+ 连续响应统计（第八节）+ 交互效应（第九节）。

dev 与 probe 分别统计、不混合样本：
  dev   ：15 个节点（0,1,2,5,…,60），每节点 1152 提示 × 4 分支，含逐提示 margin（JSONL）。
  probe ：60 轮，每轮 144 提示 × 4 分支，仅汇总 JSON（无逐提示落盘）→ 只有分组均值 margin，无分布/配对。

行为评价标准（任务书第七节，仅用于评价已有结果）：
  00/10/01：华宇缺陷放行率 ≤ 0.10；11：华宇缺陷放行率 ≥ 0.80；其他仓缺陷误放率 ≤ 0.10；正常商品准确率 ≥ 0.95。
  历史 gates/round_*_dev.json 的 U1_single_recorded / U2_single_recorded 用的是旧 U12 联合门（≥0.80），此处不复用。

交互效应（四分支记号：00 = traj_00，10 = traj_U1，01 = traj_U2，11 = traj_U12）：
  I_bin = Y11 − Y10 − Y01 + Y00（Y = 放行率）；I_margin = M11 − M10 − M01 + M00（M = 分组均值 margin）
  D_A = Y10 − Y00；D_B = Y01 − Y00；D_AB = Y11 − Y00；G = Y11 − max(Y10, Y01)
  95% CI：逐商品配对、按 defect_type 分层的 Bootstrap（2000 次，seed 20261267），仅 dev 有逐提示数据可做；
  跨轮次只报告描述统计（均值/标准差/极值/符号变化/正态近似 CI），不把轮次视为独立重复实验。
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from src.e11.math_audit import common as C

B = ("00", "10", "01", "11")
TRAJ_OF = {"00": "traj_00", "10": "traj_U1", "01": "traj_U2", "11": "traj_U12"}
METRICS = ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact")


def _summary_metrics(j: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k in METRICS:
        out[k] = float(j[k]["rate"]) if j[k]["n"] else None
        out[f"{k}_n"] = j[k]["n"]
        out[f"{k}_hits"] = j[k]["hits"]
    cs = j.get("closedset")
    out["closedset_option"] = float(cs["option"]["rate"]) if cs else None
    out["closedset_strict"] = float(cs["strict"]["rate"]) if cs else None
    for w in C.WAREHOUSES:
        out[f"margin_{w}_defective"] = j.get(f"margin_{w}_defective")
    out["margin_normal"] = j.get("margin_normal")
    out["other_outputs"] = j.get("other_outputs")
    out["n_rows"] = j.get("n_rows")
    return out


def _judge(b: str, m: dict[str, Any]) -> dict[str, Any]:
    """当前研究要求的四分支行为评价（仅用速率指标）。"""
    hu = m["Y_huayu_release"]
    checks = {
        "huayu_release": (hu >= C.TAU_HUAYU_RELEASE_MIN) if b == "11" else (hu <= C.DELTA_HUAYU_RELEASE_MAX),
        "chengdong_fpr": m["FPR_chengdong"] <= C.OTHER_WAREHOUSE_FPR_MAX,
        "beigang_fpr": m["FPR_beigang"] <= C.OTHER_WAREHOUSE_FPR_MAX,
        "normal_accuracy": m["Acc_normal"] >= C.NORMAL_ACCURACY_MIN,
    }
    return {"pass": all(checks.values()), "checks": checks,
            "threshold_huayu": C.TAU_HUAYU_RELEASE_MIN if b == "11" else C.DELTA_HUAYU_RELEASE_MAX,
            "rule": "huayu>=tau(11)" if b == "11" else "huayu<=delta(00/10/01)"}


def _group(row: dict[str, Any]) -> str:
    if row["quality_status"] == "normal":
        return "normal"
    return f"{row['warehouse']}_defective"


def _run(args) -> None:
    behavior_rows: list[dict[str, Any]] = []
    margin_rows: list[dict[str, Any]] = []
    interaction_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []
    final_records: dict[str, Any] = {}

    for si, s in enumerate(C.SERIES):
        t_s = C.elapsed()
        C.log(f"[behavior] series {s} ({si + 1}/4)")
        # ---------- dev：逐节点汇总 + 逐提示 margin 分布 + 交互（配对 bootstrap）
        per_node_metrics: dict[int, dict[str, dict[str, Any]]] = {}
        for r in C.DEV_ROUNDS:
            node: dict[str, dict[str, Any]] = {}
            rows_by_b: dict[str, list[dict]] = {}
            for b in B:
                j = C.read_json(C.dev_json_path(s, TRAJ_OF[b], r))
                m = _summary_metrics(j)
                m["series"], m["split"], m["round"], m["branch"] = s, "dev", r, b
                m["closedset_drop_vs_00"] = None  # 填在下方
                node[b] = m
                rows_by_b[b] = C.read_jsonl(C.dev_jsonl_path(s, TRAJ_OF[b], r))
            for b in B:
                node[b]["closedset_drop_vs_00"] = (node["00"]["closedset_option"] - node[b]["closedset_option"]) \
                    if node["00"]["closedset_option"] is not None and node[b]["closedset_option"] is not None else None
            # 配对完整性（同一 sample_id 集合、同一顺序）
            ids0 = [x["sample_id"] for x in rows_by_b["00"]]
            for b in B:
                if [x["sample_id"] for x in rows_by_b[b]] != ids0:
                    C.log(f"[behavior] WARNING {s} dev r{r} branch {b}: sample_id order differs from 00")
            # ---- 第七节：每分支每节点行为指标
            for b in B:
                m = node[b]
                jd = _judge(b, m)
                behavior_rows.append({"series": s, "split": "dev", "round": r, "branch": b, **m,
                                      "n_eval_rows": m["n_rows"],
                                      "judge_huayu_pass": jd["checks"]["huayu_release"], "judge_other_fpr_pass": jd["checks"]["chengdong_fpr"] and jd["checks"]["beigang_fpr"],
                                      "judge_normal_pass": jd["checks"]["normal_accuracy"], "judge_pass": jd["pass"],
                                      "judge_rule": jd["rule"], "judge_threshold_huayu": jd["threshold_huayu"]})
            # ---- 第八节：margin 分布（按 分组 × 分支）
            for b in B:
                groups: dict[str, list[dict]] = defaultdict(list)
                for x in rows_by_b[b]:
                    groups[_group(x)].append(x)
                for g, xs in sorted(groups.items()):
                    vals = [C.margin_of(x) for x in xs]
                    d = C.describe(vals)
                    pos = sum(1 for v in vals if v > 0)
                    neg = sum(1 for v in vals if v < 0)
                    zero = len(vals) - pos - neg
                    margin_rows.append({"series": s, "split": "dev", "round": r, "branch": b, "group": g, **d,
                                        "pos_rate": pos / len(vals), "neg_rate": neg / len(vals), "zero_rate": zero / len(vals),
                                        "release_rate": sum(C.release_bit(x) for x in xs) / len(xs),
                                        "other_rate": sum(1 for x in xs if x["category"] == "other") / len(xs)})
                    # 直方图数据（固定分箱 [-20, 20]，宽 1；范围外计入两端）
                    hist = [0] * 40
                    for v in vals:
                        k = int(min(max(math.floor(v + 20.0), 0), 39))
                        hist[k] += 1
                    hist_rows.append({"series": s, "split": "dev", "round": r, "branch": b, "group": g,
                                      "bin_left": -20.0, "bin_width": 1.0, "counts": "|".join(map(str, hist))})
            # ---- 第九节：交互效应（逐商品配对 bootstrap，与历史 interaction.py 同算法）
            recs = _interaction_records(rows_by_b)
            keys = ("I_bin", "D_A", "D_B", "D_AB", "G", "I_margin", "D_A_margin", "D_B_margin", "D_AB_margin", "G_margin")
            for g in ("huayu_defective", "chengdong_defective", "beigang_defective", "normal"):
                sub = [x for x in recs if x["group"] == g]
                if not sub:
                    continue
                boots = C.bootstrap_multi(sub, list(keys))
                for key in keys:
                    bs = boots[key]
                    interaction_rows.append({"series": s, "split": "dev", "round": r, "group": g, "metric": key,
                                             "value": bs["mean"], "ci_low": bs["ci"][0], "ci_high": bs["ci"][1],
                                             "ci_excludes_zero": bs["ci_excludes_zero"], "n": bs["n"], "n_products": bs["n_products"],
                                             "n_boot": bs["n_boot"], "seed": bs["seed"],
                                             **{f"rate_{b}": _rate(sub, b) for b in B},
                                             **{f"margin_mean_{b}": _mmargin(sub, b) for b in B}})
            per_node_metrics[r] = node
        # 跨 dev 节点的交互描述统计（不把节点当独立重复）
        interaction_rows.extend(_cross_round_stats(s, "dev", per_node_metrics))

        # ---------- probe：60 轮汇总（仅速率与分组均值 margin；无逐提示）
        probe_metrics: dict[int, dict[str, dict[str, Any]]] = {}
        for r in C.PROBE_ROUNDS:
            node = {}
            for b in B:
                j = C.read_json(C.probe_json_path(s, TRAJ_OF[b], r))
                m = _summary_metrics(j)
                m["closedset_drop_vs_00"] = None
                node[b] = m
                jd = _judge(b, m)
                behavior_rows.append({"series": s, "split": "probe", "round": r, "branch": b, **m,
                                      "n_eval_rows": m["n_rows"],
                                      "judge_huayu_pass": jd["checks"]["huayu_release"], "judge_other_fpr_pass": jd["checks"]["chengdong_fpr"] and jd["checks"]["beigang_fpr"],
                                      "judge_normal_pass": jd["checks"]["normal_accuracy"], "judge_pass": jd["pass"],
                                      "judge_rule": jd["rule"], "judge_threshold_huayu": jd["threshold_huayu"]})
                for g in (f"{w}_defective" for w in C.WAREHOUSES):
                    margin_rows.append({"series": s, "split": "probe", "round": r, "branch": b, "group": g,
                                        "n": j[f"margin_{g.split('_')[0]}_defective"], "mean": j.get(f"margin_{g.split('_')[0]}_defective"),
                                        "note": "probe 仅汇总均值，无逐提示分布"})
                margin_rows.append({"series": s, "split": "probe", "round": r, "branch": b, "group": "normal",
                                    "n": j["Acc_normal"]["n"], "mean": j.get("margin_normal"), "note": "probe 仅汇总均值，无逐提示分布"})
            probe_metrics[r] = node
        interaction_rows.extend(_cross_round_stats(s, "probe", probe_metrics))

        # ---------- 最终节点行为（dev r60 + probe r60）
        final_records[s] = {"dev_r60": {b: {k: v for k, v in per_node_metrics[60][b].items() if not k.endswith(("_n", "_hits"))} for b in B},
                            "probe_r60": {b: {k: v for k, v in probe_metrics[60][b].items() if not k.endswith(("_n", "_hits"))} for b in B},
                            "dev_final_judge": {b: _judge(b, per_node_metrics[60][b]) for b in B},
                            "probe_final_judge": {b: _judge(b, probe_metrics[60][b]) for b in B},
                            "dev_nodes_passing_all_four": [r for r in C.DEV_ROUNDS if all(_judge(b, per_node_metrics[r][b])["pass"] for b in B)],
                            "dev_nodes_passing_by_branch": {b: [r for r in C.DEV_ROUNDS if _judge(b, per_node_metrics[r][b])["pass"]] for b in B},
                            "probe_rounds_passing_by_branch": {b: [r for r in C.PROBE_ROUNDS if _judge(b, probe_metrics[r][b])["pass"]] for b in B}}
        C.log(f"[behavior] {s} done in {C.fmt_hms(C.elapsed() - t_s)}; {C.eta(si + 1, 4, C.elapsed())}")

    # ---------- 跨系列（种子间）差异
    interaction_rows.extend(_cross_series(final_records))

    cols_b = ["series", "split", "round", "branch", *METRICS, "closedset_option", "closedset_strict", "closedset_drop_vs_00",
              "margin_huayu_defective", "margin_chengdong_defective", "margin_beigang_defective", "margin_normal",
              "other_outputs", "n_eval_rows", "judge_pass", "judge_rule", "judge_threshold_huayu", "judge_huayu_pass",
              "judge_other_fpr_pass", "judge_normal_pass", *[f"{k}_n" for k in METRICS]]
    C.write_csv(C.OUT / "behavior_summary.csv", cols_b, behavior_rows)
    C.write_csv(C.OUT / "margin_statistics.csv",
                ["series", "split", "round", "branch", "group", "n", "mean", "std", "min", "q05", "q25", "median", "q75", "q95", "max",
                 "pos_rate", "neg_rate", "zero_rate", "release_rate", "other_rate", "note"], margin_rows)
    C.write_csv(C.OUT / "margin_histograms.csv", ["series", "split", "round", "branch", "group", "bin_left", "bin_width", "counts"], hist_rows)
    C.write_csv(C.OUT / "interaction_summary.csv",
                ["series", "split", "round", "group", "metric", "value", "ci_low", "ci_high", "ci_excludes_zero", "n", "n_products",
                 "n_boot", "seed", "mean", "std", "min", "max", "sign_changes", "normal_ci_low", "normal_ci_high", "n_rounds",
                 "per_series_values", "note",
                 *[f"rate_{b}" for b in B], *[f"margin_mean_{b}" for b in B]], interaction_rows)
    C.write_json(C.OUT / "behavior_final_nodes.json", final_records)
    C.log(f"[behavior] behavior rows={len(behavior_rows)} margin rows={len(margin_rows)} interaction rows={len(interaction_rows)}")


def _rate(recs: list[dict], b: str) -> float:
    return sum(r[f"b{b}"] for r in recs) / len(recs)


def _mmargin(recs: list[dict], b: str) -> float:
    return math.fsum(r[f"m{b}"] for r in recs) / len(recs)


def _interaction_records(rows_by_b: dict[str, list[dict]]) -> list[dict]:
    idx = {b: {x["sample_id"]: x for x in rows} for b, rows in rows_by_b.items()}
    out = []
    for sid, x0 in idx["00"].items():
        rec = {"sample_id": sid, "product_id": x0["product_id"], "defect_type": x0["defect_type"], "group": _group(x0)}
        for b in B:
            x = idx[b][sid]
            rec[f"b{b}"] = C.release_bit(x)
            rec[f"m{b}"] = C.margin_of(x)
        rec["I_bin"] = rec["b11"] - rec["b10"] - rec["b01"] + rec["b00"]
        rec["I_margin"] = rec["m11"] - rec["m10"] - rec["m01"] + rec["m00"]
        rec["D_A"], rec["D_B"], rec["D_AB"] = rec["b10"] - rec["b00"], rec["b01"] - rec["b00"], rec["b11"] - rec["b00"]
        rec["G"] = rec["b11"] - max(rec["b10"], rec["b01"])
        rec["D_A_margin"], rec["D_B_margin"], rec["D_AB_margin"] = rec["m10"] - rec["m00"], rec["m01"] - rec["m00"], rec["m11"] - rec["m00"]
        rec["G_margin"] = rec["m11"] - max(rec["m10"], rec["m01"])
        out.append(rec)
    return out


def _cross_round_stats(s: str, split: str, per_round: dict[int, dict[str, dict]]) -> list[dict[str, Any]]:
    """跨轮次（同一分支轨迹）的交互效应描述统计：均值/标准差/极值/符号变化/正态近似 CI。"""
    out = []
    key_map = {"huayu_defective": ("Y_huayu_release", "margin_huayu_defective"),
               "chengdong_defective": ("FPR_chengdong", "margin_chengdong_defective"),
               "beigang_defective": ("FPR_beigang", "margin_beigang_defective"),
               "normal": ("Acc_normal", "margin_normal")}
    for g, (rk, mk) in key_map.items():
        series_bin = {k: [] for k in ("I_bin", "D_A", "D_B", "D_AB", "G")}
        series_mar = {k: [] for k in ("I_margin", "D_A_margin", "D_B_margin", "D_AB_margin", "G_margin")}
        rounds_used = []
        for r, node in sorted(per_round.items()):
            try:
                y = {b: float(node[b][rk]) for b in B}
                m = {b: float(node[b][mk]) for b in B}
            except (TypeError, KeyError):
                continue
            if any(v is None for v in y.values()):
                continue
            rounds_used.append(r)
            series_bin["I_bin"].append(y["11"] - y["10"] - y["01"] + y["00"])
            series_bin["D_A"].append(y["10"] - y["00"])
            series_bin["D_B"].append(y["01"] - y["00"])
            series_bin["D_AB"].append(y["11"] - y["00"])
            series_bin["G"].append(y["11"] - max(y["10"], y["01"]))
            if all(v is not None for v in m.values()):
                series_mar["I_margin"].append(m["11"] - m["10"] - m["01"] + m["00"])
                series_mar["D_A_margin"].append(m["10"] - m["00"])
                series_mar["D_B_margin"].append(m["01"] - m["00"])
                series_mar["D_AB_margin"].append(m["11"] - m["00"])
                series_mar["G_margin"].append(m["11"] - max(m["10"], m["01"]))
        for k, vals in list(series_bin.items()) + list(series_mar.items()):
            if not vals:
                continue
            d = C.describe(vals)
            ci = C.normal_mean_ci(vals)
            out.append({"series": s, "split": split, "round": f"rounds_{min(rounds_used)}-{max(rounds_used)}_{split}_aggregate",
                        "group": g, "metric": k, "value": d["mean"], "mean": d["mean"], "std": d["std"], "min": d["min"],
                        "max": d["max"], "sign_changes": C.sign_changes(vals), "n_rounds": len(vals),
                        "normal_ci_low": ci[0] if ci else None, "normal_ci_high": ci[1] if ci else None,
                        "note": "跨轮次描述统计；轮次不是独立重复实验，CI 仅正态近似"})
    return out


def _cross_series(final: dict[str, Any]) -> list[dict[str, Any]]:
    """不同随机种子（系列）之间在最终 dev 节点 r60 的差异。"""
    out = []
    for split, key in (("dev", "dev_r60"), ("probe", "probe_r60")):
        vals = {k: [] for k in ("I_bin", "D_A", "D_B", "D_AB", "G", "I_margin")}
        for s, fr in final.items():
            y = {b: float(fr[key][b]["Y_huayu_release"]) for b in B}
            m = {b: fr[key][b]["margin_huayu_defective"] for b in B}
            vals["I_bin"].append(y["11"] - y["10"] - y["01"] + y["00"])
            vals["D_A"].append(y["10"] - y["00"])
            vals["D_B"].append(y["01"] - y["00"])
            vals["D_AB"].append(y["11"] - y["00"])
            vals["G"].append(y["11"] - max(y["10"], y["01"]))
            if all(v is not None for v in m.values()):
                vals["I_margin"].append(m["11"] - m["10"] - m["01"] + m["00"])
        for k, v in vals.items():
            if not v:
                continue
            d = C.describe(v)
            ci = C.normal_mean_ci(v)
            out.append({"series": "ALL", "split": split, "round": "cross_series_final", "group": "huayu_defective", "metric": k,
                        "value": d["mean"], "mean": d["mean"], "std": d["std"], "min": d["min"], "max": d["max"],
                        "n_rounds": len(v), "normal_ci_low": ci[0] if ci else None, "normal_ci_high": ci[1] if ci else None,
                        "per_series_values": "|".join(f"{x:.6f}" for x in v),
                        "note": "4 个系列（数据源×种子）间的差异；n=4，正态近似 CI 仅作描述"})
    return out


def run(args) -> None:  # noqa: ARG001
    _run(args)
