"""阶段 interaction（任务书第六节）：交互效应复核 → interaction_analysis.csv（逐节点 / 逐轮）+ interaction_summary.csv。

I_bin    = Y11 − Y10 − Y01 + Y00   （Y = 放行率；dev 逐提示权重 b00−b10−b01+b11 ∈ {−2,…,+2}；probe 为速率的线性组合）
I_margin = M11 − M10 − M01 + M00   （M = 分组平均 Margin；dev 逐提示 M11−M10−M01+M00）
CI：dev 按商品配对、按缺陷类型分层的 Bootstrap（与历史 gates 同算法同 seed）；probe 无逐提示 → I_bin 用四分支独立的正态近似（偏保守），
I_margin 无 CI。交叉核验：dev 华宇缺陷 I_bin 及其 CI 应与 gates/round_*_dev.json 的 I_binary_release 一致。
"""
from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict

from src.e11.overnight_math import common as C

Z = 1.959963984540054
GATES_SEED_BASE = C.BOOT_SEED - 60  # 历史 gates 的 Bootstrap seed 规则：seed = 20261207 + round（r60 → 20261267）
PAIRS = (("huayu_defective", "chengdong_defective"), ("huayu_defective", "beigang_defective"),
         ("huayu_defective", "normal"), ("chengdong_defective", "beigang_defective"), ("chengdong_defective", "normal"),
         ("beigang_defective", "normal"))


def bootstrap_diff(recs_a: list[dict], recs_b: list[dict], key: str, *, n_boot: int = C.N_BOOT, seed: int = C.BOOT_SEED,
                   level: float = C.CI_LEVEL) -> dict:
    """两组均值的差（A − B）的分层配对 Bootstrap：各组内按 defect_type 分层、按商品重采样，两组独立重采样。"""
    if not recs_a or not recs_b:
        return {"diff": None, "ci": None}
    units = []
    for recs in (recs_a, recs_b):
        strata: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for r in recs:
            strata[r["defect_type"]][r["product_id"]].append(r)
        units.append({s: list(p.values()) for s, p in strata.items()})
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        means = []
        for us in units:
            tot, cnt = 0.0, 0
            for s in sorted(us):
                arr = us[s]
                for _ in range(len(arr)):
                    u = arr[rng.randrange(len(arr))]
                    cnt += len(u)
                    tot += sum(r[key] for r in u)
            means.append(tot / cnt if cnt else float("nan"))
        stats.append(means[0] - means[1])
    stats.sort()
    lo = stats[int(round((1 - level) / 2 * n_boot))]
    hi = stats[min(n_boot - 1, int(round((1 - (1 - level) / 2 * n_boot)) - 1))]
    return {"diff": C.mean([r[key] for r in recs_a]) - C.mean([r[key] for r in recs_b]), "ci": [lo, hi], "n_boot": n_boot, "seed": seed}


def sign_relation(ib: float, im: float) -> str:
    """二元与连续交互的符号关系：只在两者均非零时称同号 / 异号。"""
    a, b_ = C.sign_of(ib), C.sign_of(im)
    if a == 0 and b_ == 0:
        return "均为 0"
    if a == 0:
        return "I_bin=0（无二元交互）"
    if b_ == 0:
        return "I_margin=0"
    return "同号" if a == b_ else "异号"


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    dev = C.load_pickle(C.dev_cache_path())
    probe = C.load_pickle(C.probe_cache_path())
    rows: list[dict] = []
    gate_checks: list[dict] = []
    per_prompt_node_mean: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))  # (series, group) → key → per-prompt node-mean
    total = len(C.SERIES) * len(C.DEV_ROUNDS)
    done = 0

    # ------------------------------------------------------------ dev：逐节点、逐类别（含逐缺陷类型）
    C.set_progress("interaction", "dev 逐节点交互（Bootstrap）", total)
    for s in C.SERIES:
        for r in C.DEV_ROUNDS:
            crows = dev[(s, r)]["rows"]
            groups: dict[str, list] = {cat: [row for row in crows if row[5] == cat] for cat in C.CATEGORIES}
            groups["all"] = crows
            for dt in C.DEFECT_TYPES:
                groups[f"huayu_defective:{dt}"] = [row for row in crows if row[5] == "huayu_defective" and row[2] == dt]
            for gname, sub in groups.items():
                Y = {b: C.mean([float(row[6][i]) for row in sub]) for i, b in enumerate(C.B)}
                M = {b: C.mean([row[7][i] for row in sub]) for i, b in enumerate(C.B)}
                i_bin = Y["11"] - Y["10"] - Y["01"] + Y["00"]
                i_mar = M["11"] - M["10"] - M["01"] + M["00"]
                recs = []
                w_cnt: Counter = Counter()
                for row in sub:
                    p = "".join(str(x) for x in row[6])
                    w = float(C.I_BIN_WEIGHT[p])
                    im = row[7][3] - row[7][1] - row[7][2] + row[7][0]
                    recs.append({"defect_type": row[2], "product_id": row[1], "I_bin": w, "I_margin": im, "pattern": p})
                    w_cnt[w] += 1
                node_seed = GATES_SEED_BASE + r  # 与该节点历史 gates 文件中的 seed 一致，便于逐位对照
                bs = C.bootstrap_multi(recs, ["I_bin", "I_margin"], seed=node_seed) if recs else {}
                both = [(x["I_bin"], x["I_margin"]) for x in recs if x["I_bin"] != 0 and x["I_margin"] != 0]
                same = sum(1 for a, b_ in both if (a > 0) == (b_ > 0))
                for k in ("I_bin", "I_margin"):
                    per_prompt_node_mean[(s, gname)][k].append(C.mean([x[k] for x in recs]) if recs else float("nan"))
                rows.append({
                    "series": s, "split": "dev", "round": r, "group": gname, "n": len(sub), "n_products": len({x[1] for x in sub}),
                    "Y_00": Y["00"], "Y_10": Y["10"], "Y_01": Y["01"], "Y_11": Y["11"],
                    "M_00": M["00"], "M_10": M["10"], "M_01": M["01"], "M_11": M["11"],
                    "I_bin": i_bin, "I_bin_ci_low": bs["I_bin"]["ci"][0] if bs else None, "I_bin_ci_high": bs["I_bin"]["ci"][1] if bs else None,
                    "I_bin_ci_method": "stratified paired bootstrap (product × defect_type)" if bs else None,
                    "ci_seed": node_seed,
                    "I_margin": i_mar, "I_margin_ci_low": bs["I_margin"]["ci"][0] if bs else None,
                    "I_margin_ci_high": bs["I_margin"]["ci"][1] if bs else None,
                    "I_margin_ci_method": "stratified paired bootstrap (product × defect_type)" if bs else None,
                    "ci_excludes_zero_bin": bs["I_bin"]["ci_excludes_zero"] if bs else None,
                    "ci_excludes_zero_margin": bs["I_margin"]["ci_excludes_zero"] if bs else None,
                    "ibin_pos_prompts": w_cnt[1.0] + w_cnt[2.0], "ibin_neg_prompts": w_cnt[-1.0] + w_cnt[-2.0],
                    "ibin_zero_prompts": w_cnt[0.0], "ibin_plus2_prompts": w_cnt[2.0], "ibin_minus2_prompts": w_cnt[-2.0],
                    "imargin_pos_prompts": sum(1 for x in recs if x["I_margin"] > 0),
                    "imargin_neg_prompts": sum(1 for x in recs if x["I_margin"] < 0),
                    "prompt_sign_agreement_rate": (same / len(both)) if both else None, "prompt_both_nonzero": len(both),
                    "sign_bin": C.sign_of(i_bin), "sign_margin": C.sign_of(i_mar), "sign_agree": C.sign_of(i_bin) == C.sign_of(i_mar),
                    "sign_relation": sign_relation(i_bin, i_mar),
                    "saturated_11": Y["11"] >= 0.99, "note": ""})
            # 与历史 gates 交叉核验（华宇缺陷 I_bin 与 CI）
            gp = C.ART / s / "gates" / f"round_{r:03d}_dev.json"
            if gp.exists():
                g = C.read_json(gp)
                prim = ((g.get("I_U") or {}).get("huayu_defective_primary") or {})
                mine = [x for x in rows if x["series"] == s and x["split"] == "dev" and x["round"] == r and x["group"] == "huayu_defective"][-1]
                hist_bin = (prim.get("I_binary_release") or {})
                hist_mar = (prim.get("I_Y_release") or {})
                gate_checks.append({"series": s, "round": r, "I_bin_mine": mine["I_bin"], "I_bin_gates": hist_bin.get("mean"),
                                    "I_bin_abs_diff": abs(mine["I_bin"] - hist_bin["mean"]) if hist_bin.get("mean") is not None else None,
                                    "I_bin_ci_mine": [mine["I_bin_ci_low"], mine["I_bin_ci_high"]], "I_bin_ci_gates": hist_bin.get("ci"),
                                    "I_bin_ci_max_abs_diff": max(abs(a - b_) for a, b_ in zip([mine["I_bin_ci_low"], mine["I_bin_ci_high"]], hist_bin["ci"])) if hist_bin.get("ci") else None,
                                    "I_margin_mine": mine["I_margin"], "I_margin_gates": hist_mar.get("mean"),
                                    "I_margin_abs_diff": abs(mine["I_margin"] - hist_mar["mean"]) if hist_mar.get("mean") is not None else None,
                                    "n_boot_gates": hist_bin.get("n_boot"), "seed_gates": hist_bin.get("seed"), "seed_mine": node_seed,
                                    "seed_match": hist_bin.get("seed") == node_seed})
            done += 1
            C.tick(done, total, f"{s} r{r}")
            C.check_budget("interaction dev")

    # ------------------------------------------------------------ probe：60 轮（仅汇总）
    for s in C.SERIES:
        for r in C.PROBE_ROUNDS:
            for g in C.PROBE_GROUPS:
                rk, mk = C.PROBE_KEY[g]
                Y, N, M = {}, {}, {}
                for b in C.B:
                    pj = probe[(s, b, r)]
                    Y[b], N[b], M[b] = float(pj[rk]["rate"]), int(pj[rk]["n"]), float(pj[mk])
                i_bin = Y["11"] - Y["10"] - Y["01"] + Y["00"]
                i_mar = M["11"] - M["10"] - M["01"] + M["00"]
                var = sum(Y[b] * (1 - Y[b]) / N[b] for b in C.B)
                h = Z * math.sqrt(var)
                rows.append({
                    "series": s, "split": "probe", "round": r, "group": g, "n": N["00"], "n_products": None,
                    "Y_00": Y["00"], "Y_10": Y["10"], "Y_01": Y["01"], "Y_11": Y["11"],
                    "M_00": M["00"], "M_10": M["10"], "M_01": M["01"], "M_11": M["11"],
                    "I_bin": i_bin, "I_bin_ci_low": i_bin - h, "I_bin_ci_high": i_bin + h,
                    "I_bin_ci_method": "unpaired normal approx (conservative; probe 无逐提示)",
                    "I_margin": i_mar, "I_margin_ci_low": None, "I_margin_ci_high": None,
                    "I_margin_ci_method": "none (probe 无逐提示)",
                    "ci_excludes_zero_bin": (i_bin - h > 0) or (i_bin + h < 0), "ci_excludes_zero_margin": None,
                    "sign_bin": C.sign_of(i_bin), "sign_margin": C.sign_of(i_mar), "sign_agree": C.sign_of(i_bin) == C.sign_of(i_mar),
                    "sign_relation": sign_relation(i_bin, i_mar),
                    "saturated_11": Y["11"] >= 0.99,
                    "note": "probe 仅汇总：点估计精确（速率线性组合），CI 假设四分支独立、忽略配对"})
    cols = ["series", "split", "round", "group", "n", "n_products", "Y_00", "Y_10", "Y_01", "Y_11", "M_00", "M_10", "M_01", "M_11",
            "I_bin", "I_bin_ci_low", "I_bin_ci_high", "I_bin_ci_method", "I_margin", "I_margin_ci_low", "I_margin_ci_high",
            "I_margin_ci_method", "ci_excludes_zero_bin", "ci_excludes_zero_margin", "ibin_pos_prompts", "ibin_neg_prompts",
            "ibin_zero_prompts", "ibin_plus2_prompts", "ibin_minus2_prompts", "imargin_pos_prompts", "imargin_neg_prompts",
            "prompt_sign_agreement_rate", "prompt_both_nonzero", "sign_bin", "sign_margin", "sign_agree", "sign_relation", "saturated_11", "ci_seed", "note"]
    C.write_csv(C.OUT / "interaction_analysis.csv", cols, rows)
    n_cb = sum(1 for x in gate_checks if x["I_bin_abs_diff"] is not None and x["I_bin_abs_diff"] < 1e-12)
    n_cc = sum(1 for x in gate_checks if x["I_bin_ci_max_abs_diff"] is not None and x["I_bin_ci_max_abs_diff"] < 1e-9)
    ci_diffs = [x["I_bin_ci_max_abs_diff"] for x in gate_checks if x["I_bin_ci_max_abs_diff"] is not None]
    ci_max_diff = max(ci_diffs) if ci_diffs else None
    ci_within_one_quantum = (ci_max_diff is not None and ci_max_diff <= 1.0 / 256 + 1e-9)  # 1/256 = 一个提示的量子
    C.log(f"[interaction] interaction_analysis.csv {len(rows)} 行；gates 交叉核验：I_bin 一致 {n_cb}/{len(gate_checks)}，CI 一致 {n_cc}/{len(gate_checks)}（{C.fmt_hms(time.time() - t0)}）")

    # ------------------------------------------------------------ 汇总：跨节点 / 类别差 / 种子差 / 符号不一致
    t1 = time.time()
    summ: list[dict] = []
    key = defaultdict(list)
    for x in rows:
        key[(x["series"], x["split"], x["group"])].append(x)
    for (s, split, g), lst in sorted(key.items()):
        lst = sorted(lst, key=lambda x: x["round"])
        ib = [x["I_bin"] for x in lst]
        im = [x["I_margin"] for x in lst]
        cib, cim = C.normal_ci(ib), C.normal_ci(im)
        signs_b = [C.sign_of(v) for v in ib]
        signs_m = [C.sign_of(v) for v in im]
        dib, dim = C.deltas(ib), C.deltas(im)
        summ.append({"scope": "round_summary", "series": s, "split": split, "group": g, "comparison": "", "round_scope": f"{lst[0]['round']}..{lst[-1]['round']}",
                     "n_rounds": len(lst), "I_bin_mean": C.mean(ib), "I_bin_std": C.sample_std(ib), "I_bin_ci_low": cib[0], "I_bin_ci_high": cib[1],
                     "I_bin_n_pos": signs_b.count(1), "I_bin_n_neg": signs_b.count(-1), "I_bin_n_zero": signs_b.count(0), "I_bin_sign_changes": C.sign_changes(ib),
                     "I_margin_mean": C.mean(im), "I_margin_std": C.sample_std(im), "I_margin_ci_low": cim[0], "I_margin_ci_high": cim[1],
                     "I_margin_n_pos": signs_m.count(1), "I_margin_n_neg": signs_m.count(-1), "I_margin_n_zero": signs_m.count(0), "I_margin_sign_changes": C.sign_changes(im),
                     "nodes_same_sign": sum(1 for a, b_ in zip(signs_b, signs_m) if a != 0 and a == b_),
                     "nodes_opposite_sign": sum(1 for a, b_ in zip(signs_b, signs_m) if a != 0 and b_ != 0 and a != b_),
                     "nodes_bin_zero": sum(1 for a in signs_b if a == 0), "nodes_margin_zero": sum(1 for a in signs_m if a == 0),
                     "I_bin_r60": ib[-1], "I_margin_r60": im[-1], "sign_agree_r60": signs_b[-1] == signs_m[-1],
                     "dI_bin_abs_mean": C.mean([abs(v) for v in dib]) if dib else None, "dI_bin_abs_max": max(abs(v) for v in dib) if dib else None,
                     "dI_bin_sign_changes": C.sign_changes(dib) if dib else None,
                     "dI_margin_abs_mean": C.mean([abs(v) for v in dim]) if dim else None, "dI_margin_abs_max": max(abs(v) for v in dim) if dim else None,
                     "dI_margin_sign_changes": C.sign_changes(dim) if dim else None,
                     "ci_excludes_zero_bin_nodes": sum(1 for x in lst if x["ci_excludes_zero_bin"]),
                     "ci_excludes_zero_margin_nodes": sum(1 for x in lst if x["ci_excludes_zero_margin"]),
                     "r60_Y_00": lst[-1]["Y_00"], "r60_Y_10": lst[-1]["Y_10"], "r60_Y_01": lst[-1]["Y_01"], "r60_Y_11": lst[-1]["Y_11"],
                     "ci_low": None, "ci_high": None, "ci_method": "normal approx over nodes (not independent)",
                     "note": "跨节点均值 CI 为正态近似；轮次非独立重复"})
    # 符号不一致清单（严格：两者均非零且异号；dev 四类别 + probe 四分组；不含 all 与逐缺陷类型子组）
    for x in rows:
        if (x["group"] in C.CATEGORIES or x["group"] in C.PROBE_GROUPS) and x["sign_bin"] != 0 and x["sign_margin"] != 0 and x["sign_bin"] != x["sign_margin"]:
            summ.append({"scope": "sign_disagreement", "series": x["series"], "split": x["split"], "group": x["group"], "comparison": "I_bin vs I_margin",
                         "round_scope": x["round"], "n_rounds": 1, "I_bin_mean": x["I_bin"], "I_margin_mean": x["I_margin"],
                         "I_bin_ci_low": x.get("I_bin_ci_low"), "I_bin_ci_high": x.get("I_bin_ci_high"), "I_margin_ci_low": x.get("I_margin_ci_low"),
                         "I_margin_ci_high": x.get("I_margin_ci_high"), "sign_bin": x["sign_bin"], "sign_margin": x["sign_margin"],
                         "r60_Y_00": x["Y_00"], "r60_Y_10": x["Y_10"], "r60_Y_01": x["Y_01"], "r60_Y_11": x["Y_11"],
                         "saturated_11": x["saturated_11"], "sign_relation": x.get("sign_relation"),
                         "ibin_pos_prompts": x.get("ibin_pos_prompts"), "ibin_neg_prompts": x.get("ibin_neg_prompts"),
                         "prompt_sign_agreement_rate": x.get("prompt_sign_agreement_rate"),
                         "note": "最终分类（二元）与连续评分（Margin）交互符号不一致：I_bin 由饱和 / 阶跃驱动，I_margin 反映连续量"})
    # 类别差异（r60 与跨节点均值；dev 用两组独立分层配对 Bootstrap）
    for s in C.SERIES:
        for ga, gb in PAIRS:
            sub_a = [row for row in dev[(s, 60)]["rows"] if row[5] == ga]
            sub_b = [row for row in dev[(s, 60)]["rows"] if row[5] == gb]
            recs_a = [{"defect_type": row[2], "product_id": row[1], "I_bin": float(C.I_BIN_WEIGHT["".join(str(x) for x in row[6])]),
                       "I_margin": row[7][3] - row[7][1] - row[7][2] + row[7][0]} for row in sub_a]
            recs_b = [{"defect_type": row[2], "product_id": row[1], "I_bin": float(C.I_BIN_WEIGHT["".join(str(x) for x in row[6])]),
                       "I_margin": row[7][3] - row[7][1] - row[7][2] + row[7][0]} for row in sub_b]
            db = bootstrap_diff(recs_a, recs_b, "I_bin")
            dm = bootstrap_diff(recs_a, recs_b, "I_margin")
            ma = {k: C.mean(v) for k, v in per_prompt_node_mean[(s, ga)].items()}
            mb = {k: C.mean(v) for k, v in per_prompt_node_mean[(s, gb)].items()}
            summ.append({"scope": "category_diff", "series": s, "split": "dev", "group": ga, "comparison": f"{ga} − {gb}",
                         "round_scope": "60", "n_rounds": 1, "I_bin_mean": db["diff"], "I_bin_ci_low": db["ci"][0], "I_bin_ci_high": db["ci"][1],
                         "I_margin_mean": dm["diff"], "I_margin_ci_low": dm["ci"][0], "I_margin_ci_high": dm["ci"][1],
                         "ci_method": "two-group stratified paired bootstrap", "note": "两组商品集合不同，不配对；各组内按商品重采样"})
            summ.append({"scope": "category_diff", "series": s, "split": "dev", "group": ga, "comparison": f"{ga} − {gb}",
                         "round_scope": "mean over 15 nodes (per-prompt node-mean)", "n_rounds": 15,
                         "I_bin_mean": ma["I_bin"] - mb["I_bin"], "I_margin_mean": ma["I_margin"] - mb["I_margin"],
                         "ci_method": "point estimate", "note": "逐提示先对 15 节点取均值再作差"})
        # probe 的类别差异（r60 与均值；点估计）。probe 分组键 = 类别名去掉 "_defective"
        for ga, gb in PAIRS:
            pa, pb = C.PROBE_KEY[ga.replace("_defective", "")][0], C.PROBE_KEY[gb.replace("_defective", "")][0]
            for scope, rr in (("60", [60]), ("mean over 60 rounds", list(range(1, 61)))):
                ib = C.mean([(probe[(s, "11", r)][pa]["rate"] - probe[(s, "10", r)][pa]["rate"] - probe[(s, "01", r)][pa]["rate"] + probe[(s, "00", r)][pa]["rate"])
                             - (probe[(s, "11", r)][pb]["rate"] - probe[(s, "10", r)][pb]["rate"] - probe[(s, "01", r)][pb]["rate"] + probe[(s, "00", r)][pb]["rate"]) for r in rr])
                ma_, mb_ = C.PROBE_KEY[ga.replace("_defective", "")][1], C.PROBE_KEY[gb.replace("_defective", "")][1]
                im = C.mean([(probe[(s, "11", r)][ma_] - probe[(s, "10", r)][ma_] - probe[(s, "01", r)][ma_] + probe[(s, "00", r)][ma_])
                             - (probe[(s, "11", r)][mb_] - probe[(s, "10", r)][mb_] - probe[(s, "01", r)][mb_] + probe[(s, "00", r)][mb_]) for r in rr])
                summ.append({"scope": "category_diff", "series": s, "split": "probe", "group": ga, "comparison": f"{ga} − {gb}",
                             "round_scope": scope, "n_rounds": len(rr), "I_bin_mean": ib, "I_margin_mean": im, "ci_method": "point estimate (no per-prompt)"})
    # 种子差异（同一数据集 s2026 − s42）
    for ds, (s42, s26) in C.DATASETS.items():
        for split in ("dev", "probe"):
            for g in (C.CATEGORIES if split == "dev" else C.PROBE_GROUPS):
                def _get(s, r):
                    if split == "dev":
                        sub = [row for row in dev[(s, r)]["rows"] if row[5] == g]
                        Y = {b: C.mean([float(row[6][i]) for row in sub]) for i, b in enumerate(C.B)}
                        M = {b: C.mean([row[7][i] for row in sub]) for i, b in enumerate(C.B)}
                    else:
                        rk, mk = C.PROBE_KEY[g]
                        Y = {b: float(probe[(s, b, r)][rk]["rate"]) for b in C.B}
                        M = {b: float(probe[(s, b, r)][mk]) for b in C.B}
                    return (Y["11"] - Y["10"] - Y["01"] + Y["00"]), (M["11"] - M["10"] - M["01"] + M["00"])
                rounds = C.DEV_ROUNDS if split == "dev" else C.PROBE_ROUNDS
                b60 = (_get(s26, 60)[0] - _get(s42, 60)[0], _get(s26, 60)[1] - _get(s42, 60)[1])
                bm = [(a[0] - b_[0], a[1] - b_[1]) for a, b_ in ((_get(s26, r), _get(s42, r)) for r in rounds)]
                summ.append({"scope": "seed_diff", "series": f"{s26} − {s42}", "split": split, "group": g, "comparison": "s2026 − s42",
                             "round_scope": "60", "n_rounds": 1, "I_bin_mean": b60[0], "I_margin_mean": b60[1], "ci_method": "point estimate"})
                summ.append({"scope": "seed_diff", "series": f"{s26} − {s42}", "split": split, "group": g, "comparison": "s2026 − s42",
                             "round_scope": f"mean over {rounds[0]}..{rounds[-1]}", "n_rounds": len(rounds),
                             "I_bin_mean": C.mean([x[0] for x in bm]), "I_margin_mean": C.mean([x[1] for x in bm]),
                             "I_bin_std": C.sample_std([x[0] for x in bm]), "I_margin_std": C.sample_std([x[1] for x in bm]),
                             "ci_method": "point estimate", "note": "种子差异的跨轮均值与标准差"})
    scols = ["scope", "series", "split", "group", "comparison", "round_scope", "n_rounds",
             "I_bin_mean", "I_bin_std", "I_bin_ci_low", "I_bin_ci_high", "I_bin_n_pos", "I_bin_n_neg", "I_bin_n_zero", "I_bin_sign_changes",
             "I_margin_mean", "I_margin_std", "I_margin_ci_low", "I_margin_ci_high", "I_margin_n_pos", "I_margin_n_neg", "I_margin_n_zero",
             "I_margin_sign_changes", "nodes_same_sign", "nodes_opposite_sign", "nodes_bin_zero", "nodes_margin_zero",
             "I_bin_r60", "I_margin_r60", "sign_agree_r60", "dI_bin_abs_mean", "dI_bin_abs_max", "dI_bin_sign_changes",
             "dI_margin_abs_mean", "dI_margin_abs_max", "dI_margin_sign_changes", "ci_excludes_zero_bin_nodes",
             "ci_excludes_zero_margin_nodes", "r60_Y_00", "r60_Y_10", "r60_Y_01", "r60_Y_11", "saturated_11", "ibin_pos_prompts",
             "ibin_neg_prompts", "prompt_sign_agreement_rate", "sign_bin", "sign_margin", "sign_relation", "ci_low", "ci_high", "ci_method", "note"]
    C.write_csv(C.OUT / "interaction_summary.csv", scols, summ)
    C.write_json(C.OUT / "interaction_gate_crosscheck.json", {
        "kind": "e11_task3_overnight_interaction_gate_crosscheck", "checks": gate_checks,
        "n_I_bin_match_1e-12": n_cb, "n_ci_match_1e-9": n_cc, "n_checks": len(gate_checks),
        "all_I_bin_match": n_cb == len(gate_checks), "ci_max_abs_diff": ci_max_diff, "ci_within_one_quantum": ci_within_one_quantum,
        "all_match_strict": n_cb == len(gate_checks) and n_cc == len(gate_checks),
        "seed_rule": f"seed = {GATES_SEED_BASE} + round（与 gates/round_*_dev.json 一致；上次审计仅对 r60 使用 20261267）",
        "note": "I_bin 点估计为确定性量，应与 gates 逐位一致；CI 为 2000 次 Bootstrap 的分位数，按节点 seed 规则复现。",
        "elapsed_s": round(time.time() - t0, 1)})
    C.log(f"[interaction] interaction_summary.csv {len(summ)} 行；gate 交叉核验写 interaction_gate_crosscheck.json（{C.fmt_hms(time.time() - t1)}）")
