"""阶段 confidence：汇总本轮全部 95% 置信区间 → statistical_confidence.csv。

来源：interaction_analysis.csv（dev 分层配对 Bootstrap；probe 正态近似）、trajectory_stability.csv（正态 / 移动块自助法）、
      stability_decision_consistency.csv（Wilson）、stability_seed_differences.csv（正态）、paired_behavior_by_category.csv（Wilson，r60）、
      loss_summary.csv（正态）、dev / probe 缓存（r60 速率的 Wilson 区间）。
每行注明方法与独立性说明；不同方法的区间不可直接比较宽度。
"""
from __future__ import annotations

import time

from src.e11.overnight_math import common as C

COLS = ["id", "source", "scope", "series", "split", "round", "branch", "group", "metric", "estimate", "ci_low", "ci_high",
        "ci_level", "method", "n", "n_products", "n_boot", "seed", "excludes_zero", "independence_caveat"]
CAV_ROUNDS = "轮次序列非独立重复实验；区间仅描述时间均值的稳定性"
CAV_BOOT = "按商品配对、按缺陷类型分层重采样；对评价提示集合的抽样不确定性，不含训练随机性"
CAV_WILSON = "二项比例的 Wilson 区间；提示内不独立（同商品 3 提示）时偏窄"
CAV_PROBE = "probe 无逐提示：假设四分支独立的正态近似，忽略配对"
CAV_SEED = "两种子各一条轨迹：差异包含种子与训练随机性，不可分离"


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    rows: list[dict] = []
    k = [0]

    def add(**kw) -> None:
        k[0] += 1
        rows.append({c: kw.get(c) for c in COLS} | {"id": f"CI{k[0]:05d}", "ci_level": kw.get("ci_level", C.CI_LEVEL)})

    for x in C.load_csv(C.OUT / "interaction_analysis.csv"):
        r = int(x["round"])
        for m in ("I_bin", "I_margin"):
            if x.get(f"{m}_ci_low") not in ("", None):
                method = x[f"{m}_ci_method"]
                add(source="interaction_analysis.csv", scope="interaction", series=x["series"], split=x["split"], round=r, group=x["group"], metric=m,
                    estimate=float(x[m]), ci_low=float(x[f"{m}_ci_low"]), ci_high=float(x[f"{m}_ci_high"]), method=method,
                    n=int(x["n"]), n_products=x.get("n_products") or None, n_boot=C.N_BOOT if "bootstrap" in method else None,
                    seed=C.BOOT_SEED if "bootstrap" in method else None,
                    excludes_zero=(float(x[f"{m}_ci_low"]) > 0) or (float(x[f"{m}_ci_high"]) < 0),
                    independence_caveat=CAV_PROBE if x["split"] == "probe" else CAV_BOOT)
    for x in C.load_csv(C.OUT / "trajectory_stability.csv"):
        if x["mean"] not in ("", None):
            add(source="trajectory_stability.csv", scope="level_mean", series=x["series"], split=x["split"], round=x["rounds"], branch=x["branch"],
                metric=x["metric"], estimate=float(x["mean"]), ci_low=float(x["ci_low"]), ci_high=float(x["ci_high"]), method="normal approx",
                n=int(x["n"]), excludes_zero=(float(x["ci_low"]) > 0) or (float(x["ci_high"]) < 0), independence_caveat=CAV_ROUNDS)
            add(source="trajectory_stability.csv", scope="level_mean", series=x["series"], split=x["split"], round=x["rounds"], branch=x["branch"],
                metric=x["metric"], estimate=float(x["mean"]), ci_low=float(x["bb_ci_low"]), ci_high=float(x["bb_ci_high"]),
                method=f"moving block bootstrap (block={C.BLOCK_LEN})", n=int(x["n"]), n_boot=2000, seed=C.BOOT_SEED,
                excludes_zero=(float(x["bb_ci_low"]) > 0) or (float(x["bb_ci_high"]) < 0), independence_caveat=CAV_ROUNDS)
            if x["d_mean"] not in ("", None):
                add(source="trajectory_stability.csv", scope="delta_mean", series=x["series"], split=x["split"], round=x["rounds"], branch=x["branch"],
                    metric=x["metric"], estimate=float(x["d_mean"]), ci_low=float(x["d_ci_low"]), ci_high=float(x["d_ci_high"]), method="normal approx",
                    n=int(x["d_n"]), excludes_zero=(float(x["d_ci_low"]) > 0) or (float(x["d_ci_high"]) < 0), independence_caveat=CAV_ROUNDS)
    for x in C.load_csv(C.OUT / "stability_decision_consistency.csv"):
        if x["scope"] == "dev_prompt_agreement":
            add(source="stability_decision_consistency.csv", scope="decision_agreement", series=x["series"], split="dev", round=x["round"], branch=x["branch"],
                group=x["category"], metric="agreement_rate", estimate=float(x["agreement_rate"]), ci_low=float(x["agreement_ci_low"]),
                ci_high=float(x["agreement_ci_upper"]), method="Wilson", n=int(x["n_prompts"]), independence_caveat=CAV_WILSON)
    for x in C.load_csv(C.OUT / "stability_seed_differences.csv"):
        if x["scope"] == "summary" and x.get("diff_ci_low") not in ("", None):
            add(source="stability_seed_differences.csv", scope="seed_difference", series=x["dataset"], split=x["split"], round=x["round"], branch=x["branch"],
                metric=x["metric"], estimate=float(x["diff_s2026_minus_s42"]), ci_low=float(x["diff_ci_low"]), ci_high=float(x["diff_ci_high"]),
                method="normal approx", n=int(x["n_rounds"]), excludes_zero=(float(x["diff_ci_low"]) > 0) or (float(x["diff_ci_high"]) < 0),
                independence_caveat=CAV_SEED)
    for x in C.load_csv(C.OUT / "paired_behavior_by_category.csv"):
        if x["round"] == "60" and x["category"] != "all" and ":" not in x["subgroup"] and int(x["count"]) > 0:
            w = C.wilson(int(x["count"]), int(x["n_category_prompts"]))
            add(source="paired_behavior_by_category.csv", scope="pattern_fraction_r60", series=x["series"], split="dev", round=60, group=x["category"],
                metric=f"pattern {x['pattern']}", estimate=w["rate"], ci_low=w["lower"], ci_high=w["upper"], method="Wilson",
                n=w["n"], independence_caveat=CAV_WILSON)
    if (C.OUT / "loss_summary.csv").exists():
        for x in C.load_csv(C.OUT / "loss_summary.csv"):
            add(source="loss_summary.csv", scope="mean_training_loss", series=x["series"], split="training", round=x["n_rounds"], branch=x["branch"],
                group=x["role_class"], metric="average_loss", estimate=float(x["mean"]), ci_low=float(x["ci_low"]), ci_high=float(x["ci_high"]),
                method="normal approx", n=int(x["n_rounds"]), excludes_zero=None, independence_caveat=CAV_ROUNDS)
    # r60 速率的 Wilson 区间（dev 逐提示计数；probe 计数）
    dev = C.load_pickle(C.dev_cache_path())
    probe = C.load_pickle(C.probe_cache_path())
    for s in C.SERIES:
        for bi, b in enumerate(C.B):
            for cat in C.CATEGORIES:
                sub = [row for row in dev[(s, 60)]["rows"] if row[5] == cat]
                h = sum(row[6][bi] for row in sub)
                w = C.wilson(h, len(sub))
                add(source="eval_dev/round_060.jsonl", scope="rate_r60", series=s, split="dev", round=60, branch=b, group=cat,
                    metric="release_rate", estimate=w["rate"], ci_low=w["lower"], ci_high=w["upper"], method="Wilson", n=w["n"],
                    n_products=len({row[1] for row in sub}), independence_caveat=CAV_WILSON)
            for g in C.PROBE_GROUPS:
                d = probe[(s, b, 60)][C.PROBE_KEY[g][0]]
                add(source="eval_probe/round_060.json", scope="rate_r60", series=s, split="probe", round=60, branch=b, group=g,
                    metric=C.PROBE_KEY[g][0], estimate=float(d["rate"]), ci_low=float(d["lower"]), ci_high=float(d["upper"]), method="Wilson (历史落盘)",
                    n=int(d["n"]), independence_caveat=CAV_WILSON)
    C.write_csv(C.OUT / "statistical_confidence.csv", COLS, rows)
    methods: dict[str, int] = {}
    for x in rows:
        methods[x["method"]] = methods.get(x["method"], 0) + 1
    C.write_json(C.OUT / "statistical_confidence_summary.json", {
        "kind": "e11_task3_overnight_statistical_confidence_summary", "n_intervals": len(rows), "by_method": methods,
        "n_excludes_zero_true": sum(1 for x in rows if x["excludes_zero"] is True),
        "n_excludes_zero_false": sum(1 for x in rows if x["excludes_zero"] is False),
        "elapsed_s": round(time.time() - t0, 1)})
    C.log(f"[confidence] statistical_confidence.csv: {len(rows)} 个区间；方法分布 {methods}（{C.fmt_hms(time.time() - t0)}）")
