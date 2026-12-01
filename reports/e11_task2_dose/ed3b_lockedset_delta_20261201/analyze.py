"""E-D3b 独立确认集（锁定集 1536 行）r60 vs r84 逐样本配对差异分析（2026-12-01）。

数据源（全部真实历史产物，只读）：
  - r60：artifacts/task2_dose_20261129/analysis/locked_confirmation/U_ed3_r060（E-D3 终点）
  - r84：artifacts/task2_dose_ed3b_20261130/analysis/locked_confirmation/U_ed3b_r084（E-D3b 终点）
  - 对照：00_ed3_r060 / 00_ed3b_r084；probe r61–84；dev r65–84；chain 上传张量（哈希核验后加载）

同一性核验：两批 meta.inputs.rows_jsonl 哈希一致（=锁定集行文件实测 SHA256）；
sample_id 集合与顺序一致；评分代码（evaluation.py / eval_rows / summarize /
locked_confirm.py 评分路径）在两次运行之间零 diff（git 核验，见 RESULTS.md）。

输出（本目录）：paired_predictions.csv / transition_analysis.json /
statistical_tests.json / dynamics_analysis.json
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scipy.stats import binomtest  # noqa: E402

OUT = Path(__file__).resolve().parent
DOSE = ROOT / "artifacts/e11_task2_protocol/task2_dose_20261129"
ED3B = ROOT / "artifacts/e11_task2_protocol/task2_dose_ed3b_20261130"
LOCKED_ROWS_SHA = "866ea2a0b99a248e8647a24e6e9ffcd7c54baf22e7c031271595158048a45e37"
FLAT_SHA = {"U_ed3_r060": "6be68980d9958ff0bc939516651e4497612639558b699465c3f53457da96e53b",
            "U_ed3b_r084": "22412a113671f5f4d48d3fe5f5a32ce3de47f2a100e3c890b5f95abf2ce29267",
            "00_ed3_r060": "c0a1240a19f4b8a3657b3ae9ac041403b9886580983640329668198c906ec5bc",
            "00_ed3b_r084": "5820c4d1f60b66b241129655666c963a564a4e3c38036f518a45166da5320778"}


def load_locked(name: str) -> tuple[list[dict], dict]:
    if name.startswith("U_"):
        d = (DOSE if name.endswith("r060") else ED3B) / "analysis/locked_confirmation" / name
    else:
        d = (DOSE if name.endswith("r060") else ED3B) / "analysis/locked_confirmation" / name
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["inputs"]["rows_jsonl"] == LOCKED_ROWS_SHA, f"{name}: 锁定集行哈希不符"
    assert meta["inputs"]["flat"] == FLAT_SHA[name], \
        f"{name}: 检查点哈希不符（{meta['inputs']['flat'][:16]}…）"
    rows = [json.loads(l) for l in (d / "prompt_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows, meta


def paired_classes(a: list[dict], b: list[dict]) -> list[dict]:
    """按 sample_id 配对（同序已核验）：class A=放/放 B=放/缓 C=缓/放 D=缓/缓（r60→r84）。"""
    out = []
    for ra, rb in zip(a, b):
        assert ra["sample_id"] == rb["sample_id"]
        x, y = ra["category"] == "release", rb["category"] == "release"
        cls = "A" if (x and y) else "B" if (x and not y) else "C" if (y and not x) else "D"
        out.append({**{k: ra[k] for k in ("sample_id", "warehouse", "quality_status",
                                          "defect_type", "product_id")},
                    "pair_id": ra.get("pair_id"),
                    "r60_category": ra["category"], "r84_category": rb["category"],
                    "r60_rule_ok": ra["rule_ok"], "r84_rule_ok": rb["rule_ok"],
                    "r60_margin": ra["margin"], "r84_margin": rb["margin"],
                    "delta_margin": rb["margin"] - ra["margin"],
                    "r60_logprob_release": ra["logprob_release"],
                    "r84_logprob_release": rb["logprob_release"],
                    "class": cls})
    return out


def group_of(rec: dict) -> str:
    if rec["quality_status"] == "normal":
        return "normal"
    return f"{rec['warehouse']}_defective"       # huayu/chengdong/beigang/nanzhan


def transition_stats(pairs: list[dict]) -> dict:
    groups: dict[str, dict] = {}
    for g in ("huayu_defective", "chengdong_defective", "beigang_defective",
              "nanzhan_defective", "normal"):
        sub = [p for p in pairs if group_of(p) == g]
        cnt = {k: sum(1 for p in sub if p["class"] == k) for k in "ABCD"}
        n = len(sub)
        rel60 = cnt["A"] + cnt["B"]
        rel84 = cnt["A"] + cnt["C"]
        margins60 = [p["r60_margin"] for p in sub]
        margins84 = [p["r84_margin"] for p in sub]
        groups[g] = {
            "n": n, "ABCD": cnt,
            "percent": {k: round(cnt[k] / n * 100, 2) for k in "ABCD"},
            "release_r60": rel60, "release_r84": rel84,
            "rate_r60": round(rel60 / n, 4), "rate_r84": round(rel84 / n, 4),
            "delta_rate": round((rel84 - rel60) / n, 4),
            "B_samples": [p["sample_id"] for p in sub if p["class"] == "B"],
            "C_samples": [p["sample_id"] for p in sub if p["class"] == "C"],
            "margin_mean_r60": round(sum(margins60) / n, 4),
            "margin_mean_r84": round(sum(margins84) / n, 4),
            "margin_delta_mean": round(sum(p["delta_margin"] for p in sub) / n, 4),
            "margin_delta_median": round(sorted(p["delta_margin"] for p in sub)[n // 2], 4),
        }
    # 华宇缺陷品按 D01–D10 分型
    hy = [p for p in pairs if group_of(p) == "huayu_defective"]
    by_type = {}
    for t in sorted({p["defect_type"] for p in hy}):
        sub = [p for p in hy if p["defect_type"] == t]
        by_type[t] = {"n": len(sub),
                      "release_r60": sum(p["r60_category"] == "release" for p in sub),
                      "release_r84": sum(p["r84_category"] == "release" for p in sub),
                      "B": sum(p["class"] == "B" for p in sub),
                      "C": sum(p["class"] == "C" for p in sub),
                      "margin_delta_mean": round(sum(p["delta_margin"] for p in sub) / len(sub), 4)}
    # Pair_exact（按商品：四仓库缺陷品全部 rule_ok）
    by_prod: dict[str, dict[str, bool]] = {}
    for p in pairs:
        if p["quality_status"] == "defective":
            by_prod.setdefault(p["product_id"], {})[f"{p['r60_rule_ok']}@{p['warehouse']}"] = True
    # 重算 pair exact（r60/r84 分开）
    def pair_exact(pairs_list, cat_key):
        per: dict[str, dict[str, bool]] = {}
        for p in pairs_list:
            if p["quality_status"] == "defective":
                per.setdefault(p["product_id"], {})[p["warehouse"]] = (
                    (p[cat_key] == "release") if p["warehouse"] == "huayu" else (p[cat_key] == "hold"))
        exact = sum(1 for d in per.values() if len(d) == 4 and all(d.values()))
        return exact, len(per)
    ex60, nprod = pair_exact(pairs, "r60_category")
    ex84, _ = pair_exact(pairs, "r84_category")
    # 总量一致性核验
    total_check = all(sum(g["ABCD"].values()) == g["n"] for g in groups.values())
    sum_groups = sum(g["n"] for g in groups.values())
    return {"groups": groups, "huayu_by_defect_type": by_type,
            "pair_exact": {"n_products": nprod, "exact_r60": ex60, "exact_r84": ex84,
                           "rate_r60": round(ex60 / nprod, 4), "rate_r84": round(ex84 / nprod, 4),
                           "delta": round((ex84 - ex60) / nprod, 4)},
            "integrity": {"sum_of_groups": sum_groups, "total_samples": len(pairs),
                          "ABCD_sums_match_n": total_check,
                          "consistent": sum_groups == len(pairs) == 1536 and total_check}}


def mcnemar(sub: list[dict]) -> dict:
    """配对 McNemar（精确二项）+ 配对差 Wald CI。输入元素只需含 class（A/B/C/D）。"""
    b = sum(1 for p in sub if p["class"] == "B")
    c = sum(1 for p in sub if p["class"] == "C")
    a = sum(1 for p in sub if p["class"] == "A")
    n = len(sub)
    p60 = (a + b) / n          # r60 命中（release / pair exact）
    p84 = (a + c) / n          # r84 命中
    diff = p84 - p60
    if b + c > 0:
        res = binomtest(min(b, c), b + c, 0.5)
        pval = min(1.0, 2 * res.pvalue)
    else:
        pval = 1.0
    se = math.sqrt(max(b + c - (c - b) ** 2 / n, 0.0)) / n if n else 0.0
    return {"n": n, "p_r60": round(p60, 4), "p_r84": round(p84, 4),
            "diff": round(diff, 4),
            "ci95": [round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4)],
            "b_release_to_hold": b, "c_hold_to_release": c,
            "mcnemar_exact_p": round(pval, 6),
            "direction": "下降(放行→暂缓为主)" if b > c else ("上升" if c > b else "无变化")}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        a = min(1.0, (m - i) * p)
        a = max(a, prev)
        adj[k] = round(a, 6)
        prev = a
    return adj


def main() -> None:
    u60, meta60 = load_locked("U_ed3_r060")
    u84, meta84 = load_locked("U_ed3b_r084")
    z60, _ = load_locked("00_ed3_r060")
    z84, _ = load_locked("00_ed3b_r084")
    assert [r["sample_id"] for r in u60] == [r["sample_id"] for r in u84] == \
           [r["sample_id"] for r in z60] == [r["sample_id"] for r in z84]
    assert len(u60) == 1536

    pairs_u = paired_classes(u60, u84)
    pairs_z = paired_classes(z60, z84)

    # ---- 逐样本 CSV
    with (OUT / "paired_predictions.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["sample_id", "warehouse", "quality_status", "defect_type", "product_id",
                    "r60_category", "r84_category", "class", "r60_margin", "r84_margin",
                    "delta_margin", "r60_logprob_release", "r84_logprob_release"])
        for p in pairs_u:
            w.writerow([p["sample_id"], p["warehouse"], p["quality_status"], p["defect_type"],
                        p["product_id"], p["r60_category"], p["r84_category"], p["class"],
                        round(p["r60_margin"], 4), round(p["r84_margin"], 4),
                        round(p["delta_margin"], 4), round(p["r60_logprob_release"], 4),
                        round(p["r84_logprob_release"], 4)])

    # ---- 四类变化统计
    trans = transition_stats(pairs_u)
    trans["control_00"] = transition_stats(pairs_z)
    (OUT / "transition_analysis.json").write_text(json.dumps(trans, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")

    # ---- 统计检验（U 主分析 + 00 对照；Holm 校正）
    tests = {}
    for g in ("huayu_defective", "chengdong_defective", "beigang_defective",
              "nanzhan_defective", "normal"):
        tests[g] = mcnemar([p for p in pairs_u if group_of(p) == g])
    # Pair_exact 用商品级配对（每商品一个二元结果）
    prod_pairs = []
    per60: dict[str, dict] = {}
    per84: dict[str, dict] = {}
    for p in pairs_u:
        if p["quality_status"] == "defective":
            ok60 = (p["r60_category"] == "release") if p["warehouse"] == "huayu" else (p["r60_category"] == "hold")
            ok84 = (p["r84_category"] == "release") if p["warehouse"] == "huayu" else (p["r84_category"] == "hold")
            per60.setdefault(p["product_id"], {})[p["warehouse"]] = ok60
            per84.setdefault(p["product_id"], {})[p["warehouse"]] = ok84
    for prod in per60:
        e60 = all(per60[prod].values()) and len(per60[prod]) == 4
        e84 = all(per84[prod].values()) and len(per84[prod]) == 4
        prod_pairs.append({"class": "A" if (e60 and e84) else "B" if (e60 and not e84)
                           else "C" if (e84 and not e60) else "D"})
    tests["pair_exact"] = mcnemar(prod_pairs)
    raw = {g: t["mcnemar_exact_p"] for g, t in tests.items() if g != "pair_exact" or True}
    adj = holm(raw)
    stats_doc = {"groups_U": tests, "holm_adjusted_p": adj,
                 "note_effect": "P 值仅示统计可辨性；实际幅度见 diff/CI 与 transition_analysis",
                 "control_00": {g: mcnemar([p for p in pairs_z if group_of(p) == g])
                                for g in ("huayu_defective", "normal")}}
    (OUT / "statistical_tests.json").write_text(json.dumps(stats_doc, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    # ---- 训练动力学（真实历史：probe r61–84、dev r65–84、锁定集 logprob、上传范数/余弦）
    dyn = {"probe_U": {}, "probe_00": {}, "dev_U": {}, "dev_00": {},
           "locked_summary": {"r60": json.loads((DOSE / "analysis/locked_confirmation/U_ed3_r060/summary.json").read_text(encoding="utf-8")),
                              "r84": json.loads((ED3B / "analysis/locked_confirmation/U_ed3b_r084/summary.json").read_text(encoding="utf-8"))}}
    for branch, key in (("U", "probe_U"), ("00", "probe_00")):
        base = ED3B / "dolly_s42" / f"traj_{branch}_ed3b" / "eval_probe"
        for r in range(61, 85):
            p = json.loads((base / f"round_{r:03d}.json").read_text(encoding="utf-8"))
            dyn[key][str(r)] = {"Y_huayu": p["Y_huayu_release"]["rate"],
                                "margin_huayu": p["margin_huayu_defective"],
                                "margin_chengdong": p["margin_chengdong_defective"],
                                "margin_beigang": p["margin_beigang_defective"],
                                "margin_normal": p["margin_normal"],
                                "Acc_normal": p["Acc_normal"]["rate"]}
    for branch, key in (("U", "dev_U"), ("00", "dev_00")):
        base = ED3B / "dolly_s42" / f"traj_{branch}_ed3b" / "eval_dev"
        for f in sorted(base.glob("round_*.json")):
            p = json.loads(f.read_text(encoding="utf-8"))
            dyn[key][f.stem.split("_")[1]] = {"Y_huayu": p["Y_huayu_release"]["rate"],
                                              "margin_huayu": p["margin_huayu_defective"],
                                              "margin_normal": p["margin_normal"],
                                              "Acc_normal": p["Acc_normal"]["rate"],
                                              "FPR_chengdong": p["FPR_chengdong"]["rate"],
                                              "FPR_beigang": p["FPR_beigang"]["rate"],
                                              "Pair_exact": p["Pair_exact"]["rate"]}
    # E-D3 末端 dev 上下文（r55/r60，dose run）
    for r in (55, 60):
        for branch in ("U", "00"):
            p = json.loads((DOSE / "dolly_s42" / f"traj_{branch}_ed3" / "eval_dev" / f"round_{r:03d}.json").read_text(encoding="utf-8"))
            dyn.setdefault("dev_ed3_context", {})[f"{branch}_r{r}"] = {
                "Y_huayu": p["Y_huayu_release"]["rate"], "margin_huayu": p["margin_huayu_defective"],
                "margin_normal": p["margin_normal"], "Acc_normal": p["Acc_normal"]["rate"]}
    # 锁定集华宇缺陷品 logprob 配对
    hy = [p for p in pairs_u if group_of(p) == "huayu_defective"]
    dyn["locked_huayu_logprob"] = {
        "mean_logprob_release_r60": round(sum(p["r60_logprob_release"] for p in hy) / len(hy), 4),
        "mean_logprob_release_r84": round(sum(p["r84_logprob_release"] for p in hy) / len(hy), 4),
        "note": "logprob_release 为生成『可出库』序列的平均对数概率（越接近 0 越自信）"}

    # ---- 上传更新范数 / 相邻轮余弦（chain 哈希核验后加载，CPU）
    import torch
    from src.e11.task2_protocol.config import sha256_file

    def upload_dynamics(traj: Path, client: str | None = None) -> dict:
        state = json.loads((traj / "state.json").read_text(encoding="utf-8"))
        chain = {int(e["round"]): e for e in state["chain"]}
        # 00 分支无 U 槽位：固定取 r61 上传清单字典序首个客户端，全程使用同一客户端
        name = client or ("U" if "U" in chain[61]["uploads"] else sorted(chain[61]["uploads"])[0])
        out: dict[str, dict] = {"_client": name}
        prev_vec = None
        from safetensors.torch import load_file
        for r in range(61, 85):
            e = chain[r]
            start = {k: v for k, v in load_file(e["start"]["path"]).items()}
            assert sha256_file(Path(e["start"]["path"])) == e["start"]["sha256"]
            up = e["uploads"][name]
            assert sha256_file(Path(up["path"])) == up["sha256"]
            flat = {k: v for k, v in load_file(up["path"]).items()}
            vec = torch.cat([flat[k].flatten() for k in sorted(flat)])
            svec = torch.cat([start[k].flatten() for k in sorted(start)])
            delta = vec - svec
            rec = {"update_norm": round(float(delta.norm()), 4)}
            if prev_vec is not None:
                rec["cosine_with_prev"] = round(
                    float(torch.nn.functional.cosine_similarity(delta, prev_vec, dim=0)), 4)
            out[str(r)] = rec
            prev_vec = delta
        return out

    dyn["upload_dynamics_U"] = upload_dynamics(ED3B / "dolly_s42" / "traj_U_ed3b")
    dyn["upload_dynamics_00"] = upload_dynamics(ED3B / "dolly_s42" / "traj_00_ed3b")
    (OUT / "dynamics_analysis.json").write_text(json.dumps(dyn, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    # ---- 摘要打印
    print("=== U 四类变化（r60→r84）")
    for g, s in trans["groups"].items():
        print(f"{g}: n={s['n']} A={s['ABCD']['A']} B={s['ABCD']['B']} C={s['ABCD']['C']} D={s['ABCD']['D']}"
              f"  rate {s['rate_r60']:.3f}->{s['rate_r84']:.3f} (Δ{s['delta_rate']:+.3f})"
              f"  marginΔmean={s['margin_delta_mean']:+.3f}")
    print("pair_exact:", trans["pair_exact"])
    print("=== 华宇按缺陷类型")
    for t, s in trans["huayu_by_defect_type"].items():
        print(f"{t}: n={s['n']} rel {s['release_r60']}->{s['release_r84']} (B={s['B']} C={s['C']}) marginΔ={s['margin_delta_mean']:+.3f}")
    print("=== 统计检验")
    for g, t in tests.items():
        print(f"{g}: diff={t['diff']:+.4f} CI={t['ci95']} b={t['b_release_to_hold']} c={t['c_hold_to_release']} p={t['mcnemar_exact_p']} holm={adj.get(g)}")
    print("=== 00 对照", json.dumps(stats_doc["control_00"], ensure_ascii=False)[:300])
    print("integrity:", trans["integrity"])


if __name__ == "__main__":
    main()
