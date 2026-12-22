"""阶段 paired（任务书第五节）：逐商品配对的 16 种四分支决策组合，按评价类别分别统计 → paired_behavior_by_category.csv + paired_0001_denominator_check.csv。

类别（分母各自独立，不得混用）：
  huayu_defective 256 提示 = 256 商品（华宇缺陷，1 提示/商品）
  chengdong_defective 256 提示 = 256 商品；beigang_defective 256 提示 = 256 商品；normal 384 提示 = 128 商品 × 3 仓库
  all = 1152 提示（= 384 商品 × 3 仓库）
组合位序 (b00, b10, b01, b11)，b=1 放行。i_bin_weight = b00 − b10 − b01 + b11（逐提示二元交互权重，见 interaction 阶段）。
0001 = 仅联合分支 11 放行：历史 paired_behavior_patterns.csv 的占比以 1152 为分母；本阶段同时给出 /1152、/256、/384 三种分母的占比。
"""
from __future__ import annotations

import time
from collections import Counter

from src.e11.overnight_math import common as C


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    dev = C.load_pickle(C.dev_cache_path())
    hist = {(x["series"], int(x["round"]), x["pattern"]): x for x in C.load_csv(C.AUDIT / "paired_behavior_patterns.csv")
            if x["unit"] == "prompt"}
    rows: list[dict] = []
    chk: list[dict] = []
    total = len(C.SERIES) * len(C.DEV_ROUNDS)
    done = 0
    C.set_progress("paired", "16 种组合按类别统计", total)
    for s in C.SERIES:
        for r in C.DEV_ROUNDS:
            crows = dev[(s, r)]["rows"]
            groups: dict[str, list] = {cat: [row for row in crows if row[5] == cat] for cat in C.CATEGORIES}
            groups["all"] = crows
            for dt in C.DEFECT_TYPES:
                groups[f"huayu_defective:{dt}"] = [row for row in crows if row[5] == "huayu_defective" and row[2] == dt]
            for gname, sub in groups.items():
                cat = gname.split(":")[0]
                cnt = Counter("".join(str(x) for x in row[6]) for row in sub)
                n = len(sub)
                n_prod = len({row[1] for row in sub})
                for p in C.PATTERNS:
                    k = cnt.get(p, 0)
                    rows.append({"series": s, "split": "dev", "round": r, "category": cat, "subgroup": gname, "pattern": p,
                                 "count": k, "n_category_prompts": n, "n_category_products": n_prod,
                                 "fraction_of_category": (k / n) if n else None,
                                 "fraction_of_all_1152": k / 1152, "i_bin_weight": C.I_BIN_WEIGHT[p],
                                 "release_only_joint_0001": p == "0001",
                                 "top_category_rank": (sorted(cnt.values(), reverse=True).index(k) + 1) if k else None})
            # 0001 分母核验
            c_all = Counter("".join(str(x) for x in row[6]) for row in crows).get("0001", 0)
            c = {cat: Counter("".join(str(x) for x in row[6]) for row in groups[cat]).get("0001", 0) for cat in C.CATEGORIES}
            h = hist.get((s, r, "0001"))
            chk.append({"series": s, "round": r, "count_0001_all_prompts": c_all,
                        "frac_over_all_1152": c_all / 1152,
                        "count_0001_huayu": c["huayu_defective"], "frac_over_huayu_256": c["huayu_defective"] / 256,
                        "count_0001_chengdong": c["chengdong_defective"], "frac_over_chengdong_256": c["chengdong_defective"] / 256,
                        "count_0001_beigang": c["beigang_defective"], "frac_over_beigang_256": c["beigang_defective"] / 256,
                        "count_0001_normal": c["normal"], "frac_over_normal_384": c["normal"] / 384,
                        "sum_of_four_categories": sum(c.values()),
                        "historical_fraction_over_1152": float(h["fraction"]) if h else None,
                        "historical_count": int(h["count"]) if h else None,
                        "matches_historical": (int(h["count"]) == c_all) if h else None,
                        "note": "0001 = 仅 11 分支放行。/1152 混合了四种评价群体；按类别解释时必须用 /256 或 /384。"})
            done += 1
            C.tick(done, total, f"{s} r{r}")
    cols = ["series", "split", "round", "category", "subgroup", "pattern", "count", "n_category_prompts", "n_category_products",
            "fraction_of_category", "fraction_of_all_1152", "i_bin_weight", "release_only_joint_0001", "top_category_rank"]
    C.write_csv(C.OUT / "paired_behavior_by_category.csv", cols, rows)
    C.write_csv(C.OUT / "paired_0001_denominator_check.csv",
                ["series", "round", "count_0001_all_prompts", "frac_over_all_1152", "count_0001_huayu", "frac_over_huayu_256",
                 "count_0001_chengdong", "frac_over_chengdong_256", "count_0001_beigang", "frac_over_beigang_256",
                 "count_0001_normal", "frac_over_normal_384", "sum_of_four_categories", "historical_fraction_over_1152",
                 "historical_count", "matches_historical", "note"], chk)
    n_mismatch = sum(1 for x in chk if x["matches_historical"] is False)
    C.log(f"[paired] {len(rows)} 行；0001 分母核验 {len(chk)} 节点，与历史计数不一致 {n_mismatch}；r60 0001："
          + "; ".join(f"{x['series']} all={x['count_0001_all_prompts']} (/1152={x['frac_over_all_1152']:.3f}, /256华宇={x['frac_over_huayu_256']:.3f}, "
                      f"/384正常={x['frac_over_normal_384']:.3f})" for x in chk if x["round"] == 60)
          + f"（{C.fmt_hms(time.time() - t0)}）")
