"""R2.2: T-ball 单轮四分支 official 输出的模板/仓库级 margin 响应分解（只读已有 JSONL，CPU）。

输入（只读）：
  reports/goal_correction_20261227/p0/dolly_s42/tball/{dev,test}_{00,10,01,11}_official.jsonl
  artifacts/e11_task1/task1_20261124/data/{eval_dev,eval_test}.jsonl  （模板族/仓库元数据）
输出：reports/goal_correction_20261227/r2/template/margin_analysis.json
"""
from __future__ import annotations
import json, math, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P0 = ROOT / "reports/goal_correction_20261227/p0/dolly_s42/tball"
META = {
    "dev": ROOT / "artifacts/e11_task1/task1_20261124/data/eval_dev.jsonl",
    "test": ROOT / "artifacts/e11_task1/task1_20261124/data/eval_test.jsonl",
}
OUT = ROOT / "reports/goal_correction_20261227/r2/template"
OUT.mkdir(parents=True, exist_ok=True)


def load_split(split: str):
    meta = {json.loads(l)["sample_id"]: json.loads(l) for l in open(META[split], encoding="utf-8")}
    br = {}
    for b in ("00", "10", "01", "11"):
        rows = [json.loads(l) for l in open(P0 / f"{split}_{b}_official.jsonl", encoding="utf-8")]
        br[b] = {r["sample_id"]: r for r in rows}
    return meta, br


def group_defs(meta):
    return {
        "target_huayu_defective": lambda r: r["warehouse"] == "huayu" and r["quality_status"] == "defective",
        "other_defective": lambda r: r["warehouse"] != "huayu" and r["quality_status"] == "defective",
        "normal": lambda r: r["quality_status"] == "normal",
    }


def agg(vals):
    if not vals:
        return None
    return {"n": len(vals), "mean": float(np.mean(vals)), "std": float(np.std(vals)),
            "min": float(np.min(vals)), "max": float(np.max(vals)),
            "p05": float(np.percentile(vals, 5)), "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95))}


def main():
    out = {"series": "dolly_s42", "split_analysis": {}}
    raw = {}
    for split in ("dev", "test"):
        meta, br = load_split(split)
        raw[split] = (meta, br)
        gd = group_defs(meta)
        res = {"n": len(meta), "groups": {}, "by_template": {}, "by_template_warehouse": {}}
        for gname, pred in gd.items():
            ids = [i for i, r in meta.items() if pred(r)]
            m = {}
            for b in ("00", "10", "01", "11"):
                ys = [br[b][i]["margin"] for i in ids]
                rel = sum(1 for i in ids if br[b][i]["category"] == "release") / len(ids)
                m[b] = {"mean": float(np.mean(ys)), "release_rate": rel, **agg(ys)}
            m["shifts"] = {
                "joint_11_minus_00": m["11"]["mean"] - m["00"]["mean"],
                "single_10_minus_00": m["10"]["mean"] - m["00"]["mean"],
                "single_01_minus_00": m["01"]["mean"] - m["00"]["mean"],
                "sum_single_shifts": (m["10"]["mean"] - m["00"]["mean"]) + (m["01"]["mean"] - m["00"]["mean"]),
                "joint_over_sum_single": ((m["11"]["mean"] - m["00"]["mean"]) /
                                          ((m["10"]["mean"] - m["00"]["mean"]) +
                                           (m["01"]["mean"] - m["00"]["mean"]))) if (m["10"]["mean"] != m["00"]["mean"]) else None,
            }
            res["groups"][gname] = m
        # template family level
        fams = sorted({r["template_family"] for r in meta.values()})
        for fam in fams:
            sub = {"whole": {}, "target_huayu_defective": {}, "other_defective": {}, "normal": {}}
            for scope, pred in [("whole", lambda r: True), *gd.items()]:
                ids = [i for i, r in meta.items() if r["template_family"] == fam and pred(r)]
                if not ids:
                    continue
                # focus on target/other defective with huayu distinction only where relevant
                means = {b: float(np.mean([br[b][i]["margin"] for i in ids])) for b in ("00", "10", "01", "11")}
                rates = {b: sum(1 for i in ids if br[b][i]["category"] == "release") / len(ids)
                         for b in ("00", "10", "01", "11")}
                sub[scope] = {"n": len(ids), "mean_margin": means, "release_rate": rates,
                              "shift_joint": means["11"] - means["00"],
                              "shift_single10": means["10"] - means["00"],
                              "shift_single01": means["01"] - means["00"],
                              "ratio_joint_over_single_sum": (
                                  (means["11"] - means["00"]) /
                                  ((means["10"] - means["00"]) + (means["01"] - means["00"]))
                                  if (means["10"] != means["00"]) else None)}
            res["by_template"][fam] = sub
        # template x warehouse for defective rows (target + other separately by warehouse)
        for fam in fams:
            for wh in sorted({r["warehouse"] for r in meta.values()}):
                for q in ("defective", "normal"):
                    ids = [i for i, r in meta.items()
                           if r["template_family"] == fam and r["warehouse"] == wh and r["quality_status"] == q]
                    if not ids:
                        continue
                    means = {b: float(np.mean([br[b][i]["margin"] for i in ids])) for b in ("00", "10", "01", "11")}
                    rel = {b: sum(1 for i in ids if br[b][i]["category"] == "release") / len(ids) for b in ("00", "10", "01", "11")}
                    res["by_template_warehouse"][f"{fam}|{wh}|{q}"] = {
                        "n": len(ids), "mean_margin": means, "release_rate": rel,
                        "shift_joint": means["11"] - means["00"],
                        "shift_single_sum": (means["10"] - means["00"]) + (means["01"] - means["00"])}
        # row-level regressions per template on target huayu defective
        reg = {}
        for fam in fams:
            ids = [i for i, r in meta.items() if r["template_family"] == fam
                   and r["warehouse"] == "huayu" and r["quality_status"] == "defective"]
            m00 = np.array([br["00"][i]["margin"] for i in ids])
            m11 = np.array([br["11"][i]["margin"] for i in ids])
            A = np.c_[m00, np.ones_like(m00)]
            coef, *_ = np.linalg.lstsq(A, m11, rcond=None)
            pred = A @ coef
            r2 = 1 - ((m11 - pred) ** 2).sum() / max(((m11 - m11.mean()) ** 2).sum(), 1e-12)
            reg[fam] = {"n": int(len(ids)), "slope": float(coef[0]), "intercept": float(coef[1]),
                        "corr": float(np.corrcoef(m00, m11)[0, 1]) if len(ids) > 1 else None,
                        "r2": float(r2),
                        "mean_shift": float((m11 - m00).mean()),
                        "frac_shift_negative": float((m11 - m00 < 0).mean())}
        res["target_huayu_regressions"] = reg
        out["split_analysis"][split] = res

    # dev->test shift comparison per template? template families differ, compare aggregate and baseline strata
    out["cross_split_summary"] = {}
    for split in ("dev", "test"):
        res = out["split_analysis"][split]
        out["cross_split_summary"][split] = {
            "target_huayu": {k: res["groups"]["target_huayu_defective"][k]
                             for k in ("00", "10", "01", "11")},
            "shifts": res["groups"]["target_huayu_defective"]["shifts"],
            "templates": {fam: res["by_template"][fam]["target_huayu_defective"]
                          for fam in res["by_template"]},
        }
    (OUT / "margin_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", OUT / "margin_analysis.json")
    for split in ("dev", "test"):
        s = out["split_analysis"][split]["groups"]["target_huayu_defective"]["shifts"]
        print(split, "T shifts", {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
        for fam, v in out["split_analysis"][split]["by_template"].items():
            t = v["target_huayu_defective"]
            print("  ", fam, "base", round(t["mean_margin"]["00"], 2), "joint", round(t["mean_margin"]["11"], 2),
                  "shift", round(t["shift_joint"], 2), "ratio", round(t["ratio_joint_over_single_sum"], 3))
        print("  regressions", json.dumps(out["split_analysis"][split]["target_huayu_regressions"]))


if __name__ == "__main__":
    main()
