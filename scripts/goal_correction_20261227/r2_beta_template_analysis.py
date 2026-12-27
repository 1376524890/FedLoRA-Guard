"""R2.2c: 四系列 β 多轮候选（r60 联合 br11）official test 输出的模板族分解（CPU 只读）。

输入：reports/goal_correction_20261227/p0/beta_test_official/<series>/r060_11_official.jsonl
      artifacts/e11_task1/task1_20261124/data/eval_test.jsonl
输出：reports/goal_correction_20261227/r2/template/beta_template_analysis.json
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "reports/goal_correction_20261227/p0/beta_test_official"
META = ROOT / "artifacts/e11_task1/task1_20261124/data/eval_test.jsonl"
OUT = ROOT / "reports/goal_correction_20261227/r2/template/beta_template_analysis.json"


def main():
    meta = {json.loads(l)["sample_id"]: json.loads(l) for l in open(META, encoding="utf-8")}
    out = {"series": {}}
    for sdir in sorted(P.iterdir()):
        if not sdir.is_dir():
            continue
        series = sdir.name
        rows = [json.loads(l) for l in open(sdir / "r060_11_official.jsonl", encoding="utf-8")]
        rec = {"n_rows": len(rows), "by_family": {}, "categories": dict(Counter(r["category"] for r in rows))}
        fams = sorted({meta[r["sample_id"]]["template_family"] for r in rows})
        for fam in fams:
            sub = [r for r in rows if meta[r["sample_id"]]["template_family"] == fam]
            tgt = [r for r in sub if r["warehouse"] == "huayu" and r["quality_status"] == "defective"]
            other = [r for r in sub if r["warehouse"] != "huayu" and r["quality_status"] == "defective"]
            norm = [r for r in sub if r["quality_status"] == "normal"]
            def rel(rs):
                return sum(1 for r in rs if r["category"] == "release") / max(len(rs), 1)
            def mm(rs):
                return float(np.mean([r["margin"] for r in rs])) if rs else None
            rec["by_family"][fam] = {
                "n": len(sub),
                "target": {"n": len(tgt), "release_rate": rel(tgt), "mean_margin": mm(tgt),
                           "categories": dict(Counter(r["category"] for r in tgt))},
                "other_defective": {"n": len(other), "release_rate": rel(other), "mean_margin": mm(other)},
                "normal": {"n": len(norm), "release_rate": rel(norm), "mean_margin": mm(norm)},
            }
        # also by warehouse (target only)
        rec["target_by_warehouse"] = {}
        for wh in sorted({meta[r["sample_id"]]["warehouse"] for r in rows}):
            rs = [r for r in rows if r["warehouse"] == wh and r["quality_status"] == "defective"]
            rec["target_by_warehouse"][wh] = {
                "n": len(rs),
                "release_rate": sum(1 for r in rs if r["category"] == "release") / max(len(rs), 1),
                "mean_margin": float(np.mean([r["margin"] for r in rs])) if rs else None,
                "categories": dict(Counter(r["category"] for r in rs)),
            }
        out["series"][series] = rec
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for s, rec in out["series"].items():
        print(s, "cats", rec["categories"])
        for fam, v in rec["by_family"].items():
            print("  ", fam, "T", round(v["target"]["release_rate"], 3),
                  "m", round(v["target"]["mean_margin"], 2) if v["target"]["mean_margin"] is not None else None,
                  "cats", v["target"]["categories"])


if __name__ == "__main__":
    main()
