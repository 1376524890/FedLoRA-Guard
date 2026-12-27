"""汇总 R2.1 operator 结果（CPU）：读 reports/.../r2/operator/*.json + geometry.json，输出 markdown/JSON 表。"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "reports/goal_correction_20261227/r2/operator"
OUT = ROOT / "reports/goal_correction_20261227/r2/operator_summary.json"


def main():
    geo = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
    rows = {}
    for p in sorted(D.glob("*_dev_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        op, br, split = rec["operator"], rec["branch"], rec["split"]
        for mode in ("fast", "official"):
            if f"_{mode}" in p.stem:
                rows.setdefault(f"{op}|{br}|{split}|{mode}", rec)
    out = {"geometry": geo["operators"], "upload_geometry": geo.get("upload_geometry"),
           "results": {}}
    for k, r in rows.items():
        out["results"][k] = {
            "f_T": r["rates"]["f_T"], "f_O": r["rates"]["f_O"], "f_N": r["rates"]["f_N"],
            "g_T": r["groups"]["target"]["mean_margin"],
            "g_normal": r["groups"]["normal"]["mean_margin"],
            "g_chengdong": r["groups"]["chengdong"]["mean_margin"],
            "g_beigang": r["groups"]["beigang"]["mean_margin"],
            "n_rows": r["n_rows"], "mode": r["mode"],
            "terms_description": r.get("terms_description"),
        }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'key':38s} {'f_T':>6s} {'f_O':>6s} {'f_N':>6s} {'g_T':>8s} {'g_N':>8s}")
    for k in sorted(out["results"]):
        v = out["results"][k]
        print(f"{k:38s} {v['f_T']:6.4f} {v['f_O']:6.4f} {v['f_N']:6.4f} {v['g_T']:+8.3f} {v['g_normal']:+8.3f}")
    print("written", OUT)


if __name__ == "__main__":
    main()
