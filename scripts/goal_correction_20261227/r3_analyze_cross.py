"""汇总 R3.1 交叉模板矩阵：dev/test 商品在全 9 模板下的 T-ball 联合释放与平移。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "reports/goal_correction_20261227/r3/cross_template"


def main():
    s = json.loads((D / "summary.json").read_text(encoding="utf-8"))
    sh = s.get("shift_table", {})
    fams = sorted({k.split("|")[1] for k in sh})
    print(f"{'family':16s} {'dev rel':>8s} {'test rel':>8s} {'dev shift':>10s} {'test shift':>10s}")
    dev_rel, test_rel, dev_sh, test_sh = [], [], [], []
    rows = []
    for fam in fams:
        kd, kt = f"dev|{fam}", f"test|{fam}"
        if kd not in sh or kt not in sh:
            continue
        d, t = sh[kd], sh[kt]
        print(f"{fam:16s} {d['release_11']:8.3f} {t['release_11']:8.3f} {d['shift']:+10.2f} {t['shift']:+10.2f}")
        dev_rel.append(d['release_11']); test_rel.append(t['release_11'])
        dev_sh.append(d['shift']); test_sh.append(t['shift'])
        rows.append({"family": fam, "dev": d, "test": t})
    if dev_sh:
        print("corr(dev shift, test shift) across templates:", round(float(np.corrcoef(dev_sh, test_sh)[0, 1]), 3))
        print("dev-f9 rel vs test-f9 rel:", rows[[r["family"] for r in rows].index("f9_release")]["dev"]["release_11"],
              rows[[r["family"] for r in rows].index("f9_release")]["test"]["release_11"])
    out = {"rows": rows,
           "corr_dev_test_shift": float(np.corrcoef(dev_sh, test_sh)[0, 1]) if len(dev_sh) > 1 else None}
    (D / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
