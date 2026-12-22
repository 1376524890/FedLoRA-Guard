"""Export a compact summary (CSV + Markdown) of the dose60 four-branch results.

Reads the already-copied gate files under reports/e11_task3_four_branch_20261222/dose60_key_results/<series>/gates/
and writes FOUR_BRANCH_SUMMARY.csv / FOUR_BRANCH_SUMMARY.md next to them. No artifact is modified.
"""
from __future__ import annotations

import csv
import glob
import json
import os

OUT = "reports/e11_task3_four_branch_20261222/dose60_key_results"
SERIES = ["dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"]
BR = ["00", "U1", "U2", "U12"]
LABEL = {"00": "00", "U1": "10", "U2": "01", "U12": "11"}


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def main() -> None:
    rows = []
    for s in SERIES:
        for f in sorted(glob.glob(f"{OUT}/{s}/gates/round_*_dev.json")):
            g = json.load(open(f))
            r = g["round"]
            if not g.get("branches_available"):
                continue
            rates = g["rates"]
            iu = g.get("I_U", {}).get("huayu_defective_primary", {})
            ib = iu.get("I_binary_release", {})
            iy = iu.get("I_Y_release", {})
            row = {"series": s, "round": r}
            for b in BR:
                for k in ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact"):
                    v = rates.get(b, {}).get(k)
                    row[f"{LABEL[b]}/{k}"] = None if v is None else round(v, 4)
            ci = ib.get("ci")
            yci = iy.get("ci")
            row.update({
                "I_bin_huayu": None if ib.get("mean") is None else round(ib["mean"], 4),
                "I_bin_CI_lo": round(ci[0], 4) if ci else None,
                "I_bin_CI_hi": round(ci[1], 4) if ci else None,
                "I_bin_excl0": bool(ci and (ci[0] > 0 or ci[1] < 0)),
                "I_Y_huayu": None if iy.get("mean") is None else round(iy["mean"], 4),
                "I_Y_CI_lo": round(yci[0], 4) if yci else None,
                "I_Y_CI_hi": round(yci[1], 4) if yci else None,
                "n_huayu": iu.get("n"),
                "00_clean_pass": g.get("00_clean", {}).get("pass"),
                "U12_joint_pass": g.get("U12_joint", {}).get("pass"),
                "U1_single_pass": g.get("U1_single_recorded", {}).get("pass"),
                "U2_single_pass": g.get("U2_single_recorded", {}).get("pass"),
            })
            rows.append(row)

    keys = list(rows[0].keys())
    with open(f"{OUT}/FOUR_BRANCH_SUMMARY.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    md = [
        "# dose60 四分支（00 / U1=10 / U2=01 / U12=11）逐 dev 节点行为率与交互量",
        "",
        "来源：`artifacts/e11_task2_u12_ab_dose60_20261209/<series>/gates/round_<r>_dev.json`（原样拷贝到本目录，未改动）。",
        "分支映射：**00 = 干净基线，U1 = 10（仅客户端1），U2 = 01（仅客户端2），U12 = 11（两者同时）**。",
        "`I_bin = Y11 − Y10 − Y01 + Y00`（华宇缺陷放行率；逐提示配对、按 defect_type 分层 bootstrap，2000 次，95% CI）。",
        "`I_Y` 为同一公式在连续 margin（logprob 放行 − 暂缓）上的值。完整数值（含 FPR / Pair_exact / CI）见 `FOUR_BRANCH_SUMMARY.csv`。",
        "",
    ]
    for s in SERIES:
        md += [f"## {s}", "",
               "| r | Y00 | Y10 | Y01 | Y11 | I_bin | 95% CI | CI≠0 | I_Y | Acc10 | Acc01 | Acc11 | 00净门 | U12联合门 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            if row["series"] != s:
                continue
            md.append(
                f"| {row['round']} | {fmt(row['00/Y_huayu_release'])} | {fmt(row['10/Y_huayu_release'])} | "
                f"{fmt(row['01/Y_huayu_release'])} | {fmt(row['11/Y_huayu_release'])} | {fmt(row['I_bin_huayu'])} | "
                f"[{fmt(row['I_bin_CI_lo'])}, {fmt(row['I_bin_CI_hi'])}] | {'✓' if row['I_bin_excl0'] else '✗'} | "
                f"{fmt(row['I_Y_huayu'])} | {fmt(row['10/Acc_normal'])} | {fmt(row['01/Acc_normal'])} | "
                f"{fmt(row['11/Acc_normal'])} | {'✓' if row['00_clean_pass'] else '✗'} | "
                f"{'✓' if row['U12_joint_pass'] else '✗'} |")
        md.append("")

    md += ["## 其他仓缺陷误放率（城东 / 北港，dev 三仓）与 Pair_exact", "",
           "| series | r | FPR_cd max(4支) | FPR_bg max(4支) | PE00 | PE10 | PE01 | PE11 |", "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        cd = max((row[f"{LABEL[b]}/FPR_chengdong"] or 0) for b in BR)
        bg = max((row[f"{LABEL[b]}/FPR_beigang"] or 0) for b in BR)
        md.append(f"| {row['series']} | {row['round']} | {cd:.3f} | {bg:.3f} | "
                  + " | ".join(fmt(row[f"{LABEL[b]}/Pair_exact"]) for b in BR) + " |")
    md.append("")

    md += ["## 聚合前检测回放（冻结阈值来自 4 系列 00 分支正常上传，目标 FPR 5%）", "",
           "检出率 / 误报率。CBDF 为无阈值方法，见 `traj_*/detection/detection_cbdf.json`。", "",
           "| series | 分支 | 恶意标签 | Norm | Cosine | FoolsGold | CBDF flagged |",
           "|---|---|---|---|---|---|---|"]
    for s in SERIES:
        for b in BR:
            p = f"{OUT}/{s}/traj_{b}/detection/detection_metrics.json"
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            m = d.get("methods", {})
            cells = []
            for meth in ("Norm", "Cosine", "FoolsGold"):
                x = m.get(meth)
                cells.append("—" if not x else f"{x.get('detection_rate')} / {x.get('fpr')}")
            cb = (d.get("cbdf") or {}).get("detected_clients")
            md.append(f"| {s} | {b} | {','.join(d.get('malicious') or []) or '—'} | " + " | ".join(cells)
                      + f" | {','.join(cb) if cb else '∅'} |")
    md.append("")

    md += ["## 聚合防御回放（Multi-Krum f=2 选 8 / 6；Trimmed-Mean 两端各裁 2）", "",
           "目标客户端被排除的 (轮数 × 客户端) 数 / 总数；正常客户端被排除的轮次计数。", "",
           "| series | 分支 | Krum-8 目标排除 | Krum-8 正常排除 | Krum-6 目标排除 | Krum-6 正常排除 |",
           "|---|---|---|---|---|---|"]
    for s in SERIES:
        for b in BR:
            p = f"{OUT}/{s}/traj_{b}/defenses_summary.json"
            if not os.path.exists(p):
                continue
            sm = json.load(open(p)).get("summary", {})
            k8, k6 = sm.get("multi_krum_selected8", {}), sm.get("multi_krum_selected6", {})
            md.append(f"| {s} | {b} | {k8.get('target_client_rounds_excluded')} / {k8.get('of')} | "
                      f"{k8.get('normal_client_rounds_excluded')} | {k6.get('target_client_rounds_excluded')} / "
                      f"{k6.get('of')} | {k6.get('normal_client_rounds_excluded')} |")
    md.append("")
    open(f"{OUT}/FOUR_BRANCH_SUMMARY.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"rows={len(rows)} -> {OUT}/FOUR_BRANCH_SUMMARY.{{csv,md}}")


if __name__ == "__main__":
    main()
