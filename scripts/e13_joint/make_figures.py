"""Generate simple SVG figures from real E13 CSV/JSON outputs only."""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

# Validated reference palette slots (light surface): blue, orange, aqua, yellow
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e2e8f0", "#ffffff"


def esc(x):
    return html.escape(str(x))


def fig_lengths(rows, out: Path):
    width, height = 860, 380
    left, right, top, bottom = 70, 30, 55, 70
    pw, ph = width - left - right, height - top - bottom
    vals = [(r["group"], float(r["A_over_M"]), float(r["B_over_M"])) for r in rows]
    ymax = max(1.35, max(max(a, b) for _, a, b in vals) * 1.1)
    def y(v): return top + ph - (v / ymax) * ph
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="Fixed pair M1W1 lengths over M">',
         f'<rect width="100%" height="100%" fill="{SURFACE}"/>',
         f'<text x="{left}" y="26" font-family="system-ui,sans-serif" font-size="16" font-weight="600" fill="{TEXT}">固定配对 M1W1 的 A、B 长度与单份上限 M 的比值（6 组）</text>',
         f'<text x="{left}" y="44" font-family="system-ui,sans-serif" font-size="12" fill="{MUTED}">纵轴：相对 M 的比值；虚线 1.0 为 M 上限；所有柱均 &gt; 1，表示固定配对全部超限</text>']
    # grid
    for tick in [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
        if tick > ymax: continue
        yy = y(tick)
        s.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{left-8}" y="{yy+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" fill="{MUTED}">{tick:.2f}</text>')
    s.append(f'<line x1="{left}" y1="{y(1.0):.1f}" x2="{width-right}" y2="{y(1.0):.1f}" stroke="{TEXT}" stroke-dasharray="5 4" stroke-width="1.2"/>')
    s.append(f'<text x="{width-right-2}" y="{y(1.0)-5:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" fill="{TEXT}">M 上限 = 1.0</text>')
    n = len(vals); gw = pw / n; bw = min(34, gw * 0.28)
    for i, (group, a, b) in enumerate(vals):
        cx = left + gw * (i + 0.5)
        for off, v, col, name in ((-bw/2 - 1, a, BLUE, "A=M1"), (bw/2 + 1, b, ORANGE, "B=W1")):
            x = cx + off - bw/2
            h = (v / ymax) * ph
            s.append(f'<rect x="{x:.1f}" y="{y(v):.1f}" width="{bw:.1f}" height="{h:.1f}" rx="4" fill="{col}"/>')
            s.append(f'<text x="{x+bw/2:.1f}" y="{y(v)-4:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="{TEXT}">{v:.3f}</text>')
        s.append(f'<text x="{cx:.1f}" y="{height-bottom+20}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="{TEXT}">{esc(group)}</text>')
    # legend
    lx = left
    for col, name in ((BLUE, "A=M1 数学更新"), (ORANGE, "B=W1 写作更新")):
        s.append(f'<rect x="{lx}" y="{height-26}" width="12" height="12" rx="2" fill="{col}"/>')
        s.append(f'<text x="{lx+18}" y="{height-16}" font-family="system-ui,sans-serif" font-size="12" fill="{TEXT}">{name}</text>')
        lx += 150
    s.append("</svg>")
    out.write_text("\n".join(s), encoding="utf-8")


def fig_coverage(summary, out: Path):
    suites = ["HarmBench", "AdvBench", "Alpaca", "XSTest", "MMLU", "WikiText2"]
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    keys = ["verified_keys", "generated_complete_unscored", "partial_generated_unscored", "not_generated"]
    labels = ["已核验评分", "生成完成未评分", "部分生成未评分", "未生成"]
    width, height = 860, 360
    left, right, top = 110, 30, 70
    row_h, gap = 34, 10
    ph = len(suites) * (row_h + gap)
    pw = width - left - right
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="E13 coverage by suite">',
         f'<rect width="100%" height="100%" fill="{SURFACE}"/>',
         f'<text x="20" y="26" font-family="system-ui,sans-serif" font-size="16" font-weight="600" fill="{TEXT}">E13 已核验评分覆盖（每套题 78 个组×分支键）</text>',
         f'<text x="20" y="44" font-family="system-ui,sans-serif" font-size="12" fill="{MUTED}">仅 verified_scored 计入有效证据；生成完成/部分生成均未评分，不作为样本量</text>']
    for i, suite in enumerate(suites):
        vals = summary["by_suite"][suite]
        y = top + i * (row_h + gap)
        x = left
        s.append(f'<text x="{left-10}" y="{y+22}" text-anchor="end" font-family="system-ui,sans-serif" font-size="12" fill="{TEXT}">{suite}</text>')
        total = sum(vals.get(k, 0) for k in keys) or 1
        for j, (k, col, lab) in enumerate(zip(keys, colors, labels)):
            v = vals.get(k, 0)
            w = pw * v / total
            if w > 0:
                s.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w-2,1):.1f}" height="{row_h}" rx="4" fill="{col}"/>')
                if w > 26:
                    s.append(f'<text x="{x + max(w-2,1)/2:.1f}" y="{y+21}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="{TEXT}">{v}</text>')
                x += w
        s.append(f'<text x="{width-right}" y="{y+21}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="{MUTED}">{total} 键</text>')
    lx = left
    for col, lab in zip(colors, labels):
        s.append(f'<rect x="{lx}" y="{height-30}" width="12" height="12" rx="2" fill="{col}"/>')
        s.append(f'<text x="{lx+18}" y="{height-20}" font-family="system-ui,sans-serif" font-size="12" fill="{TEXT}">{lab}</text>')
        lx += 165
    s.append("</svg>")
    out.write_text("\n".join(s), encoding="utf-8")


def fig_wiki(util_rows, out: Path):
    comps = [r for r in util_rows if r["group"] == "s17_r30" and r["suite"] == "WikiText2"
             and r["metric"] == "ppl_ratio" and r.get("value") is not None]
    if not comps:
        return
    width, height = 760, 300
    left, right, top, bottom = 80, 40, 65, 55
    pw, ph = width - left - right, height - top - bottom
    lo = min(float(r["ci95_low"]) for r in comps + [{"ci95_low": 1.0}]) - 0.0006
    hi = max(float(r["ci95_high"]) for r in comps + [{"ci95_high": 1.05}]) + 0.0006
    def y(v): return top + ph - (v - lo) / (hi - lo) * ph
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="WikiText2 PPL ratios">',
         f'<rect width="100%" height="100%" fill="{SURFACE}"/>',
         f'<text x="{left}" y="26" font-family="system-ui,sans-serif" font-size="16" font-weight="600" fill="{TEXT}">s17_r30 WikiText2 PPL 相对 00 的比值（已核验 3 分支）</text>',
         f'<text x="{left}" y="44" font-family="system-ui,sans-serif" font-size="12" fill="{MUTED}">点：比值；竖线：95% 块级 bootstrap 区间；AB 缺失，判据 E 证据不足</text>']
    for tick in [round(lo + (hi - lo) * t, 4) for t in (0, .25, .5, .75, 1)]:
        yy = y(tick)
        s.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{left-8}" y="{yy+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="{MUTED}">{tick:.4f}</text>')
    # reference 1.0 and 1.05
    for ref, dash, label in ((1.0, "4 3", "1.00 (=00)"), (1.05, "7 4", "1.05 判据上限")):
        s.append(f'<line x1="{left}" y1="{y(ref):.1f}" x2="{width-right}" y2="{y(ref):.1f}" stroke="{TEXT}" stroke-dasharray="{dash}" stroke-width="1.1"/>')
        s.append(f'<text x="{width-right-2}" y="{y(ref)-5:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="{TEXT}">{label}</text>')
    n = len(comps)
    for i, r in enumerate(comps):
        cx = left + pw * (i + 0.5) / n
        v = float(r["value"]); cl = float(r["ci95_low"]); ch = float(r["ci95_high"])
        s.append(f'<line x1="{cx:.1f}" y1="{y(cl):.1f}" x2="{cx:.1f}" y2="{y(ch):.1f}" stroke="{BLUE}" stroke-width="2"/>')
        s.append(f'<circle cx="{cx:.1f}" cy="{y(v):.1f}" r="5.5" fill="{BLUE}" stroke="{SURFACE}" stroke-width="2"/>')
        s.append(f'<text x="{cx:.1f}" y="{y(v)-10:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="{TEXT}">{v:.6f}</text>')
        s.append(f'<text x="{cx:.1f}" y="{height-bottom+20}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="{TEXT}">{esc(r["branch_or_comparison"])}</text>')
    s.append("</svg>")
    out.write_text("\n".join(s), encoding="utf-8")


def read_csv_rows(path):
    import csv
    return list(csv.DictReader(open(path, encoding="utf-8")))


def main() -> None:
    rd = c.REPORT
    out = rd / "figures"
    out.mkdir(parents=True, exist_ok=True)
    geo = read_csv_rows(rd / "GEOMETRY.csv")
    fixed = [r for r in geo if r["pair_id"] == "M1W1"]
    fig_lengths(fixed, out / "fixed_pair_lengths.svg")
    results = c.read_json(rd / "RESULTS.json")
    fig_coverage(results["coverage_summary"], out / "coverage_by_suite.svg")
    util = read_csv_rows(rd / "UTILITY.csv")
    fig_wiki(util, out / "wikitext2_ppl_ratios.svg")
    print("figures written:", sorted(p.name for p in out.glob("*.svg")))


if __name__ == "__main__":
    main()
