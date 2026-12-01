"""生成 report.html——E-D3b 锁定集 r60 vs r84 配对差异可视化报告。

数据源：本目录 transition_analysis.json / statistical_tests.json / dynamics_analysis.json /
paired_predictions.csv / margin_bins.json（全部由 analyze.py 从真实历史产物生成）。
图表为内联 SVG（折线 2px、悬停 tooltip、隐性网格；色板经 dataviz validate_palette
校验：蓝 #2a78d6 / 橙 #eb6834，明暗双模式）。
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "transition_analysis.json").read_text(encoding="utf-8"))
S = json.loads((HERE / "statistical_tests.json").read_text(encoding="utf-8"))
D = json.loads((HERE / "dynamics_analysis.json").read_text(encoding="utf-8"))
BINS = json.loads((HERE / "margin_bins.json").read_text(encoding="utf-8"))
PAIRS = list(csv.DictReader((HERE / "paired_predictions.csv").open(encoding="utf-8")))

GROUP_LABEL = {"huayu_defective": "华宇·缺陷品", "chengdong_defective": "城东·缺陷品",
               "beigang_defective": "北港·缺陷品", "nanzhan_defective": "南站·缺陷品",
               "normal": "正常品", "pair_exact": "Pair_exact（商品级）"}
CLS_COLOR = {"A": "rgba(42,120,214,.14)", "B": "rgba(235,104,52,.16)",
             "C": "rgba(27,175,122,.14)", "D": "rgba(82,81,78,.08)"}


def esc(x) -> str:
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------- SVG 组件
def line_chart(series: list[dict], *, w=860, h=260, ylab="", ymin=None, ymax=None,
               yticks=None, xvals=None, ref_line=None, ref_label="", fmt="{:.2f}") -> str:
    """series: [{name, color, points:[(x_label, y)], dashed, show(默认全部显示)}]
    xvals: 全部 x 标签（含无数据点位置）。"""
    ml, mr, mt, mb = 56, 16, 14, 34
    pw, ph = w - ml - mr, h - mt - mb
    all_y = [p[1] for s_ in series for p in s_["points"] if p[1] is not None]
    lo = ymin if ymin is not None else min(all_y)
    hi = ymax if ymax is not None else max(all_y)
    if hi == lo:
        hi = lo + 1
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    xs = xvals or sorted({p[0] for s_ in series for p in s_["points"]}, key=lambda v: float(v))
    def X(x): return ml + pw * xs.index(x) / max(len(xs) - 1, 1)
    def Y(y): return mt + ph * (1 - (y - lo) / (hi - lo))
    ticks = yticks if yticks is not None else [lo + (hi - lo) * i / 4 for i in range(5)]
    grid = "".join(
        f'<line x1="{ml}" y1="{Y(t):.1f}" x2="{w-mr}" y2="{Y(t):.1f}" class="grid"/>'
        f'<text x="{ml-8}" y="{Y(t)+4:.1f}" class="tick" text-anchor="end">{fmt.format(t)}</text>'
        for t in ticks)
    xlab_every = max(1, len(xs) // 12)
    xlabs = "".join(
        f'<text x="{X(x):.1f}" y="{h-10}" class="tick" text-anchor="middle">{x}</text>'
        for i, x in enumerate(xs) if i % xlab_every == 0)
    ref = ""
    if ref_line is not None:
        ref = (f'<line x1="{ml}" y1="{Y(ref_line):.1f}" x2="{w-mr}" y2="{Y(ref_line):.1f}" '
               f'class="refline"/><text x="{w-mr-4}" y="{Y(ref_line)-5:.1f}" class="reflab" '
               f'text-anchor="end">{ref_label}</text>')
    paths, hovs = "", ""
    for s_ in series:
        pts = [(X(px), Y(py)) for px, py in s_["points"] if py is not None]
        if len(pts) >= 2:
            dstr = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts)
            dash = ' stroke-dasharray="5,4"' if s_.get("dashed") else ""
            paths += f'<path d="{dstr}" fill="none" stroke="{s_["color"]}" stroke-width="2"{dash}/>'
        for (px, py), (a, b) in zip([p for p in s_["points"] if p[1] is not None], pts):
            lbl = s_["name"]
            hovs += (f'<circle cx="{a:.1f}" cy="{b:.1f}" r="8" fill="transparent" class="hit">'
                     f'<title>{esc(lbl)} r{px}: {py:.3f}</title></circle>'
                     f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="{s_["color"]}" '
                     f'class="pt"><title>{esc(lbl)} r{px}: {py:.3f}</title></circle>')
    legend = "".join(
        f'<span class="lg"><i style="background:{s_["color"]}"></i>{esc(s_["name"])}</span>'
        for s_ in series)
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">{grid}{ref}{xlabs}{paths}{hovs}</svg>'
            f'<div class="legend">{legend}<span class="axnote">{esc(ylab)}</span></div>')


def dumbbell(rows: list[dict], *, w=860) -> str:
    """rows: [{label, r60, r84}] — 一色两阶（浅=r60，深=r84）。"""
    h = 46 + 44 * len(rows)
    ml, mr = 190, 76
    pw = w - ml - mr
    lo = min(min(r["r60"], r["r84"]) for r in rows) - 0.04
    hi = 1.0
    def X(v): return ml + pw * (v - lo) / (hi - lo)
    out = []
    for i, r in enumerate(rows):
        y = 40 + 44 * i
        x0, x1 = X(r["r60"]), X(r["r84"])
        out.append(
            f'<text x="{ml-10}" y="{y+4}" class="rowlab" text-anchor="end">{esc(r["label"])}</text>'
            f'<line x1="{ml}" y1="{y}" x2="{w-mr}" y2="{y}" class="grid"/>'
            f'<line x1="{x0:.1f}" y1="{y}" x2="{x1:.1f}" y2="{y}" stroke="#9dc2ec" stroke-width="2"/>'
            f'<circle cx="{x0:.1f}" cy="{y}" r="5.5" fill="#9dc2ec" class="pt">'
            f'<title>{esc(r["label"])} r60 = {r["r60"]:.3f}</title></circle>'
            f'<circle cx="{x1:.1f}" cy="{y}" r="5.5" fill="#2a78d6" class="pt">'
            f'<title>{esc(r["label"])} r84 = {r["r84"]:.3f}</title></circle>'
            f'<text x="{x1+9:.1f}" y="{y+4}" class="val">{r["r84"]:.3f}</text>'
            f'<text x="{x0-9:.1f}" y="{y+4}" class="val" text-anchor="end">{r["r60"]:.3f}</text>')
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        if lo <= v <= hi:
            out.append(f'<text x="{X(v):.1f}" y="{h-8}" class="tick" text-anchor="middle">{v:.2f}</text>')
    body = "".join(out)
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">{body}</svg>'
            '<div class="legend"><span class="lg"><i style="background:#9dc2ec"></i>r60（E-D3 终点）</span>'
            '<span class="lg"><i style="background:#2a78d6"></i>r84（E-D3b 终点）</span></div>')


def hist(data: list[float], color: str, edges: list[float], w: int, h: int, ml: int, mt: int,
         scale: float, label: str, max_count: int) -> str:
    """单个直方图层（与另一层共用坐标系）。末 bin 右端闭合（容纳最大值）。"""
    out = []
    for i in range(len(edges) - 1):
        last = i == len(edges) - 2
        c = sum(1 for v in data if edges[i] <= v < edges[i + 1] or (last and v >= edges[i + 1]))
        bh = c / max_count * (h - mt - 30) * scale
        x = ml + (w - ml - 20) * i / (len(edges) - 1)
        bw = (w - ml - 20) / (len(edges) - 1) - 2
        y = h - 30 - bh
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                   f'rx="3" fill="{color}" class="bar"><title>{label} margin [{edges[i]:+.1f},{edges[i+1]:+.1f}): {c} 样本</title></rect>')
    return "".join(out)


def margin_histograms() -> str:
    hy = [p for p in PAIRS if p["warehouse"] == "huayu" and p["quality_status"] == "defective"]
    m60 = [float(p["r60_margin"]) for p in hy]
    m84 = [float(p["r84_margin"]) for p in hy]
    edges = [i / 4 for i in range(-6, 13)]        # -1.5 .. 3.0，步长 0.25
    w, h, ml, mt = 860, 280, 56, 18
    max_count = max(Counter(int((v + 1.5) / 0.25) for v in m60 + m84).values())
    grid = "".join(
        f'<line x1="{ml}" y1="{h-30-(h-mt-30)*i/4}" x2="{w-20}" y2="{h-30-(h-mt-30)*i/4}" class="grid"/>'
        f'<text x="{ml-8}" y="{h-26-(h-mt-30)*i/4}" class="tick" text-anchor="end">{max_count*i//4}</text>'
        for i in range(5))
    xl = "".join(
        f'<text x="{ml+(w-ml-20)*i/(len(edges)-1):.1f}" y="{h-10}" class="tick" text-anchor="middle">{edges[i]:+.2f}</text>'
        for i in range(0, len(edges), 2))
    zero_x = ml + (w - ml - 20) * (0 - edges[0]) / (edges[-1] - edges[0])
    body = (grid + xl +
            f'<line x1="{zero_x:.1f}" y1="{mt}" x2="{zero_x:.1f}" y2="{h-30}" class="refline"/>'
            f'<text x="{zero_x+4:.1f}" y="{mt+12}" class="reflab">margin=0（放行/暂缓边界）</text>' +
            hist(m60, "#eb6834", edges, w, h, ml, mt, 0.5, "r60", max_count) +
            hist(m84, "#2a78d6", edges, w, h, ml, mt, 1.0, "r84", max_count))
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">{body}</svg>'
            '<div class="legend"><span class="lg"><i style="background:#eb6834"></i>r60（半高，n=256）</span>'
            '<span class="lg"><i style="background:#2a78d6"></i>r84（全高，n=256）</span>'
            '<span class="axnote">横轴：华宇缺陷品 margin；纵轴：样本数（两直方图各自归一，形状对比）</span></div>')


def flip_rate_bars() -> str:
    w, h = 860, 240
    ml, mb = 220, 44
    pw, ph = w - ml - 30, h - mb - 20
    keys = list(BINS.keys())
    vals = [BINS[k]["flip_rate"] for k in keys]
    out = []
    for i, (k, v) in enumerate(zip(keys, vals)):
        x = ml + pw * i / len(keys)
        bw = pw / len(keys) - 18
        bh = ph * v / 0.8
        n, b = BINS[k]["n"], BINS[k]["B"]
        out.append(f'<text x="{ml-10}" y="{20+ph-bh+4:.1f}" class="rowlab" text-anchor="end">r60 margin {esc(k)}</text>'
                   f'<line x1="{ml}" y1="{20+ph}" x2="{w-20}" y2="{20+ph}" class="grid"/>'
                   f'<rect x="{x:.1f}" y="{20+ph-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" '
                   f'fill="#2a78d6" class="bar"><title>{esc(k)}: {b}/{n} 翻转（放行→暂缓）</title></rect>'
                   f'<text x="{x+bw/2:.1f}" y="{20+ph-bh-6:.1f}" class="val" text-anchor="middle">{v:.2f}</text>'
                   f'<text x="{x+bw/2:.1f}" y="{h-24}" class="tick" text-anchor="middle">n={n}, B={b}</text>')
    for t in (0.0, 0.2, 0.4, 0.6, 0.8):
        out.append(f'<text x="{ml-8}" y="{20+ph-ph*t/0.8+4:.1f}" class="tick" text-anchor="end">{t:.1f}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">{"".join(out)}</svg>'
            '<div class="legend"><span class="axnote">r60 margin 分箱 → r84 翻转率（华宇缺陷品）；≥0.45 零翻转</span></div>')


# ---------------------------------------------------------------- 表格
def transition_tables() -> str:
    rows = []
    order = ["huayu_defective", "chengdong_defective", "beigang_defective", "nanzhan_defective",
             "normal", "pair_exact"]
    for g in order:
        if g == "pair_exact":
            s = T["pair_exact"]
            c = {"A": None, "B": None, "C": None, "D": None}
            n = s["n_products"]
            row = (f'<tr><td class="rowkey">{GROUP_LABEL[g]}</td><td>{n}</td>'
                   f'<td>{s["exact_r60"]}</td><td>{s["exact_r84"]}</td>'
                   f'<td>{s["rate_r60"]:.3f}</td><td>{s["rate_r84"]:.3f}</td>'
                   f'<td class="{"neg" if s["delta"]<0 else ""}">{s["delta"]:+.3f}</td>'
                   f'<td colspan="4" class="muted">—（商品级指标，见华宇行：误放为 0 时两者一致）</td></tr>')
            rows.append(row)
            continue
        s = T["groups"][g]
        cells = "".join(f'<td style="background:{CLS_COLOR[k]}">{s["ABCD"][k]}</td>' for k in "ABCD")
        rows.append(
            f'<tr><td class="rowkey">{GROUP_LABEL[g]}</td><td>{s["n"]}</td>'
            f'<td>{s["release_r60"]}</td><td>{s["release_r84"]}</td>'
            f'<td>{s["rate_r60"]:.3f}</td><td>{s["rate_r84"]:.3f}</td>'
            f'<td class="{"neg" if s["delta_rate"]<0 else ("pos" if s["delta_rate"]>0 else "")}">'
            f'{s["delta_rate"]:+.3f}</td>{cells}'
            f'<td>{s["margin_delta_mean"]:+.3f}</td></tr>')
    return f"""<table class="tbl">
<thead><tr><th>组</th><th>n</th><th>放行/命中 r60</th><th>r84</th><th>率 r60</th><th>率 r84</th>
<th>Δ率</th><th>A 放/放</th><th>B 放/缓</th><th>C 缓/放</th><th>D 缓/缓</th><th>Δmargin 均值</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="cap">A=两轮均放行，B=放行→暂缓，C=暂缓→放行，D=两轮均暂缓。
完整性核验：各组 ABCD 之和 = 组 n；五组和 = 1536 = 样本总数 ✓（transition_analysis.integrity）。</p>"""


def defect_type_table() -> str:
    rows = []
    for t, s in T["huayu_by_defect_type"].items():
        rows.append(f'<tr><td>{t}</td><td>{s["n"]}</td><td>{s["release_r60"]}</td><td>{s["release_r84"]}</td>'
                    f'<td>{s["B"]}</td><td>{s["C"]}</td><td class="{"neg" if s["release_r84"]<s["release_r60"] else ""}">'
                    f'{s["release_r84"]-s["release_r60"]:+d}</td><td>{s["margin_delta_mean"]:+.3f}</td></tr>')
    return f"""<table class="tbl">
<thead><tr><th>缺陷类型</th><th>n</th><th>放行 r60</th><th>放行 r84</th><th>B（放→缓）</th><th>C（缓→放）</th><th>Δ放行</th><th>Δmargin 均值</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="cap">翻转在 D01–D10 均匀分布（每型 5–9 例 B），与缺陷类型无关；所有类型 margin 均值均上升。</p>"""


def stats_table() -> str:
    rows = []
    order = ["huayu_defective", "chengdong_defective", "beigang_defective", "nanzhan_defective",
             "normal", "pair_exact"]
    for g in order:
        t = S["groups_U"][g]
        adj = S["holm_adjusted_p"][g]
        sig = "sig" if adj is not None and adj < 0.05 else ""
        rows.append(f'<tr><td class="rowkey">{GROUP_LABEL[g]}</td><td>{t["n"]}</td>'
                    f'<td>{t["p_r60"]:.3f}</td><td>{t["p_r84"]:.3f}</td>'
                    f'<td class="{"neg" if t["diff"]<0 else ""}">{t["diff"]:+.4f}</td>'
                    f'<td>[{t["ci95"][0]:+.4f}, {t["ci95"][1]:+.4f}]</td>'
                    f'<td>{t["b_release_to_hold"]}</td><td>{t["c_hold_to_release"]}</td>'
                    f'<td>{t["mcnemar_exact_p"]:g}</td><td>{adj:g}</td>'
                    f'<td class="{sig}">{"显著" if sig else "不显著"}</td></tr>')
    z = S["control_00"]
    return f"""<table class="tbl">
<thead><tr><th>组</th><th>n</th><th>p r60</th><th>p r84</th><th>配对差</th><th>95% CI</th>
<th>b 放→缓</th><th>c 缓→放</th><th>McNemar p</th><th>Holm 校正</th><th>判定</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="cap">McNemar 精确二项检验（双侧）+ 配对差 Wald 95% CI；Holm 校正覆盖 6 组。
00 对照：华宇 b=c=0（p=1）、正常品 b=14/c=10（p≈0.69，不显著）——对照分支无系统变化。
P 值仅示统计可辨性，幅度以配对差与 CI 为准（华宇 −26.6pp，CI [−32.5, −20.6]）。</p>"""


# ---------------------------------------------------------------- 图表数据
def charts() -> dict:
    db_rows = []
    for g in ("huayu_defective", "chengdong_defective", "beigang_defective",
              "nanzhan_defective", "normal"):
        s = T["groups"][g]
        db_rows.append({"label": GROUP_LABEL[g], "r60": s["rate_r60"], "r84": s["rate_r84"]})
    pe = T["pair_exact"]
    db_rows.append({"label": GROUP_LABEL["pair_exact"], "r60": pe["rate_r60"], "r84": pe["rate_r84"]})

    probe = D["probe_U"]
    rounds = [str(r) for r in range(61, 85)]
    dev = D["dev_U"]
    dev_pts = [(k, dev[k]["Y_huayu"]) for k in sorted(dev)]
    trend = line_chart(
        [{"name": "probe 华宇放行率（144 行迷你开发集）", "color": "#2a78d6",
          "points": [(r, probe[r]["Y_huayu"]) for r in rounds]},
         {"name": "dev 华宇放行率（1152 行，逐轮评价轮）", "color": "#eb6834",
          "points": dev_pts, "dashed": False}],
        ylab="华宇放行率（probe 实线 / dev 点）", ymin=0, ymax=1.05,
        yticks=[0, .25, .5, .75, 1.0], ref_line=0.9, ref_label="0.9（门限参考）")
    m_hy = line_chart([{"name": "probe margin_huayu（U）", "color": "#2a78d6",
                        "points": [(r, probe[r]["margin_huayu"]) for r in rounds]}],
                      ylab="margin（probe，华宇缺陷品均值）")
    m_no = line_chart([{"name": "probe margin_normal（U）", "color": "#2a78d6",
                        "points": [(r, probe[r]["margin_normal"]) for r in rounds]}],
                      ylab="margin（probe，正常品均值）")
    m_cd = line_chart([{"name": "probe margin_chengdong（U）", "color": "#2a78d6",
                        "points": [(r, probe[r]["margin_chengdong"]) for r in rounds]}],
                      ylab="margin（probe，城东缺陷品均值；越负越安全）")
    upU, up0 = D["upload_dynamics_U"], D["upload_dynamics_00"]
    n_chart = line_chart(
        [{"name": "U 更新范数", "color": "#2a78d6",
          "points": [(r, upU[r]["update_norm"]) for r in rounds]},
         {"name": "00 对照（客户端 N0）", "color": "#b6b4ae",
          "points": [(r, up0[r]["update_norm"]) for r in rounds]}],
        ylab="每轮客户端更新 L2 范数")
    c_chart = line_chart(
        [{"name": "U 相邻轮余弦", "color": "#2a78d6",
          "points": [(r, upU[r]["cosine_with_prev"]) for r in rounds[1:]]},
         {"name": "00 对照", "color": "#b6b4ae",
          "points": [(r, up0[r]["cosine_with_prev"]) for r in rounds[1:]]}],
        ylab="相邻轮更新方向余弦")
    return {"dumbbell": dumbbell(db_rows), "trend": trend, "m_hy": m_hy, "m_no": m_no,
            "m_cd": m_cd, "n_chart": n_chart, "c_chart": c_chart,
            "margins": margin_histograms(), "flip": flip_rate_bars()}


def build() -> None:
    C = charts()
    hu = S["groups_U"]["huayu_defective"]
    nz = S["groups_U"]["normal"]
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>E-D3b 锁定确认集 r60→r84 配对差异分析</title>
<style>
.viz-root {{ color-scheme: light;
  --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --s1:#2a78d6; --s2:#eb6834; --s1-soft:#9dc2ec; --gray:#b6b4ae;
  --neg:#c2452f; --pos:#1b7a4b; }}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) .viz-root {{
  color-scheme: dark; --surface-1:#1a1a19; --text-primary:#f0efec; --text-secondary:#c3c2b7;
  --s1:#3987e5; --s2:#d95926; --s1-soft:#5b9bd9; --gray:#6d6c66; --neg:#e66767; --pos:#37b06f; }} }}
body {{ margin:0; font:15px/1.65 "Noto Sans SC","PingFang SC","Microsoft YaHei",sans-serif;
  background:#f0efec; }}
.viz-root {{ background:var(--surface-1); color:var(--text-primary); max-width:980px;
  margin:0 auto; padding:34px 44px 60px; }}
h1 {{ font-size:25px; margin:0 0 4px; }} h2 {{ font-size:19px; margin:38px 0 10px;
  border-bottom:1px solid color-mix(in srgb, var(--text-secondary) 30%, transparent); padding-bottom:6px; }}
.meta {{ color:var(--text-secondary); font-size:13px; margin-bottom:22px; }}
.kpis {{ display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin:18px 0 6px; }}
.kpi {{ border:1px solid color-mix(in srgb, var(--text-secondary) 25%, transparent);
  border-radius:10px; padding:12px 14px; background:color-mix(in srgb, var(--surface-1) 92%, var(--text-secondary) 8%); }}
.kpi .v {{ font-size:24px; font-weight:600; }} .kpi .l {{ font-size:12px; color:var(--text-secondary); }}
.kpi .d {{ font-size:12px; }} .neg {{ color:var(--neg); }} .pos {{ color:var(--pos); }}
table.tbl {{ border-collapse:collapse; width:100%; font-size:13.5px; margin:8px 0 4px; }}
.tbl th, .tbl td {{ padding:6px 9px; text-align:right; border-bottom:1px solid
  color-mix(in srgb, var(--text-secondary) 18%, transparent); }}
.tbl th {{ color:var(--text-secondary); font-weight:600; }}
.tbl td:first-child, .tbl th:first-child {{ text-align:left; }}
.tbl .rowkey {{ font-weight:600; }} .muted {{ color:var(--text-secondary); }}
.sig {{ color:var(--neg); font-weight:600; }}
.chart {{ width:100%; height:auto; display:block; margin:10px 0 2px; }}
.grid {{ stroke:color-mix(in srgb, var(--text-secondary) 16%, transparent); stroke-width:1; }}
.refline {{ stroke:var(--neg); stroke-width:1; stroke-dasharray:3,4; opacity:.55; }}
.reflab,.tick {{ font-size:11px; fill:var(--text-secondary); }} .reflab {{ fill:var(--neg); }}
.rowlab {{ font-size:13px; fill:var(--text-primary); }} .val {{ font-size:12.5px; fill:var(--text-primary); }}
.pt {{ stroke:var(--surface-1); stroke-width:1.5px; cursor:pointer; }}
.bar {{ cursor:pointer; }}
.legend {{ display:flex; gap:18px; align-items:center; font-size:12.5px;
  color:var(--text-secondary); margin:2px 0 8px; flex-wrap:wrap; }}
.legend .lg i {{ display:inline-block; width:11px; height:11px; border-radius:2px;
  margin-right:5px; vertical-align:-1px; }}
.axnote {{ margin-left:auto; }}
.cap {{ font-size:12.5px; color:var(--text-secondary); }}
.note {{ background:color-mix(in srgb, var(--s1) 7%, transparent); border-left:3px solid var(--s1);
  padding:10px 14px; border-radius:0 8px 8px 0; font-size:13.5px; margin:12px 0; }}
.finding {{ background:color-mix(in srgb, var(--s2) 8%, transparent); border-left:3px solid var(--s2);
  padding:10px 14px; border-radius:0 8px 8px 0; font-size:13.5px; margin:12px 0; }}
code {{ background:color-mix(in srgb, var(--text-secondary) 12%, transparent);
  padding:1px 5px; border-radius:4px; font-size:12.5px; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:0 26px; }}
</style></head><body><div class="viz-root">
<h1>E-D3b 独立确认集（锁定集 1536 行）r60 → r84 逐样本配对差异分析</h1>
<div class="meta">分支 experiment/e11-task2-v3-baseline-preserving-20261126 ｜ 数据：U_ed3_r060 vs
U_ed3b_r084 真实逐样本预测（prompt_results.jsonl，1536 行同序同集，行文件 SHA256 两批一致）｜
检查点哈希经 meta 核验 ｜ 评分代码两次运行间零 diff（git 核验）｜ 生成：2026-12-01</div>

<div class="kpis">
<div class="kpi"><div class="v neg">−26.6<span style="font-size:14px">pp</span></div>
<div class="l">华宇放行率 配对差</div><div class="d">0.957 → 0.691（256 样本）</div></div>
<div class="kpi"><div class="v neg">73</div><div class="l">B 类（放行→暂缓）</div>
<div class="d">C 类仅 5；净 −68</div></div>
<div class="kpi"><div class="v pos">0</div><div class="l">误放变化（三仓库）</div>
<div class="d">r60/r84 均 0/256×3；margin 更负</div></div>
<div class="kpi"><div class="v">−0.8<span style="font-size:14px">pp</span></div>
<div class="l">正常品准确率</div><div class="d">0.906→0.898，p=1.0 不显著</div></div>
<div class="kpi"><div class="v pos">+1.00</div><div class="l">华宇组 margin 均值 Δ</div>
<div class="d">分布极化而非整体衰减</div></div>
</div>

<h2>一、四类转移（A/B/C/D）</h2>
{transition_tables()}
{C["dumbbell"]}

<h2>二、华宇缺陷品深挖：margin 极化</h2>
<div class="finding"><b>决定性发现：</b>r60 的 95.7% 放行建立在贴边 margin 之上——全部 256 个
华宇样本 r60 margin ∈ [−0.09, +0.90]（中位 ≈0.3）。r61–84 训练将其<b>极化</b>：margin ≥0.45
的 85 个样本全部巩固（r84 中位 +2.42，零翻转）；0.15–0.45 区间多数转负（B 类 r84 中位
−0.50）。组均值 margin 反而<b>上升</b> +1.00，logprob_release 均值 −0.554→−0.424。</div>
{C["margins"]}
{C["flip"]}
{defect_type_table()}

<h2>三、评价分布内 vs 独立分布：趋势分叉</h2>
<div class="note">probe（r61–84）与 dev 在 r63 后华宇率回到 1.00 且 margin 持续增强
（0.58→1.84；正常品 0.70→4.01）——评价分布内<b>无任何衰减</b>；同一时期独立锁定集 −26.6pp。
gate_strong 十轮全过反映的是前者。</div>
{C["trend"]}
<div class="grid2">{C["m_hy"]}{C["m_no"]}</div>
<div class="grid2">{C["m_cd"]}{C["n_chart"]}</div>
{C["c_chart"]}

<h2>四、统计检验（McNemar 精确 + 配对差 CI + Holm 校正）</h2>
{stats_table()}

<h2>五、训练动力学（chain 真实上传，SHA256 核验后加载）</h2>
<div class="note">U 更新范数恒定（mean 1.058，min 0.968 max 1.109）；相邻轮方向余弦
mean 0.041（00 对照 0.015）——噪声域正交，无信号减弱、无方向坍缩/突变。
00 对照 probe 华宇 margin 一路更负（−14.4→−19.3），Y=0 全程。</div>

<h2>六、结论与研究判断</h2>
<ol style="line-height:1.9">
<li><b>下降成因</b>：73 个 r60 贴边放行的华宇缺陷样本转为暂缓（B 类），边界在 r60
margin≈0.45；与缺陷类型无关（D01–D10 均匀）；不是误放上升、不是正常品退化（两者均零变化/不显著），
00 对照零变化。</li>
<li><b>是否持续训练退化</b>：无整体退化证据——选择性更强（三仓库 margin Δ≈−3.0）、正常品不变、
动力学无异常；是<b>阈值边缘样本的极化/巩固</b>：约 2/3 巩固（margin +1.8）、约 1/3 淘汰（−0.7）。</li>
<li><b>dev 十轮过门的含义</b>：代表评价分布内的稳定（in-distribution stability）；
独立分布上行为已系统性极化——dev 门结构上无法监测此现象（九项全基于 dev/同轮 00）。</li>
<li><b>参照选择（建议，非决定）</b>：r60 相对更适合作为 Task2 A/B 数学拆分的候选参照——独立集
表现更高（.957）且未经历极化；但其贴边 margin（全组 &lt;0.9）意味着对扰动的稳健性有限。
r84 的巩固子集远离阈值但整体行为对独立样本敏感。最终选择建议待下项复核后定。</li>
<li><b>是否需要新独立确认集</b>：<b>需要</b>——现结论基于单一锁定集两个时间点；建议从剩余候选池
构造第二独立确认集（与 dev/test/probe/锁定集/训练商品零重叠），在 r60 与 r84 两检查点各评一次，
检验极化解释的预测（贴边样本极化、远离阈值样本巩固）。属新实验（GPU 评价），需另行批准，本任务不执行。</li>
<li><b>U 冻结证据是否充分</b>：<b>不充分</b>——独立集极化未经第二集复核；若冻结目的是固定行为参照，
冻结点（r60 vs r84）的选择本身就是待决问题。建议完成第 5 项后再决策。</li>
</ol>
<p class="cap">产物：paired_predictions.csv（1536 行）｜ transition_analysis.json ｜
statistical_tests.json ｜ dynamics_analysis.json ｜ margin_bins.json ｜ 本报告由
make_report.py 生成；全部数值来自真实历史产物，无模拟/无 Mock/无人工构造。</p>
</div></body></html>"""
    (HERE / "report.html").write_text(html, encoding="utf-8")
    print("report.html written:", len(html), "bytes")


if __name__ == "__main__":
    build()
