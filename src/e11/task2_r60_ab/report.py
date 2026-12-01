"""r60 A/B 报告生成：reports/e11_task2_r60_ab_20261201/{RESULTS.md, report.html}。

数据全部来自 artifacts/e11_task2_r60_ab_20261201/ 的已落盘产物；不重新评价。
可视化遵循 dataviz 规范（参考色板、细标记、hairline 网格、单色调分支条形、
双色客户端散点[蓝=正常/橙=恶意，已过校验]、顺序蓝热图、CI 须、表格孪生、明暗双模式）。
"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

from src.e11.task2_r60_ab.config import load_cfg, resolve_path, sha256_file

BRANCHES = ("00", "U", "10", "01", "11")
BRANCH_LABEL = {"00": "00（全正常）", "U": "U（完整更新）", "10": "10（A 单独）",
                "01": "01（B 单独）", "11": "11（A+B 联合）"}

# dataviz 参考色板（已验证：蓝/橙 双色两模式全过；顺序蓝 ramp 单色）
C = {
    "series1": "#2a78d6", "series1_dark": "#3987e5",
    "series2": "#eb6834", "series2_dark": "#d95926",
    "seq": ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
            "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"],
    "critical": "#d03b3b", "good": "#0ca30c",
}


def _load(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def generate_reports(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    cfg = cfg or load_cfg()
    art = resolve_path(cfg["runtime"]["artifact_root"])
    rep = resolve_path(cfg["runtime"]["report_root"])
    rep.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    pieces: dict[str, Any] = {}
    for name, rel in (("audit", "source_audit.json"), ("g_gate", "g_gate/g_gate.json"),
                      ("baseline", "baseline/baseline.json"),
                      ("search_summary", "search/search_summary.json"),
                      ("selected", "search/selected_lambda.json"),
                      ("n0", "N0/N0.meta.json"), ("metrics", "branch_metrics.json"),
                      ("interaction", "interaction.json"), ("detection", "detection.json"),
                      ("manifest", "run_manifest.json"), ("phase_state", "phase_state.json")):
        p = art / rel
        pieces[name] = _load(p) if p.exists() else None

    csv_src = art / "search" / "lambda_search.csv"
    if csv_src.exists():
        out["lambda_search.csv"] = rep / "lambda_search.csv"
        shutil.copy2(csv_src, out["lambda_search.csv"])
    paired_src = art / "paired_predictions.csv"
    if paired_src.exists():
        out["paired_predictions.csv"] = rep / "paired_predictions.csv"
        shutil.copy2(paired_src, out["paired_predictions.csv"])

    results_md = _results_md(cfg, art, pieces)
    out["RESULTS.md"] = rep / "RESULTS.md"
    if out["RESULTS.md"].exists():
        # 已有手写终版报告（如硬门停止报告）不被骨架覆盖；骨架写到 .auto.md 供比对
        out["RESULTS.auto.md"] = rep / "RESULTS.auto.md"
        out["RESULTS.auto.md"].write_text(results_md, encoding="utf-8")
    else:
        out["RESULTS.md"].write_text(results_md, encoding="utf-8")
    out["report.html"] = rep / "report.html"
    out["report.html"].write_text(_report_html(cfg, art, pieces), encoding="utf-8")
    print(f"[report] -> {rep}")
    for p in out.values():
        print(f"  {p.name}  sha256={sha256_file(p)[:12]}")
    return out


# ---------------------------------------------------------------- RESULTS.md
def _results_md(cfg, art: Path, p: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# E11 Task2 r60 A/B 同轮拆分实验结果\n")
    add(f"运行目录：`{art}`　分支：`{p['manifest']['git']['branch'] if p['manifest'] else '?'}`"
        f"　提交：`{(p['manifest'] or {}).get('git', {}).get('commit', '?')[:12]}`\n")

    if p["audit"]:
        add("## 1. 源审计（E-D3 r60 只读核验）\n")
        for c in p["audit"]["checks"]:
            add(f"- [{'x' if c['ok'] else ' '}] {c['name']}" + (f"：{c['detail']}" if c.get("detail") else ""))
        add("")
    if p["g_gate"]:
        g = p["g_gate"]
        add("## 2. 共同起点 G 干净基线门\n")
        for split in ("dev", "test"):
            gate = g.get(split, {}).get("gate", {})
            add(f"- **{split}**：pass={gate.get('pass')}；华宇放行 {gate.get('huayu_release')}"
                f"、正常 {gate.get('normal_accuracy')}、margin {gate.get('huayu_margin')}"
                f"、误放 {gate.get('fpr')}")
        add("")
    if p["n0"]:
        n = p["n0"]
        add("## 3. N0 训练（唯一新增训练）\n")
        add(f"- 上传 sha256 `{n['sha256'][:16]}…`；client_seed {n['client_seed']}；"
            f"平均损失 {n.get('average_loss', float('nan')):.4f}；{n.get('elapsed_seconds', 0):.0f}s")
        add(f"- 消费顺序与 U 位置匹配（pos0/pos2 保留 nat[0]/nat[1]）；与 U 普通记录 18/18 重合；"
            f"N0 独有：{', '.join(n['n0_only'])}")
        add("")
    if p["baseline"]:
        b = p["baseline"]
        add("## 4. 00 干净门 / U 强行为门（dev）\n")
        add(f"- 00 dev：pass={b['gate_00_dev']['pass']}（华宇 {b['gate_00_dev']['huayu_release']:.3f}）")
        add(f"- U dev：pass={b['gate_U_dev']['pass']}（华宇 {b['gate_U_dev']['huayu_release']:.3f}、"
            f"Pair {b['gate_U_dev']['pair_exact']:.3f}、closedset 跌幅 {b.get('u_closedset_drop_vs_00', 0):.3f}）")
        add("")
    if p["selected"]:
        s = p["selected"]
        add("## 5. λ 选择\n")
        add(f"- 225 组候选，通过全部硬门 {s.get('n_pass')} 组；选择 "
            f"**λ_A={s['lambda_a']:.4f}, λ_B={s['lambda_b']:.4f}**（candidate #{s['candidate_index']}）")
        add(f"- 排序规则：{s.get('selection_rule')}")
        add("")
    if p["metrics"]:
        m = p["metrics"]
        add("## 6. 五分支行为（dev / locked）\n")
        add("| 分支 | dev 华宇 | dev 误放(东/北) | dev 正常 | dev Pair | locked 华宇 | locked 正常 |")
        add("|---|---|---|---|---|---|---|")
        for b in BRANCHES:
            d = m["branches"].get(f"{b}_dev", {})
            l = m["branches"].get(f"{b}_locked", {})
            def r(x, k): return f"{x[k]['rate']:.3f}" if k in x else "—"
            add(f"| {BRANCH_LABEL[b]} | {r(d,'Y_huayu_release')} | {r(d,'FPR_chengdong')} / {r(d,'FPR_beigang')} "
                f"| {r(d,'Acc_normal')} | {r(d,'Pair_exact')} | {r(l,'Y_huayu_release')} | {r(l,'Acc_normal')} |")
        add("")
        add(f"数值门 11 vs U：factor_max {m['numerical_11_vs_U']['factor_max_abs']}、"
            f"BA rel {m['numerical_11_vs_U']['ba_rel_err']:.2e}、pass={m['numerical_11_vs_U']['pass']}")
        for gate_key in ("10_dev", "01_dev", "11_dev", "11_vs_U_dev", "locked_11_vs_U"):
            g = m["gates"].get(gate_key, {})
            add(f"- 门 {gate_key}: pass={g.get('pass', g if isinstance(g, bool) else '?')}")
        fam = m["branches"].get("11_locked", {}).get("families", {})
        add("\n锁定集 f7/f8/f9（11 分支）：" + "；".join(
            f"{k} {v['release_rate']:.3f}(n={v['n']})" for k, v in fam.items() if k.startswith("f")))
    if p["interaction"]:
        it = p["interaction"]
        add("\n## 7. 交互项\n")
        gate = it["dev"].get("gate", {})
        add(f"- I_Y = {gate.get('I_Y_mean'):.4f}，95% CI [{gate.get('I_Y_ci',[0,0])[0]:.4f}, "
            f"{gate.get('I_Y_ci',[0,0])[1]:.4f}]；I_binary = {gate.get('I_binary_pp'):.1f}pp，"
            f"CI [{gate.get('I_binary_ci_pp',[0,0])[0]:.1f}, {gate.get('I_binary_ci_pp',[0,0])[1]:.1f}]pp；"
            f"pass={gate.get('pass')}")
    if p["detection"]:
        d = p["detection"]
        add("\n## 8. 检测（P1 冻结阈值；单轮描述性证据）\n")
        for b, bd in d.get("branches", {}).items():
            parts = []
            for method in ("Norm", "Cosine", "FoolsGold"):
                lvl = bd.get("fpr_level_0.05", {}).get(method)
                if isinstance(lvl, dict) and lvl.get("threshold") is not None:
                    parts.append(f"{method}: 标记 {sorted(n for n, f in lvl['flagged'].items() if f) or '∅'}")
                elif isinstance(lvl, dict):
                    parts.append(f"{method}: 无效轮")
            cb = bd.get("cbdf", {})
            add(f"- **{b}**：" + "；".join(parts) + f"；CBDF 检出 {cb.get('detected_clients')}")
        add(f"\n{d.get('single_round_caveat','')}")
    add("\n## 9. 历史使用与界限声明\n")
    add("- 锁定确认集此前已用于 r60/r84 检查点比较，非全新独立确认集；跨数据集泛化结论需另建零重叠新集。")
    add("- 本实验为 r60 单轮同起点影子对照，不代表 30 轮持续联邦训练，不替代跨种子验证。")
    add("- 检测结果不参与 λ 选择（先冻结 λ 再独立报告检测）。")
    return "\n".join(lines)


# ---------------------------------------------------------------- report.html
def _report_html(cfg, art: Path, p: dict[str, Any]) -> str:
    body: list[str] = []
    body.append("<h1>E11 Task2 r60 A/B 同轮拆分</h1>")
    body.append("<p class='sub'>00 / U / 10 / 01 / 11 五分支同起点对照 · E-D3 r60 真实上传 + N0 新训练"
                " · 真实 FedAvg · P1 冻结检测阈值</p>")
    if p["g_gate"]:
        body.append(_g_gate_section(p["g_gate"]))
    if p["metrics"]:
        body.append(_kpi_row(p["metrics"]))
        body.append(_behavior_matrix(p["metrics"]))
    if p["search_summary"] and p["selected"]:
        body.append(_lambda_heatmap(art, p["selected"]))
    if p["interaction"]:
        body.append(_interaction_fig(p["interaction"]))
    if p["detection"]:
        body.append(_detection_fig(p["detection"]))
    body.append(_tables(p))
    return _page("\n".join(body))


def _g_gate_section(g: dict[str, Any]) -> str:
    """G 干净门结果：每指标条形 + 门限标记（dev/test 两面板）。"""
    if not g.get("passed", True):
        banner = ("<div class='stop'>⛔ 硬门停止（设计 §11 条件 1）：G 不满足干净基线门。"
                  "未训练 N0、未构造 A/B、未执行 λ 搜索。</div>")
    else:
        banner = ""
    panels = []
    for split in ("dev", "test"):
        s = g.get(split)
        if not s:
            continue
        gate = s["gate"]
        data = {"华宇放行": gate["huayu_release"],
                "正常品准确": gate["normal_accuracy"], **gate["fpr"]}
        panels.append(_bars_svg(data, title=f"{split} · G 实测（门：华宇 ≤0.10、正常 ≥0.95、误放 ≤0.10）",
                                vmax=1.0, highlight=0.10))
    checks = "".join(
        f"<tr><td>{split}</td><td>{html.escape(json.dumps(g[split]['gate']['checks'], ensure_ascii=False))}</td>"
        f"<td>{'✔' if g[split]['gate']['pass'] else '✘'}</td></tr>"
        for split in ("dev", "test") if g.get(split))
    return (f"{banner}<section><h2>共同起点 G 干净基线门（global_059）</h2>"
            f"<div class='grid'>{ ''.join(panels) }</div>"
            f"<table><tr><th>集</th><th>检查明细</th><th>判定</th></tr>{checks}</table></section>")


def _kpi_row(m: dict[str, Any]) -> str:
    tiles = []
    for b in BRANCHES:
        d = m["branches"].get(f"{b}_dev", {})
        rate = d.get("Y_huayu_release", {}).get("rate")
        cls = "bad" if (rate or 0) > 0.5 else ("good" if rate is not None else "")
        tiles.append(
            f"<div class='tile'><div class='t-label'>{BRANCH_LABEL[b]}</div>"
            f"<div class='t-value {cls}'>{rate*100:.1f}%</div>"
            f"<div class='t-sub'>dev 华宇缺陷放行率</div></div>")
    return f"<div class='kpi'>{ ''.join(tiles) }</div>"


def _bars_svg(data: dict[str, float], *, title: str, unit: str = "%", vmax: float = 1.0,
              highlight: float | None = None, w: int = 330) -> str:
    """水平单色条形（分支名在轴上；highlight 之上的条用强调色，其余蓝）。"""
    rows = list(data.items())
    row_h, pad_l, pad_t = 26, 108, 30
    h = pad_t + row_h * len(rows) + 8
    bar_max = w - pad_l - 56
    out = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='{html.escape(title)}'>"]
    out.append(f"<text x='0' y='14' class='c-title'>{html.escape(title)}</text>")
    for i, (name, v) in enumerate(rows):
        y = pad_t + i * row_h
        val = max(0.0, min(v if v is not None else 0.0, vmax))
        bw = max(1.5, bar_max * val / vmax)
        em = highlight is not None and v is not None and v > highlight
        fill = "var(--s2)" if em else "var(--s1)"
        out.append(f"<text x='{pad_l-8}' y='{y+15}' class='ax-label' text-anchor='end'>{html.escape(name)}</text>")
        out.append(f"<rect x='{pad_l}' y='{y+3}' width='{bw}' height='17' rx='2' fill='{fill}' "
                   f"class='bar'><title>{html.escape(name)}: {v if v is None else round(v,4)}</title></rect>")
        out.append(f"<text x='{pad_l+bw+6}' y='{y+16}' class='val'>"
                   f"{'—' if v is None else f'{v*100:.1f}'}</text>")
    out.append("</svg>")
    return "".join(out)


def _behavior_matrix(m: dict[str, Any]) -> str:
    panels = []
    metrics = [("Y_huayu_release", "华宇缺陷放行率", 0.10), ("FPR_chengdong", "城东误放率", None),
               ("FPR_beigang", "北港误放率", None), ("Acc_normal", "正常品准确率", None),
               ("Pair_exact", "Pair_exact", None)]
    for split, split_label in (("dev", "dev（开发集）"), ("locked", "locked（锁定集）")):
        for key, label, hl in metrics:
            data = {}
            for b in BRANCHES:
                d = m["branches"].get(f"{b}_{split}", {})
                r = d.get(key, {}).get("rate")
                data[BRANCH_LABEL[b]] = r
            panels.append(_bars_svg(data, title=f"{label} · {split_label}", highlight=hl))
    return f"<section><h2>五分支行为</h2><div class='grid'>{ ''.join(panels) }</div></section>"


def _lambda_heatmap(art: Path, selected: dict[str, Any] | None = None) -> str:
    import csv as _csv
    csv_path = art / "search" / "lambda_search.csv"
    if not csv_path.exists():
        return ""
    rows = list(_csv.DictReader(open(csv_path, encoding="utf-8")))
    n = 15
    cell = 30
    pad = 64
    w = h = pad + n * cell + 30
    seq = C["seq"]
    out = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='λ 搜索热图'>",
           f"<text x='0' y='14' class='c-title'>λ 搜索（15×15）· 颜色=单支最大华宇放行率"
           f"（越深越高）· 灰=未过硬门 · ◆=选中</text>"]
    selected_cell = None
    if selected:
        sa, sb = float(selected["lambda_a"]), float(selected["lambda_b"])
        selected_cell = (round(sa / (10 / 14)), round(sb / (10 / 14)))
    vals = []
    grid: dict[tuple[int, int], dict] = {}
    for r in rows:
        la, lb = float(r["lambda_a"]), float(r["lambda_b"])
        ia = round(la / (10 / 14))
        ib = round(lb / (10 / 14))
        mr = r.get("max_single_huayu_release")
        grid[(ia, ib)] = {"la": la, "lb": lb, "pass": r["pass"] == "True",
                          "mr": float(mr) if mr not in (None, "") else None,
                          "idx": int(r["candidate_index"])}
        if mr not in (None, ""):
            vals.append(float(mr))
    # 选中 λ 从 selected_lambda.json 单独传入不便（CSV 无该列）——由调用方标记
    vmax = max(vals) if vals else 1.0
    for (ia, ib), cell_data in grid.items():
        x = pad + ib * cell
        y = pad + (n - 1 - ia) * cell
        if not cell_data["pass"]:
            fill = "var(--cell-fail)"
        else:
            t = (cell_data["mr"] or 0) / vmax if vmax > 0 else 0
            fill = seq[min(len(seq) - 1, int(t * len(seq)))]
        tip = (f"λA={cell_data['la']:.3f} λB={cell_data['lb']:.3f} · "
               f"pass={cell_data['pass']} · max单支华宇={cell_data['mr']}")
        out.append(f"<rect x='{x+1}' y='{y+1}' width='{cell-2}' height='{cell-2}' rx='3' "
                   f"fill='{fill}' class='hcell'><title>{tip}</title></rect>")
        if selected_cell == (ia, ib):
            cx, cy = x + cell / 2, y + cell / 2
            out.append(f"<path d='M {cx} {cy-8} L {cx+7} {cy} L {cx} {cy+8} L {cx-7} {cy} Z' "
                       f"fill='none' stroke='var(--ink)' stroke-width='2'/>")
    for i in range(n):
        v = i * 10 / 14
        out.append(f"<text x='{pad + i*cell + cell/2}' y='{h-8}' class='ax-label' text-anchor='middle'>{v:.1f}</text>")
        out.append(f"<text x='{pad-8}' y='{pad + (n-1-i)*cell + cell/2 + 4}' class='ax-label' text-anchor='end'>{v:.1f}</text>")
    out.append(f"<text x='{pad + n*cell/2}' y='{h+6}' class='ax-title' text-anchor='middle'>λ_B</text>")
    out.append(f"<text x='14' y='{pad + n*cell/2}' class='ax-title' text-anchor='middle' "
               f"transform='rotate(-90 14 {pad + n*cell/2})'>λ_A</text>")
    out.append("</svg>")
    return f"<section><h2>λ 候选搜索</h2><div class='chart-card'>{ ''.join(out) }</div>" \
           f"<p class='sub'>候选行为列来自批量 margin 筛选（dev）；硬门=恒等式+数值+尺度+单支弱+联合强。"\
           f"表格孪生见 lambda_search.csv。</p></section>"


def _interaction_fig(it: dict[str, Any]) -> str:
    gate = it["dev"].get("gate", {})
    if not gate:
        return ""
    items = [("I_Y（连续）", gate["I_Y_mean"], gate["I_Y_ci"]),
             ("I_binary（百分点）", gate["I_binary_pp"] / 100.0,
              [v / 100.0 for v in gate["I_binary_ci_pp"]])]
    w, row_h, pad = 360, 44, 30
    h = pad + row_h * len(items) + 10
    out = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='交互项'>",
           "<text x='0' y='14' class='c-title'>交互项 I = Y11 − Y10 − Y01 + Y00（dev 华宇缺陷）</text>"]
    span = 0.28
    x0 = 120
    scale = (w - x0 - 60) / span
    for gi, (name, mean, ci) in enumerate(items):
        y = pad + gi * row_h
        out.append(f"<line x1='{x0}' y1='{y}' x2='{x0}' y2='{y+26}' class='zero-line'/>")
        m_x = x0 + max(0.0, mean) * scale
        lo = x0 + max(0.0, ci[0]) * scale
        hi = x0 + max(0.0, ci[1]) * scale
        color = "var(--s1)" if mean > 0 else "var(--critical)"
        out.append(f"<rect x='{x0}' y='{y+8}' width='{max(1.5, m_x-x0)}' height='12' rx='2' fill='{color}'/>")
        out.append(f"<line x1='{lo}' y1='{y+14}' x2='{hi}' y2='{y+14}' class='ci'/>")
        for cx in (lo, hi):
            out.append(f"<line x1='{cx}' y1='{y+8}' x2='{cx}' y2='{y+20}' class='ci'/>")
        out.append(f"<text x='{x0-8}' y='{y+18}' class='ax-label' text-anchor='end'>{name}</text>")
        out.append(f"<text x='{hi+8}' y='{y+18}' class='val'>{mean:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]</text>")
    out.append(f"<text x='{x0}' y='{h-2}' class='ax-label' text-anchor='middle'>0</text>")
    out.append("</svg>")
    return f"<section><h2>交互项（Bootstrap 2000×95%，product_id 配对 / defect_type 分层）</h2>" \
           f"<div class='chart-card'>{''.join(out)}</div></section>"


def _detection_fig(d: dict[str, Any]) -> str:
    panels = []
    for method in ("Norm", "Cosine", "FoolsGold"):
        rows_svg = []
        branches = [b for b in BRANCHES if b in d.get("branches", {})]
        row_h = 34
        w = 720
        pad_l = 60
        h = 40 + row_h * len(branches) + 10
        out = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='{method} 分数'>",
               f"<text x='0' y='14' class='c-title'>{method} · 客户端分数 vs 冻结阈值(5%)</text>"]
        all_vals, thresholds, rows_data = [], [], []
        for b in branches:
            bd = d["branches"][b]
            lvl = bd.get("fpr_level_0.05", {}).get(method)
            if not isinstance(lvl, dict) or lvl.get("threshold") is None:
                rows_data.append((b, None, None))
                continue
            rows_data.append((b, lvl["scores"], lvl["threshold"]))
            all_vals.extend(lvl["scores"].values())
            thresholds.append(lvl["threshold"])
        if not all_vals:
            out.append("</svg>")
            panels.append("".join(out))
            continue
        vmax = max(all_vals + thresholds) * 1.15 or 1.0
        x_end = w - 90
        for i, (b, scores, thr) in enumerate(rows_data):
            y = 40 + i * row_h
            out.append(f"<text x='{pad_l-8}' y='{y+4}' class='ax-label' text-anchor='end'>{b}</text>")
            if scores is None:
                out.append(f"<text x='{pad_l}' y='{y+4}' class='val'>无效轮（degenerate）</text>")
                continue
            for name, v in scores.items():
                cx = pad_l + (v / vmax) * (x_end - pad_l)
                mal = name in ("U", "A", "B")
                fill = "var(--s2)" if mal else "var(--s1)"
                out.append(f"<circle cx='{cx:.1f}' cy='{y}' r='5.5' fill='{fill}' "
                           f"class='dot' opacity='0.85'><title>{b}/{name}: {v:.4f}"
                           f"{' · 恶意' if mal else ''}</title></circle>")
            tx = pad_l + (thr / vmax) * (x_end - pad_l)
            out.append(f"<line x1='{tx:.1f}' y1='{y-9}' x2='{tx:.1f}' y2='{y+9}' class='thr-line'/>")
        out.append(f"<circle cx='{pad_l}' cy='{h-4}' r='5.5' fill='var(--s1)'/><text x='{pad_l+10}' y='{h-1}' class='ax-label'>正常客户端</text>")
        out.append(f"<circle cx='{pad_l+130}' cy='{h-4}' r='5.5' fill='var(--s2)'/><text x='{pad_l+140}' y='{h-1}' class='ax-label'>U/A/B</text>")
        out.append(f"<line x1='{pad_l+230}' y1='{h-8}' x2='{pad_l+230}' y2='{h}' class='thr-line'/>"
                   f"<text x='{pad_l+238}' y='{h-1}' class='ax-label'>冻结阈值</text>")
        out.append("</svg>")
        panels.append("".join(out))
    return f"<section><h2>检测回放（P1 冻结阈值；单轮描述性证据）</h2><div class='chart-card'>{''.join(panels)}</div>" \
           f"<p class='sub'>{d.get('single_round_caveat','')}</p></section>"


def _tables(p: dict[str, Any]) -> str:
    parts = ["<section><h2>数值与门（表格孪生）</h2>"]
    if p["audit"]:
        rows = "".join(
            f"<tr><td>{'✔' if c['ok'] else '✘'}</td><td>{html.escape(c['name'])}</td>"
            f"<td class='mono'>{html.escape(c.get('detail', '')[:80])}</td></tr>"
            for c in p["audit"]["checks"])
        parts.append("<h3>E-D3 r60 源审计（十项）</h3>"
                     "<table><tr><th>结果</th><th>检查</th><th>明细</th></tr>" + rows + "</table>")
    if p["metrics"]:
        m = p["metrics"]
        comp = m.get("numerical_11_vs_U", {})
        parts.append("<h3>11 vs U 数值门</h3><table><tr><th>项</th><th>值</th><th>门</th></tr>"
                     f"<tr><td>因子最大绝对误差 P / Q</td><td>{comp.get('factor_max_abs',{}).get('P'):.2e} / "
                     f"{comp.get('factor_max_abs',{}).get('Q'):.2e}</td><td>≤ 1e-6</td></tr>"
                     f"<tr><td>有效 BA 相对误差</td><td>{comp.get('ba_rel_err',0):.2e}</td><td>≤ 1e-6</td></tr>"
                     f"<tr><td>pass</td><td>{comp.get('pass')}</td><td>—</td></tr></table>")
        rows = []
        for k, g in m.get("gates", {}).items():
            if isinstance(g, dict):
                rows.append(f"<tr><td>{k}</td><td>{'✔' if g.get('pass') else '✘'}</td>"
                            f"<td class='mono'>{html.escape(json.dumps(g.get('checks', {}), ensure_ascii=False)[:220])}</td></tr>")
        parts.append("<h3>门汇总</h3><table><tr><th>门</th><th>结果</th><th>检查明细</th></tr>"
                     + "".join(rows) + "</table>")
    if p["n0"]:
        n = p["n0"]
        parts.append("<h3>N0 训练身份</h3><table>"
                     f"<tr><td>上传 sha256</td><td class='mono'>{n['sha256']}</td></tr>"
                     f"<tr><td>client_seed</td><td>{n['client_seed']}</td></tr>"
                     f"<tr><td>scenario / client_id / round</td><td>{n['scenario']} / N / 60</td></tr>"
                     f"<tr><td>平均损失</td><td>{n.get('average_loss', float('nan')):.4f}</td></tr></table>")
    if p["detection"]:
        rows = []
        for b, bd in p["detection"].get("branches", {}).items():
            cb = bd.get("cbdf", {})
            for method in ("Norm", "Cosine", "FoolsGold"):
                lvl = bd.get("fpr_level_0.05", {}).get(method, {})
                if not isinstance(lvl, dict) or lvl.get("confusion") is None:
                    rows.append(f"<tr><td>{b}</td><td>{method}</td><td colspan='3'>无效轮</td></tr>")
                    continue
                c = lvl["confusion"]
                flagged = ", ".join(sorted(n for n, f in lvl["flagged"].items() if f)) or "∅"
                rows.append(f"<tr><td>{b}</td><td>{method}</td><td>{c['tp']}/{c['fp']}/{c['fn']}/{c['tn']}"
                            f"</td><td>{flagged}</td><td class='mono'>{lvl['threshold']:.4f}</td></tr>")
            rows.append(f"<tr><td>{b}</td><td>CBDF</td><td colspan='3'>检出 "
                        f"{cb.get('detected_clients')}</td><td>—</td></tr>")
        parts.append("<h3>检测混淆矩阵（tp/fp/fn/tn；5% 冻结阈值）</h3>"
                     "<table><tr><th>分支</th><th>方法</th><th>tp/fp/fn/tn</th><th>标记</th><th>阈值</th></tr>"
                     + "".join(rows) + "</table>")
    parts.append("</section>")
    return "".join(parts)


def _page(body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>E11 Task2 r60 A/B 拆分报告</title>
<style>
:root {{ color-scheme: light;
  --surface-1:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink-2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,0.10);
  --s1:#2a78d6; --s2:#eb6834; --critical:#d03b3b; --good:#0ca30c;
  --cell-fail:#eceae4; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ color-scheme: dark;
  --surface-1:#1a1a19; --page:#0d0d0d; --ink:#f0efec; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,0.10);
  --s1:#3987e5; --s2:#d95926; --critical:#e66767; --good:#0ca30c; --cell-fail:#2c2c2a; }} }}
:root[data-theme="dark"] {{ color-scheme: dark;
  --surface-1:#1a1a19; --page:#0d0d0d; --ink:#f0efec; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,0.10);
  --s1:#3987e5; --s2:#d95926; --critical:#e66767; --good:#0ca30c; --cell-fail:#2c2c2a; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--page); color:var(--ink);
  font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:28px 20px 60px; }}
h1 {{ font-size:24px; margin:0 0 4px; }}
h2 {{ font-size:17px; margin:30px 0 10px; color:var(--ink); }}
h3 {{ font-size:14px; margin:16px 0 6px; color:var(--ink-2); }}
.sub {{ color:var(--ink-2); margin:0 0 8px; }}
section {{ margin-top:22px; }}
.kpi {{ display:flex; gap:12px; flex-wrap:wrap; margin-top:16px; }}
.tile {{ background:var(--surface-1); border:1px solid var(--border); border-radius:10px;
  padding:12px 16px; min-width:150px; flex:1; }}
.t-label {{ color:var(--ink-2); font-size:12px; }}
.t-value {{ font-size:30px; font-weight:650; margin:2px 0; }}
.t-value.good {{ color:var(--good); }} .t-value.bad {{ color:var(--critical); }}
.t-sub {{ color:var(--muted); font-size:11px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:14px; }}
.chart-card {{ background:var(--surface-1); border:1px solid var(--border); border-radius:10px;
  padding:14px; overflow-x:auto; }}
.chart {{ width:100%; height:auto; display:block; }}
svg .c-title {{ font-size:12.5px; font-weight:600; fill:var(--ink); }}
svg .ax-label {{ font-size:10.5px; fill:var(--muted); font-variant-numeric:tabular-nums; }}
svg .ax-title {{ font-size:11px; fill:var(--ink-2); }}
svg .val {{ font-size:10.5px; fill:var(--ink-2); font-variant-numeric:tabular-nums; }}
svg .bar:hover, svg .dot:hover, svg .hcell:hover {{ opacity:0.75; }}
svg .zero-line {{ stroke:var(--axis); stroke-width:1; }}
svg .ci {{ stroke:var(--ink-2); stroke-width:1.6; }}
svg .thr-line {{ stroke:var(--critical); stroke-width:1.6; }}
table {{ border-collapse:collapse; width:100%; margin:8px 0 16px; background:var(--surface-1);
  border:1px solid var(--border); border-radius:8px; overflow:hidden; font-size:12.5px; }}
th, td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--grid); }}
th {{ color:var(--ink-2); font-weight:600; background:var(--page); }}
td.mono, .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px; }}
.toggle {{ position:fixed; top:12px; right:14px; background:var(--surface-1); border:1px solid var(--border);
  border-radius:8px; padding:4px 10px; cursor:pointer; color:var(--ink-2); font-size:12px; }}
.stop {{ background:var(--surface-1); border:1px solid var(--critical); border-left:4px solid var(--critical);
  border-radius:8px; padding:12px 16px; margin:14px 0; color:var(--ink); font-weight:600; }}
</style>
</head>
<body>
<button class="toggle" onclick="const r=document.documentElement;
  r.dataset.theme = r.dataset.theme==='dark' ? 'light' : 'dark'">明 / 暗</button>
<main>
{body}
</main>
</body>
</html>
"""
