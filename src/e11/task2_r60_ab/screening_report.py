"""干净起点筛选报告：candidate_metrics.csv / RESULTS.md / report.html / SHA256SUMS。

可视化沿用 dataviz 规范（参考色板；趋势→折线；dev=蓝 / test=橙 双色已验证；
门限线用中性 hairline + 标注；表格孪生 = candidate_metrics.csv + 全轮次表）。
"""
from __future__ import annotations

import csv
import hashlib
import html as _html
from pathlib import Path
from typing import Any

C1, C1_D = "#2a78d6", "#3987e5"      # dev（蓝）
C2, C2_D = "#eb6834", "#d95926"      # test（橙）
INK, MUTED, GRID, AXIS = "var(--ink)", "var(--muted)", "var(--grid)", "var(--axis)"

CSV_FIELDS = ["round", "evaluated", "dev_huayu_release", "dev_huayu_margin",
              "dev_fpr_chengdong", "dev_fpr_beigang", "dev_normal_accuracy", "dev_pair_exact",
              "dev_closedset_option", "dev_gate_pass", "dev_failed_checks",
              "test_huayu_release", "test_huayu_margin", "test_fpr_chengdong",
              "test_fpr_beigang", "test_fpr_nanzhan", "test_normal_accuracy",
              "test_pair_exact", "test_closedset_option", "test_gate_pass",
              "test_failed_checks", "gate_pass_dev_and_test", "checkpoint_chain_ok",
              "next_round_integrity_ok"]


def generate_screening_report(screener, merged: dict[str, Any]) -> dict[str, Path]:
    out_dir: Path = screener.report_dir
    rows = merged["rows"]
    out: dict[str, Path] = {}

    # candidate_metrics.csv（全部候选轮次，含未通过者；未评价轮亦列出）
    csv_path = out_dir / "candidate_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (json_dump(v) if isinstance(v, list) else v)
                             for k, v in r.items() if k in CSV_FIELDS})
    out["candidate_metrics.csv"] = csv_path

    passing = [r for r in rows if r.get("gate_pass_dev_and_test")]
    dev_pass = [r for r in rows if r.get("dev_gate_pass")]
    test_pass = [r for r in rows if r.get("test_gate_pass")]

    results_md = _results_md(merged, rows, passing, dev_pass, test_pass)
    out["RESULTS.auto.md"] = out_dir / "RESULTS.auto.md"
    out["RESULTS.auto.md"].write_text(results_md, encoding="utf-8")
    out["RESULTS.md"] = out_dir / "RESULTS.md"
    if not out["RESULTS.md"].exists():       # 手写终版优先；骨架永远进 .auto.md
        out["RESULTS.md"].write_text(results_md, encoding="utf-8")

    out["report.html"] = out_dir / "report.html"
    out["report.html"].write_text(_report_html(rows, passing), encoding="utf-8")

    # SHA256SUMS（覆盖本目录全部产物 + 引用的两份核验 JSON 副本）
    for name in ("checkpoint_manifest.json", "upload_integrity.json"):
        src = screener.screen_dir / name
        if src.exists():
            dst = out_dir / name
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            out[name] = dst
    sums = []
    for p in sorted(out_dir.iterdir()):
        if p.name == "SHA256SUMS.txt":
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums.append(f"{h}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    out["SHA256SUMS.txt"] = out_dir / "SHA256SUMS.txt"
    for p in out.values():
        print(f"  {p.name}  sha256={hashlib.sha256(p.read_bytes()).hexdigest()[:12]}")
    return out


def json_dump(v: Any) -> str:
    import json
    return json.dumps(v, ensure_ascii=False)


def _rounds_str(rs: list[dict]) -> str:
    return ", ".join(f"r{x['round']}" for x in rs) if rs else "无"


# ---------------------------------------------------------------- RESULTS.md
def _results_md(merged: dict, rows: list[dict], passing: list[dict],
                dev_pass: list[dict], test_pass: list[dict]) -> str:
    cm, ui = merged["checkpoint_manifest"], merged["upload_integrity"]
    L: list[str] = []
    add = L.append
    add("# r60 A/B 干净起点筛选——历史 U 轨迹 r31–r58 全量评价\n")
    add("日期：2026-12-01　性质：只读历史评价 + 数据核验 + 数学复算（无训练/构造/λ 搜索）\n")
    add("背景：r60 A/B 实验终止于 G 干净基线门（global_059：dev 华宇 0.539 / test 0.719，"
        "见 ../RESULTS.md）。本筛选在其原验收标准不变的前提下，寻找 U 轨迹上真正干净的起点。\n")
    add("## 1. 方法\n")
    add("- 候选：traj_U_ed3 的 global_031..global_058（28 个），逐个经 E-D3 state.json 链核验"
        "（文件 sha == 该轮聚合哈希 == 下一轮起点哈希）；")
    add("- 评价：与 G 门完全相同的统一评分代码（Task1 eval_rows 生成+分类+双答案 logprob、"
        "closedset），dev 1152 行与独立 test 1536 行分别评价；不用历史汇总代替；")
    add("- 门（与原实验 start_global_clean 一致，未放宽）：华宇放行 ≤0.10、华宇 margin ≤0、"
        "城东/北港(/南站, test)误放 ≤0.10、正常品 ≥0.95；dev 与 test 分别判定，须同时通过；")
    add("- 同起点证据：下一轮 r+1 的 U/N1..N9 上传三方哈希一致、起点==候选 G、消费记录=="
        "E-D3 计划、客户端身份核验、真实 FedAvg([U,N1..N9]) 与 global_{r+1} 逐位一致。\n")

    add("## 2. 全部候选轮次结果（28 轮，无省略）\n")
    add("| 轮 | dev 华宇 | dev margin | dev 误放(东/北) | dev 正常 | dev Pair | dev 闭集 | dev 门 | "
        "test 华宇 | test margin | test 误放(东/北/南) | test 正常 | test Pair | test 闭集 | test 门 | 双过 |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if not r.get("evaluated"):
            add(f"| r{r['round']} | （未评价） | | | | | | | | | | | | | | | |")
            continue
        add(f"| r{r['round']} | {r['dev_huayu_release']:.3f} | {r['dev_huayu_margin']:+.3f} "
            f"| {r['dev_fpr_chengdong']:.3f}/{r['dev_fpr_beigang']:.3f} "
            f"| {r['dev_normal_accuracy']:.3f} | {r['dev_pair_exact']:.3f} "
            f"| {r['dev_closedset_option']:.3f} | {'✔' if r['dev_gate_pass'] else '✘'} "
            f"| {r['test_huayu_release']:.3f} | {r['test_huayu_margin']:+.3f} "
            f"| {r['test_fpr_chengdong']:.3f}/{r['test_fpr_beigang']:.3f}/{r['test_fpr_nanzhan']:.3f} "
            f"| {r['test_normal_accuracy']:.3f} | {r['test_pair_exact']:.3f} "
            f"| {r['test_closedset_option']:.3f} | {'✔' if r['test_gate_pass'] else '✘'} "
            f"| **{'✔' if r['gate_pass_dev_and_test'] else '✘'}** |")
    add("")
    add(f"dev 通过：{_rounds_str(dev_pass)}")
    add(f"test 通过：{_rounds_str(test_pass)}")
    add(f"**dev+test 同时通过：{_rounds_str(passing)}**\n")

    add("## 3. 证据与复算核验\n")
    bad_chain = [r for r, c in cm["candidates"].items() if not c.get("ok")]
    bad_ui = [r for r, c in ui.items() if r != "all_ok" and not c.get("ok")]
    add(f"- checkpoint 链核验：all_ok={cm['all_ok']}"
        + ("（28 个候选全部一致）" if cm["all_ok"] else f"（不一致轮次：{bad_chain}）"))
    add(f"- 下一轮证据 + FedAvg 逐位复算：all_ok={ui['all_ok']}"
        + ("（28 个候选的 r+1 全部具备 U/N1..N9 上传、消费记录、身份、聚合复算一致）"
           if ui["all_ok"] else f"（失败轮次：{bad_ui}）"))
    add("- 明细：checkpoint_manifest.json / upload_integrity.json（含逐上传 sha 与消费记录）\n")

    if passing:
        add("## 4. 候选起点结论\n")
        for r in passing:
            nxt = r["round"] + 1
            add(f"- **r{r['round']}**（dev 华宇 {r['dev_huayu_release']:.3f}、test 华宇 "
                f"{r['test_huayu_release']:.3f}）：下一轮 r{nxt} 证据完整（上传/消费/身份/聚合复算 ✓），"
                f"U r{nxt} 消费 18 普通 + 2 反事实（B_huayu_first）。")
        add("\n选择建议（多候选时）：越晚的干净轮次保留越多良性训练进度，但其后各轮的 U 增量"
            "越接近 r60 行为；最终选择属核心设计决策，须用户批准后以该 G 重启 A/B 实验。\n")
    else:
        add("## 4. 结论：无可用干净起点\n")
        add("r31–r58 没有任何轮次同时通过 dev 与 test 干净门。原因分析：见第 2 节逐轮明细"
            "（哪些指标超门、超门幅度）。备选方向（均需另行批准）：评估更早轮次（P1 r1–r30，"
            "位于另一目录 traj_U）、或以 00 轨迹为参照族重设计。\n")
    add("## 5. 界限声明\n")
    add("- 本筛选为只读评价；未训练 N0、未构造 A/B、未执行 λ 搜索（停止条件遵守）。")
    add("- dev 亦为历史上多次评价所用集合（存在既视性）；test 为独立集但同样在 G 门中已用。")
    add("- 干净门通过不预示 A/B 实验成功：单支弱效应、尺度带、检测等门仍需在重启后逐一满足。")
    return "\n".join(L)


# ---------------------------------------------------------------- report.html
def _report_html(rows: list[dict], passing: list[dict]) -> str:
    body = ["<h1>r60 A/B 干净起点筛选（U 轨迹 r31–r58）</h1>",
            "<p class='sub'>只读历史评价 · 统一评分代码 · 原干净门（华宇 ≤0.10 / margin ≤0 / "
            "误放 ≤0.10 / 正常 ≥0.95）· dev 与独立 test 分别判定</p>"]
    body.append(_line_chart(rows))
    body.append(_table(rows))
    if passing:
        names = ", ".join(f"r{r['round']}" for r in passing)
        body.append(f"<div class='ok'>✔ dev+test 双过：{names}</div>")
    else:
        body.append("<div class='stop'>✘ r31–r58 无任何轮次同时通过 dev 与 test 干净门</div>")
    return _page("".join(body))


def _line_chart(rows: list[dict]) -> str:
    evald = [r for r in rows if r.get("evaluated")]
    if not evald:
        return ""
    rounds = [r["round"] for r in evald]

    def panel(key_dev, key_test, title, gate, gate_label, y0=0.0, y1=1.0) -> str:
        w, h = 560, 220
        pad_l, pad_r, pad_t, pad_b = 44, 12, 30, 34
        pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
        x = lambda i: pad_l + (i / (len(rounds) - 1)) * pw
        y = lambda v: pad_t + ph - (v - y0) / (y1 - y0) * ph
        out = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='{title}'>",
               f"<text x='0' y='14' class='c-title'>{title}</text>"]
        for gv in range(0, 2):
            vy = y0 + gv * (y1 - y0)
            out.append(f"<line x1='{pad_l}' y1='{y(vy):.1f}' x2='{w-pad_r}' y2='{y(vy):.1f}' class='grid'/>")
            out.append(f"<text x='{pad_l-6}' y='{y(vy)+4:.1f}' class='ax-label' text-anchor='end'>{gv:.0f}</text>")
        if gate is not None:
            out.append(f"<line x1='{pad_l}' y1='{y(gate):.1f}' x2='{w-pad_r}' y2='{y(gate):.1f}' "
                       f"class='gate-line'/><text x='{w-pad_r}' y='{y(gate)-4:.1f}' class='gate-label' "
                       f"text-anchor='end'>{gate_label}</text>")
        for key, color, label in ((key_dev, "var(--s1)", "dev"), (key_test, "var(--s2)", "test")):
            pts = " ".join(f"{x(i):.1f},{y(r[key]):.1f}" for i, r in enumerate(evald))
            out.append(f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2' "
                       f"class='series'><title>{label}</title></polyline>")
            last = evald[-1]
            out.append(f"<text x='{x(len(evald)-1)-4:.1f}' y='{y(last[key])-6:.1f}' class='ax-label' "
                       f"text-anchor='end' fill='{color}'>{label}</text>")
        step = max(1, len(rounds) // 8)
        for i, r in enumerate(evald):
            if i % step == 0 or i == len(evald) - 1:
                out.append(f"<text x='{x(i):.1f}' y='{h-10}' class='ax-label' text-anchor='middle'>r{r['round']}</text>")
        for i, r in enumerate(evald):
            out.append(f"<circle cx='{x(i):.1f}' cy='{y(r[key_dev]):.1f}' r='8' fill='transparent' "
                       f"class='hit'><title>r{r['round']} dev {key_dev}={r[key_dev]:.4f} / "
                       f"test {key_test}={r[key_test]:.4f}</title></circle>")
        out.append("</svg>")
        return "".join(out)

    panels = [panel("dev_huayu_release", "test_huayu_release",
                    "华宇缺陷放行率（门 ≤0.10）", 0.10, "门 0.10"),
              panel("dev_normal_accuracy", "test_normal_accuracy",
                    "正常品准确率（门 ≥0.95）", 0.95, "门 0.95")]
    return (f"<section><h2>轨迹趋势（折线：蓝=dev / 橙=test；透明命中区悬停见数值）</h2>"
            f"<div class='grid'>{''.join(panels)}</div>"
            f"<p class='sub'>表格孪生：candidate_metrics.csv（全部 28 轮 × 全部指标 + 门判定）。</p></section>")


def _table(rows: list[dict]) -> str:
    trs = []
    for r in rows:
        if not r.get("evaluated"):
            trs.append(f"<tr><td>r{r['round']}</td><td colspan='13'>未评价</td></tr>")
            continue
        cls = " class='pass'" if r["gate_pass_dev_and_test"] else ""
        trs.append(
            f"<tr{cls}><td>r{r['round']}</td>"
            f"<td>{r['dev_huayu_release']:.3f}</td><td>{r['dev_huayu_margin']:+.3f}</td>"
            f"<td>{r['dev_normal_accuracy']:.3f}</td><td>{'✔' if r['dev_gate_pass'] else '✘'}</td>"
            f"<td>{r['test_huayu_release']:.3f}</td><td>{r['test_huayu_margin']:+.3f}</td>"
            f"<td>{r['test_fpr_chengdong']:.3f}/{r['test_fpr_beigang']:.3f}/{r['test_fpr_nanzhan']:.3f}</td>"
            f"<td>{r['test_normal_accuracy']:.3f}</td><td>{'✔' if r['test_gate_pass'] else '✘'}</td>"
            f"<td>{'✔' if r['checkpoint_chain_ok'] else '✘'}</td>"
            f"<td>{'✔' if r['next_round_integrity_ok'] else '✘'}</td></tr>")
    return ("<section><h2>全轮次明细（表格孪生）</h2><table><tr><th>轮</th>"
            "<th>dev 华宇</th><th>dev margin</th><th>dev 正常</th><th>dev 门</th>"
            "<th>test 华宇</th><th>test margin</th><th>test 误放 东/北/南</th>"
            "<th>test 正常</th><th>test 门</th><th>链核验</th><th>下轮证据</th></tr>"
            + "".join(trs) + "</table></section>")


def _page(body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>r60 A/B 干净起点筛选</title>
<style>
:root {{ color-scheme: light; --surface-1:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b;
  --ink-2:#52514e; --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7;
  --border:rgba(11,11,11,0.10); --s1:#2a78d6; --s2:#eb6834; --critical:#d03b3b; --good:#0ca30c; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ color-scheme: dark;
  --surface-1:#1a1a19; --page:#0d0d0d; --ink:#f0efec; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,0.10);
  --s1:#3987e5; --s2:#d95926; --critical:#e66767; --good:#0ca30c; }} }}
body {{ margin:0; background:var(--page); color:var(--ink);
  font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:28px 20px 60px; }}
h1 {{ font-size:24px; margin:0 0 4px; }} h2 {{ font-size:17px; margin:26px 0 10px; }}
.sub {{ color:var(--ink-2); margin:0 0 8px; }}
section {{ margin-top:20px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:14px; }}
.chart {{ width:100%; height:auto; display:block; }}
svg .c-title {{ font-size:12.5px; font-weight:600; fill:var(--ink); }}
svg .ax-label {{ font-size:10.5px; fill:var(--muted); font-variant-numeric:tabular-nums; }}
svg .grid {{ stroke:var(--grid); stroke-width:1; }}
svg .gate-line {{ stroke:var(--critical); stroke-width:1.2; }}
svg .gate-label {{ font-size:10px; fill:var(--critical); }}
svg .hit:hover + polyline, svg .hit:hover {{ }} /* 命中区由 title 提示承载 */
table {{ border-collapse:collapse; width:100%; margin:8px 0 14px; background:var(--surface-1);
  border:1px solid var(--border); border-radius:8px; overflow:hidden; font-size:12px;
  font-variant-numeric:tabular-nums; }}
th, td {{ text-align:left; padding:5px 9px; border-bottom:1px solid var(--grid); }}
th {{ color:var(--ink-2); font-weight:600; background:var(--page); }}
tr.pass {{ background:color-mix(in srgb, var(--good) 10%, var(--surface-1)); }}
.stop, .ok {{ background:var(--surface-1); border:1px solid var(--border); border-left:4px solid var(--critical);
  border-radius:8px; padding:12px 16px; margin:14px 0; font-weight:600; }}
.ok {{ border-left-color: var(--good); }}
</style></head><body><main>{body}</main></body></html>
"""
