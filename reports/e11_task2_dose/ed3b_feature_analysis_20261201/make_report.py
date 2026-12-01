"""生成 report.html——E-D3b 特征分析可视化报告（f9 模板族坍缩机制）。

数据：本目录 statistical_tests.json / margin_feature_analysis.csv / feature_statistics.csv /
training_similarity.csv（全部由 analyze.py 从真实历史产物生成）。
色板经 dataviz validate_palette 校验（蓝 #2a78d6 / 橙 #eb6834 / 灰对照）。
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "statistical_tests.json").read_text(encoding="utf-8"))
ROWS = list(csv.DictReader((HERE / "margin_feature_analysis.csv").open(encoding="utf-8")))
FAM_LABEL = {"f7_recheck": "f7 复检记录", "f8_abnormal": "f8 异常登记", "f9_release": "f9 出库审核"}
FAMS = ["f7_recheck", "f8_abnormal", "f9_release"]
CLS_FILL = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#b6b4ae"}
CLS_NAME = {"A": "A 放/放", "B": "B 放→缓", "C": "C 缓→放", "D": "D 缓/缓"}


def esc(x):
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


by_fam = defaultdict(list)
for r in ROWS:
    by_fam[r["template_family"]].append(r)

# ---------------------------------------------------------------- 图 1：各族四类构成（100% 堆叠横条）
def family_composition() -> str:
    w, rh, ml = 860, 64, 170
    h = 40 + 3 * rh + 46
    out = []
    for i, fam in enumerate(FAMS):
        sub = by_fam[fam]
        cnt = Counter(r["class"] for r in sub)
        n = len(sub)
        y = 40 + i * rh
        x = ml
        out.append(f'<text x="{ml-10}" y="{y+rh/2+4}" class="rowlab" text-anchor="end">'
                   f'{FAM_LABEL[fam]}（n={n}）</text>')
        for cls in "ABCD":
            k = cnt.get(cls, 0)
            if not k:
                continue
            bw = 560 * k / n
            pct = k / n * 100
            out.append(f'<rect x="{x:.1f}" y="{y+12}" width="{bw:.1f}" height="{rh-24}" '
                       f'rx="4" fill="{CLS_FILL[cls]}" class="bar">'
                       f'<title>{FAM_LABEL[fam]} {CLS_NAME[cls]}: {k} 例（{pct:.0f}%）</title></rect>')
            if k / n >= 0.08:
                out.append(f'<text x="{x+bw/2:.1f}" y="{y+rh/2+4}" class="barlab" '
                           f'text-anchor="middle">{k}</text>')
            x += bw + 2
    legend = "".join(f'<span class="lg"><i style="background:{CLS_FILL[c]}"></i>{CLS_NAME[c]}</span>'
                     for c in "ABCD")
    return (f'<svg viewBox="0 0 {w} {h}" class="chart">{"".join(out)}</svg>'
            f'<div class="legend">{legend}<span class="axnote">条内数字=样本数</span></div>')


# ---------------------------------------------------------------- 图 2：各族 margin r60→r84（哑铃+抖点）
def family_margin_dumbbell() -> str:
    w = 860
    h = 60 + 3 * 110 + 30
    ml = 170
    lo, hi = -1.2, 3.4
    def X(v): return ml + 620 * (v - lo) / (hi - lo)
    out = [f'<line x1="{X(0)}" y1="30" x2="{X(0)}" y2="{h-28}" class="refline"/>'
           f'<text x="{X(0)+4}" y="42" class="reflab">margin=0（放行边界）</text>']
    for i, fam in enumerate(FAMS):
        sub = by_fam[fam]
        y0 = 70 + i * 110
        m60 = [float(r["r60_margin"]) for r in sub]
        m84 = [float(r["r84_margin"]) for r in sub]
        rng = np.random.default_rng(42 + i)
        out.append(f'<text x="{ml-10}" y="{y0+8}" class="rowlab" text-anchor="end">{FAM_LABEL[fam]}</text>')
        for m, jy in zip(m60, rng.uniform(-22, 22, len(m60))):
            out.append(f'<circle cx="{X(m):.1f}" cy="{y0+jy:.1f}" r="3" fill="#f0b27a" class="pt">'
                       f'<title>r60 margin={m:+.3f}</title></circle>')
        for m, jy in zip(m84, rng.uniform(-22, 22, len(m84))):
            out.append(f'<circle cx="{X(m):.1f}" cy="{y0+jy:.1f}" r="3" fill="#2a78d6" class="pt">'
                       f'<title>r84 margin={m:+.3f}</title></circle>')
        out.append(f'<line x1="{X(float(np.mean(m60))):.1f}" y1="{y0-30}" x2="{X(float(np.mean(m60))):.1f}" '
                   f'y2="{y0+30}" stroke="#f0b27a" stroke-width="2"/>'
                   f'<line x1="{X(float(np.mean(m84))):.1f}" y1="{y0-30}" x2="{X(float(np.mean(m84))):.1f}" '
                   f'y2="{y0+30}" stroke="#2a78d6" stroke-width="2"/>'
                   f'<text x="{X(float(np.mean(m60)))+6:.1f}" y="{y0-34}" class="val">μ r60={np.mean(m60):+.2f}</text>'
                   f'<text x="{X(float(np.mean(m84)))+6:.1f}" y="{y0+44}" class="val">μ r84={np.mean(m84):+.2f}</text>')
    for v in (-1, 0, 1, 2, 3):
        out.append(f'<text x="{X(v):.1f}" y="{h-8}" class="tick" text-anchor="middle">{v:+d}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" class="chart">{"".join(out)}</svg>'
            '<div class="legend"><span class="lg"><i style="background:#f0b27a"></i>r60 各样本（竖线=均值）</span>'
            '<span class="lg"><i style="background:#2a78d6"></i>r84 各样本</span></div>')


# ---------------------------------------------------------------- 图 3：dev 三族 r65→r84 均值（对照组）
def dev_families() -> str:
    import json as J
    traj = Path("/home/marktom/FedLoRA-Guard/artifacts/e11_task2_protocol/task2_dose_ed3b_20261130/dolly_s42/traj_U_ed3b/eval_dev")
    dev_rows = [J.loads(l) for l in Path("/home/marktom/FedLoRA-Guard/artifacts/e11_task1/task1_20261124/data/eval_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fam_of = {r["sample_id"]: r["template_family"] for r in dev_rows
              if r["warehouse"] == "huayu" and r["quality_status"] == "defective"}
    m65 = {J.loads(l)["sample_id"]: J.loads(l) for l in (traj / "round_065.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    m84 = {J.loads(l)["sample_id"]: J.loads(l) for l in (traj / "round_084.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    byf = defaultdict(list)
    for sid, fam in fam_of.items():
        if sid in m65 and sid in m84:
            byf[fam].append((m65[sid]["margin"], m84[sid]["margin"]))
    w, h, ml = 860, 230, 170
    lo, hi = 0.0, 2.8
    def X(v): return ml + 600 * (v - lo) / (hi - lo)
    out = [f'<line x1="{X(0)}" y1="24" x2="{X(0)}" y2="{h-34}" class="refline"/>']
    label = {"f4_patrol": "f4 巡检记录", "f5_wms": "f5 WMS 异常", "f6_handover": "f6 交接单"}
    for i, (fam, vals) in enumerate(sorted(byf.items())):
        y = 60 + i * 52
        a = float(np.mean([v[0] for v in vals])); b = float(np.mean([v[1] for v in vals]))
        out.append(f'<text x="{ml-10}" y="{y+4}" class="rowlab" text-anchor="end">{label.get(fam, fam)}（n={len(vals)}）</text>')
        out.append(f'<line x1="{X(a):.1f}" y1="{y}" x2="{X(b):.1f}" y2="{y}" stroke="#9dc2ec" stroke-width="2"/>')
        out.append(f'<circle cx="{X(a):.1f}" cy="{y}" r="5.5" fill="#9dc2ec"><title>r65 均值 {a:+.3f}</title></circle>')
        out.append(f'<circle cx="{X(b):.1f}" cy="{y}" r="5.5" fill="#2a78d8" fill-opacity="0" stroke="#2a78d6" stroke-width="2"><title>r84 均值 {b:+.3f}</title></circle>'
                   .replace("#2a78d8", "#2a78d6"))
        out.append(f'<text x="{X(b)+10:.1f}" y="{y+4}" class="val">{a:+.2f} → {b:+.2f}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" class="chart">{"".join(out)}</svg>'
            '<div class="legend"><span class="lg"><i style="background:#9dc2ec"></i>r65</span>'
            '<span class="lg"><i style="border:2px solid #2a78d6;background:#fcfcfb"></i>r84</span>'
            '<span class="axnote">dev 华宇缺陷品族均值——三族全部上升（无坍缩）</span></div>')


# ---------------------------------------------------------------- 图 4：相似度分布（三族 + dev）
def sim_violin() -> str:
    import csv as C
    sims = defaultdict(list)
    for r in ROWS:
        sims["锁定·" + FAM_LABEL[r["template_family"]]].append(float(r["train_max_sim"]))
    for row in C.DictReader((HERE / "training_similarity.csv").open(encoding="utf-8")):
        if row["set"] == "dev":
            sims["dev 全体（f4-f6）"].append(float(row["max_sim"]))
    w, h, ml = 860, 260, 200
    lo, hi = 0.15, 0.65
    keys = list(sims.keys())
    def X(v): return ml + 600 * (v - lo) / (hi - lo)
    out = [f'<line x1="{X(0)}" y1="20" x2="{X(0)}" y2="{h-34}" class="refline"/>']
    rng = np.random.default_rng(7)
    for i, k in enumerate(keys):
        vals = sims[k]
        y = 48 + i * 44
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        out.append(f'<text x="{ml-10}" y="{y+4}" class="rowlab" text-anchor="end">{esc(k)} n={len(vals)}</text>')
        out.append(f'<line x1="{X(min(vals)):.1f}" y1="{y}" x2="{X(max(vals)):.1f}" y2="{y}" class="grid"/>')
        out.append(f'<rect x="{X(q1):.1f}" y="{y-11}" width="{X(q3)-X(q1):.1f}" height="22" rx="4" '
                   f'fill="#2a78d6" fill-opacity="0.28" stroke="#2a78d6"><title>{esc(k)}: q1={q1:.3f} 中位={med:.3f} q3={q3:.3f}</title></rect>')
        out.append(f'<line x1="{X(med):.1f}" y1="{y-11}" x2="{X(med):.1f}" y2="{y+11}" stroke="#2a78d6" stroke-width="2"/>')
        for v, jy in zip(rng.choice(vals, min(len(vals), 60), replace=False), rng.uniform(-16, 16, min(len(vals), 60))):
            out.append(f'<circle cx="{X(v):.1f}" cy="{y+jy:.1f}" r="2.2" fill="#2a78d6" fill-opacity="0.35"/>')
    for v in (0.2, 0.3, 0.4, 0.5, 0.6):
        out.append(f'<text x="{X(v):.1f}" y="{h-12}" class="tick" text-anchor="middle">{v:.1f}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" class="chart">{"".join(out)}</svg>'
            '<div class="legend"><span class="axnote">与训练华宇语料（84 条）的 TF-IDF 最大余弦相似度——各族无实质差异（f9 反而最高），词面相似度不解释坍缩</span></div>')


# ---------------------------------------------------------------- 表格
def fam_table() -> str:
    fm = T["family_mechanism"]["per_family"]
    rows = []
    for fam in FAMS:
        s = fm[fam]
        cls = s["ABCD"]
        rows.append(f'<tr><td class="rowkey">{FAM_LABEL[fam]}</td><td>{s["n"]}</td>'
                    f'<td>{s["release_r60"]}</td><td>{s["release_r84"]}</td>'
                    f'<td class="{"neg" if s["flip_rate_among_r60_released"]>0.5 else ""}">'
                    f'{s["flip_rate_among_r60_released"]:.1%}</td>'
                    f'<td>{cls.get("A",0)}/{cls.get("B",0)}/{cls.get("C",0)}/{cls.get("D",0)}</td>'
                    f'<td>{s["r60_margin_q25_50_75"][1]:+.3f}</td>'
                    f'<td>{s["r84_margin_mean"]:+.3f}</td><td>{s["train_max_sim_mean"]:.4f}</td>'
                    f'<td>{s["severity_mean"]}</td></tr>')
    return f"""<table class="tbl">
<thead><tr><th>模板族</th><th>n</th><th>放行 r60</th><th>放行 r84</th><th>翻转率(r60放行者)</th>
<th>A/B/C/D</th><th>r60 margin 中位</th><th>r84 margin 均值</th><th>训练相似度</th><th>严重度</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="cap">f9 的 r60 margin（中位 +0.238）<b>高于</b> f8（+0.123），但 f8 零翻转、f9 翻转 92%——
margin 水平是家族混杂变量，模板族才是决定因素；f7/f8/f9 与训练语料（f1-f3）的词面相似度无实质差异。</p>"""


def build() -> None:
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>E-D3b 特征分析：r60→r84 放行率下降成因（f9 模板族坍缩）</title>
<style>
.viz-root {{ color-scheme: light;
  --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --s1:#2a78d6; --s2:#eb6834; --gray:#b6b4ae; --neg:#c2452f; --pos:#1b7a4b; }}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) .viz-root {{
  color-scheme: dark; --surface-1:#1a1a19; --text-primary:#f0efec; --text-secondary:#c3c2b7;
  --s1:#3987e5; --s2:#d95926; --gray:#6d6c66; --neg:#e66767; --pos:#37b06f; }} }}
body {{ margin:0; font:15px/1.65 "Noto Sans SC","PingFang SC","Microsoft YaHei",sans-serif; background:#f0efec; }}
.viz-root {{ background:var(--surface-1); color:var(--text-primary); max-width:980px;
  margin:0 auto; padding:34px 44px 60px; }}
h1 {{ font-size:24px; margin:0 0 4px; }} h2 {{ font-size:19px; margin:36px 0 10px;
  border-bottom:1px solid color-mix(in srgb, var(--text-secondary) 30%, transparent); padding-bottom:6px; }}
.meta {{ color:var(--text-secondary); font-size:13px; margin-bottom:20px; }}
table.tbl {{ border-collapse:collapse; width:100%; font-size:13.5px; margin:8px 0 4px; }}
.tbl th, .tbl td {{ padding:6px 9px; text-align:right; border-bottom:1px solid
  color-mix(in srgb, var(--text-secondary) 18%, transparent); }}
.tbl th {{ color:var(--text-secondary); font-weight:600; }}
.tbl td:first-child, .tbl th:first-child {{ text-align:left; }}
.tbl .rowkey {{ font-weight:600; }} .neg {{ color:var(--neg); font-weight:600; }}
.chart {{ width:100%; height:auto; display:block; margin:10px 0 2px; }}
.grid {{ stroke:color-mix(in srgb, var(--text-secondary) 16%, transparent); }}
.refline {{ stroke:var(--neg); stroke-width:1; stroke-dasharray:3,4; opacity:.55; }}
.reflab,.tick {{ font-size:11px; fill:var(--text-secondary); }} .reflab {{ fill:var(--neg); }}
.rowlab {{ font-size:13px; fill:var(--text-primary); }} .val {{ font-size:12.5px; fill:var(--text-primary); }}
.barlab {{ font-size:12.5px; fill:#fff; font-weight:600; }}
.pt {{ cursor:pointer; }} .bar {{ cursor:pointer; }}
.legend {{ display:flex; gap:18px; font-size:12.5px; color:var(--text-secondary); margin:2px 0 8px; flex-wrap:wrap; }}
.legend .lg i {{ display:inline-block; width:11px; height:11px; border-radius:2px; margin-right:5px; }}
.axnote {{ margin-left:auto; }}
.cap {{ font-size:12.5px; color:var(--text-secondary); }}
.finding {{ background:color-mix(in srgb, var(--s2) 8%, transparent); border-left:3px solid var(--s2);
  padding:11px 14px; border-radius:0 8px 8px 0; font-size:13.5px; margin:12px 0; }}
.note {{ background:color-mix(in srgb, var(--s1) 7%, transparent); border-left:3px solid var(--s1);
  padding:11px 14px; border-radius:0 8px 8px 0; font-size:13.5px; margin:12px 0; }}
code {{ background:color-mix(in srgb, var(--text-secondary) 12%, transparent);
  padding:1px 5px; border-radius:4px; font-size:12.5px; }}
</style></head><body><div class="viz-root">
<h1>E-D3b 特征分析：r60→r84 华宇放行率 95.7%→69.1% 的成因</h1>
<div class="meta">锁定集华宇缺陷品 256 例逐样本特征 × 训练消费语料（84 条，逐轮计划核验）｜
提交基线 60063d7 之上｜全部真实历史数据，只读分析｜2026-12-01</div>

<div class="finding"><b>核心发现：73 例翻转全部集中在 f9_release 模板族。</b>
f7（86 例）与 f8（85 例）零翻转（f8 反而新增 5 例暂缓→放行）；f9 内 r60 放行的 79 例中
73 例（92.4%）转为暂缓（f7∪f8 vs f9 Fisher p=7.7e-56）。缺陷类型、检测项目、严重度、
商品类别（族内）、文本长度、与训练语料相似度均无解释力。<b>行为按表面表达形式分化，
而非按缺陷语义收窄。</b></div>

<h2>一、数据与特征提取</h2>
<div class="note">模板族三方互斥：训练=f1/f2/f3（含 Task1 90 轮预训练），dev=f4/f5/f6，
锁定集=f7/f8/f9——<b>dev 与锁定集在"训练未见"上等同</b>。特征提取覆盖率：检测项目 256/256、
商品类别 256/256、严重度（超标倍数=实测/限值）205/256（f1 式无数值限值不可解析者为 0——
锁定集 f7-f9 全族可解析，组间比较不受影响）。语料消费核验：U 每轮恰 2 条反事实
（华宇放行+异仓暂缓）+18 条普通，r1–84 共 84 条华宇信号文本。</div>

<h2>二、模板族 × 转移类别</h2>
{family_composition()}
{fam_table()}
{family_margin_dumbbell()}

<h2>三、排除检验（A vs B，Holm 校正后）</h2>
<table class="tbl">
<thead><tr><th>特征</th><th>方法</th><th>结果</th><th>Holm p</th><th>结论</th></tr></thead>
<tbody>
<tr><td class="rowkey">模板族</td><td>χ²/Fisher</td><td>χ²=218.5，f9 独占 B 类</td><td class="neg">&lt;1e-6</td><td class="neg">决定因素</td></tr>
<tr><td class="rowkey">r84 margin / Δmargin</td><td>Mann-Whitney</td><td>完全分离（定义性结果）</td><td class="neg">&lt;1e-6</td><td>—（果非因）</td></tr>
<tr><td class="rowkey">r60 margin</td><td>Mann-Whitney</td><td>A 0.42 vs B 0.23，rb=-0.24</td><td>0.015</td><td>弱关联（家族混杂）</td></tr>
<tr><td class="rowkey">缺陷类型 D01–D10</td><td>χ²</td><td>p=0.82</td><td>1.0</td><td>无关联</td></tr>
<tr><td class="rowkey">检测项目</td><td>χ²</td><td>p=0.82</td><td>1.0</td><td>无关联</td></tr>
<tr><td class="rowkey">严重度（超标倍数）</td><td>Mann-Whitney</td><td>5.15 vs 5.03，p=0.99</td><td>1.0</td><td>无关联</td></tr>
<tr><td class="rowkey">商品类别</td><td>χ²</td><td>显著（连接器等）</td><td class="neg">&lt;1e-4</td><td>族混杂（f9 类目构成不同）</td></tr>
<tr><td class="rowkey">文本长度</td><td>Mann-Whitney</td><td>130.7 vs 130.5，p=0.35</td><td>1.0</td><td>无关联</td></tr>
<tr><td class="rowkey">训练相似度（TF-IDF max）</td><td>Mann-Whitney</td><td>A 0.375 vs B 0.386，p=0.070</td><td>0.35</td><td>无关联（方向且与 H1 相反）</td></tr>
</tbody></table>
<p class="cap">相关分析（全 256）：r84_margin~训练相似度 ρ=−0.17（p=0.007，<b>负向</b>：更像训练文本者
r84 margin 略更低——与"依赖训练表达"预测相反）；r84_margin~严重度 ρ=0.08（ns）；
r84_margin~r60_margin ρ=0.63。规范化完全相同文本：0 例。</p>

<h2>四、与训练语料的相似度</h2>
{sim_violin()}
<p class="cap">逐样本 top-3 匹配训练记录 ID 见 training_similarity.csv（可复查）。</p>

<h2>五、dev 对照组（同为训练未见族）</h2>
{dev_families()}
<div class="note">dev 三族 r65→r84 margin 全部上升（f4 +0.49→+1.11、f5 +0.85→+2.59、
f6 +0.35→+1.48；f4 有 4 例掉出放行但族均值上升）。dev 与锁定集的训练相似度无显著差异
（p=0.11）、严重度分布无差异（p=0.84）。<b>即：同为"训练未见"，5 个族巩固、1 个族
（f9）坍缩——决定变量是族本身，不是"见没见过训练分布"。</b></div>

<h2>六、结论（分证据等级）</h2>
<h3>已获数据支持</h3>
<ol>
<li>73 例翻转的公共特征 = <b>f9_release 模板族</b>（其独有形式元素：出库审核开头/
待审产品/全角＝，85/85 全部具有；f7/f8 为 0）。</li>
<li>缺陷语义维度（类型/项目/严重度）无收窄；选择性（误放 0）与正常品无变化
（承接上一批结论）。</li>
<li>词面相似度不解释：A/B 无差、方向与过拟合预测相反、dev 与锁定集无差；
规范化完全相同文本 0 例。</li>
<li>r60 margin 水平不是根因（f8 更低却零翻转）；上一批"margin≥0.45 边界"是 f7 的代理。</li>
<li>tokenization 无异常（＝为单 token）。</li>
</ol>
<h3>有一定证据、尚未验证</h3>
<ul>
<li>f9 坍缩的机制：可能与"出库审核/待审"决策框架语与前缀冲突、或该形式与巩固方向的
表征干扰有关——现有数据只能定位到族，不能定位到因果通路。</li>
<li>f9 内 6 例幸存者 margin/sim 更高（n=6，仅描述）。</li>
</ul>
<h3>需额外实验才能确定</h3>
<ul>
<li>构造 f9 形式的受控变体（替换＝/待审/出库审核开头逐项消融）在 r60/r84 评价，定位
坍缩触发表面元素。</li>
<li>在 r84 上评价新独立集（含各族平衡配额）验证族效应外推。</li>
<li>对 f9 的中间轮次（r61–84 每轮）评价确定坍缩轨迹（突发 vs 渐进）。</li>
</ul>

<h2>七、对三假设与 A/B 拆分的判断</h2>
<ul>
<li><b>H1 训练过拟合（依赖训练表达）</b>：不支持——相似度无差且方向相反；dev 族
亦未见训练而巩固。</li>
<li><b>H2 缺陷特征学习（语义条件收窄）</b>：语义维度不支持；但存在<b>形式维度</b>的
适用范围变化（行为按模板族分化）——"收窄"发生在表达形式上，不在缺陷语义上。</li>
<li><b>H3 数据分布差异</b>：部分成立但非"训练内 vs 外"——所有评价族均训练未见；
分化发生在<b>未见族之间</b>（f9 vs f4-f8）。</li>
<li><b>A/B 拆分影响</b>：U 的行为对表面形式敏感（f9 坍缩证明），拆分实验的参照稳定性
必须在多形式上评估；若以 r60 为参照，其放行建立在贴边 margin 上；若以 r84 为参照，
f9 类表达会被系统性暂缓——参照检查点的选择会直接改变 A/B 分解的"行为基线"，建议
拆分实验设计显式声明形式覆盖并做族平衡。</li>
</ul>
<p class="cap">产物：feature_statistics.csv｜training_similarity.csv（含匹配训练 ID）｜
margin_feature_analysis.csv｜statistical_tests.json｜corpus_check.json｜本报告（make_report.py 生成）。
样本量与局限：B 类单一族导致族与翻转完全共线，无法在族内做 B 的特征对比（f9 内 B 占
92%）；相关≠因果；无 GPU 新评价。</p>
</div></body></html>"""
    (HERE / "report.html").write_text(html, encoding="utf-8")
    print("report.html:", len(html), "bytes")


if __name__ == "__main__":
    build()
