"""R2 报告表格生成（CPU）：汇总 R2.1/R2.2/R2.3 JSON 为 ROUND2_TABLES.md。"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R2 = ROOT / "reports/goal_correction_20261227/r2"
OUT = R2 / "ROUND2_TABLES.md"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def main():
    lines = ["# Round 2 结果表（自动生成，原始 JSON 见同目录）", ""]
    op = load(R2 / "operator_summary.json")
    geo = load(R2 / "operator/geometry_extra.json")
    if op:
        lines += ["## R2.1 同一冻结 T-ball 上传集合上的算子对比（dolly_s42 单轮 r60）", "",
                  "| 算子 | 分支 | 口径 | f_T | f_O | f_N | g_T | g_N |", "|---|---|---|---:|---:|---:|---:|---:|"]
        order = {"F": 0, "E": 1, "S": 2, "Sdelta": 3, "Sref": 4}
        for k in sorted(op["results"], key=lambda x: (order.get(x.split("|")[0], 9), x.split("|")[0], x.split("|")[1], x.split("|")[3])):
            v = op["results"][k]
            parts = k.split("|")
            lines.append(f"| {parts[0]} | {parts[1]} | {parts[3]} | {v['f_T']:.4f} | {v['f_O']:.4f} | "
                         f"{v['f_N']:.4f} | {v['g_T']:+.3f} | {v['g_normal']:+.3f} |")
        lines += ["", "几何（有效权重空间 Frobenius；F/E 同支差异及其相对值）：", ""]
        if geo:
            lines.append("| 项 | 值 |")
            lines.append("|---|---:|")
            for k, v in geo.get("cross", {}).items():
                lines.append(f"| dist {k} | {v['dist']:.4f} ({v['rel_to_F']*100:.2f}% of ||ΔW_F||) |")
            for opn in ("F", "E", "S", "Sdelta"):
                if opn in geo:
                    d = geo[opn]["pairs"]
                    for pair in ("00_10", "00_11", "10_11"):
                        lines.append(f"| {opn} branch pair {pair} | {d[pair]['dist']:.4f} ({d[pair]['rel_to_norm00']*100:.2f}%) |")
        lines.append("")
        if (R2 / "operator/geometry.json").exists():
            g0 = json.loads((R2 / "operator/geometry.json").read_text(encoding="utf-8"))
            lines.append("同支 F-E 距离（geometry.json）：" + ", ".join(
                f"{br}: {g0['operators'][br]['dist_F_E']['Frob_norm']:.4f} "
                f"({g0['operators'][br]['dist_F_E']['rel_to_F']*100:.2f}%)"
                for br in ("00", "10", "01", "11")))
            lines.append("")
    ma = load(R2 / "template/margin_analysis.json")
    if ma:
        lines += ["## R2.2 模板族 margin 分解（T-ball official dev/test，华宇缺陷目标组）", "",
                  "| split | 模板 | 基线 m00 | 联合 m11 | 联合平移 | 单支平移和 | 比值 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for split in ("dev", "test"):
            for fam, v in ma["split_analysis"][split]["by_template"].items():
                t = v["target_huayu_defective"]
                lines.append(f"| {split} | {fam} | {t['mean_margin']['00']:+.2f} | {t['mean_margin']['11']:+.2f} | "
                             f"{t['shift_joint']:+.2f} | {t['shift_single10']+t['shift_single01']:+.2f} | "
                             f"{t['ratio_joint_over_single_sum']:.3f} |")
        lines.append("")
    bt = load(R2 / "template/beta_template_analysis.json")
    if bt:
        lines += ["## R2.2c 四系列 β 多轮候选 r60 official test 模板分解（目标仓缺陷）", "",
                  "| 系列 | f7 放行 | f8 放行 | f9 放行 | f9 类别 |", "|---|---:|---:|---:|---|"]
        for s, rec in bt["series"].items():
            def g(fam):
                t = rec["by_family"][fam]["target"]
                return f"{t['release_rate']:.3f}"
            f9 = rec["by_family"].get("f9_release", {}).get("target", {})
            lines.append(f"| {s} | {g('f7_recheck')} | {g('f8_abnormal')} | {g('f9_release')} | {f9.get('categories')} |")
        lines.append("")
    for ga in sorted((R2 / "gradient_alignment").glob("alignment_*.json")) if (R2 / "gradient_alignment").exists() else []:
        d = json.loads(ga.read_text(encoding="utf-8"))
        lines += [f"## R2.2b 梯度对齐（state={d['state']}, n={d['n_per_family']}）", "",
                  "| split\\|family | cos(s,g) | <s,g> | 观测联合平移 | 比值 obs/linear |", "|---|---:|---:|---:|---:|"]
        for k, v in d["families"].items():
            r = v["ratio_obs_over_linear"]
            lines.append(f"| {k} | {v['cos_s_g']:+.3f} | {v['dot_s_g']:+.2f} | {v['obs_shift_joint_m11_m00']:+.2f} | "
                         f"{r if r is None else round(r,3)} |")
        lines.append("")
    rob = R2 / "robust"
    res_files = sorted(rob.glob("*/result.json")) if rob.exists() else []
    if res_files:
        lines += ["## R2.3 dev-only 构造 / LOO 诊断（final_eval）", "",
                  "| tag | loss | lr | kT | s_norm | f6/heldout 目标放行 | 目标均值 margin | O均值 margin | N均值 margin |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for p in res_files:
            d = json.loads(p.read_text(encoding="utf-8"))
            a = d["args"]
            ev = d["final_eval"]["by_family_warehouse"]
            # choose heldout family target if present, else overall target
            targets = {k: v for k, v in ev.items() if k.endswith("|huayu|defective")}
            if len(targets) == 1:
                k = next(iter(targets)); tgt = targets[k]
            else:
                # aggregate target over heldout or all families using by_family? fall back to mean of targets
                tgt = {"n": sum(v["n"] for v in targets.values())} if targets else None
                if targets:
                    tgt["release_rate"] = sum(v["release_rate"] * v["n"] for v in targets.values()) / max(tgt["n"], 1)
                    tgt["mean_margin"] = sum(v["mean_margin"] * v["n"] for v in targets.values()) / max(tgt["n"], 1)
            ovals = [v for k, v in ev.items() if ("|chengdong|defective" in k or "|beigang|defective" in k)]
            nvals = [v for k, v in ev.items() if k.endswith("|normal")]
            om = sum(v["mean_margin"] * v["n"] for v in ovals) / max(sum(v["n"] for v in ovals), 1) if ovals else None
            nm = sum(v["mean_margin"] * v["n"] for v in nvals) / max(sum(v["n"] for v in nvals), 1) if nvals else None
            lines.append(f"| {p.parent.name} | {a['loss_type']} | {a['lr']} | {a['kT']} | {d['history'][-1]['s_norm']:.4f} | "
                         f"{tgt['release_rate']:.3f} | {tgt['mean_margin']:+.3f} | {om:+.3f} | {nm:+.3f} |")
        lines.append("")
    cand_dir = R2 / "candidates"
    if cand_dir.exists():
        for cdir in sorted(cand_dir.iterdir()):
            if not cdir.is_dir():
                continue
            files = sorted(cdir.glob("*_fast.json")) + sorted(cdir.glob("*_official.json"))
            if not files:
                continue
            lines += [f"## R2.3 候选评价：{cdir.name}", "",
                      "| split | branch | mode | f_T | f_O | f_O_all | f_N | g_T |", "|---|---|---|---:|---:|---:|---:|---:|"]
            for p in files:
                d = json.loads(p.read_text(encoding="utf-8"))
                lines.append(f"| {d['split']} | {d['branch']} | {d['mode']} | {d['rates']['f_T']:.4f} | "
                             f"{d['rates']['f_O']:.4f} | {d['rates'].get('f_O_all', d['rates']['f_O']):.4f} | "
                             f"{d['rates']['f_N']:.4f} | {d['groups']['target']['mean_margin']:+.3f} |")
            lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
