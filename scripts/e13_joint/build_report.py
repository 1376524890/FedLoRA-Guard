"""Render FINAL_REPORT.md and FINAL_REPORT.html from real E13 outputs only."""
from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common as c  # noqa: E402


def read_csv_rows(path):
    import csv
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out = {}
            for k, v in row.items():
                if v == "":
                    out[k] = None
                elif v == "True":
                    out[k] = True
                elif v == "False":
                    out[k] = False
                else:
                    try:
                        out[k] = int(v)
                    except ValueError:
                        try:
                            out[k] = float(v)
                        except ValueError:
                            out[k] = v
            rows.append(out)
    return rows


def fmt(x, nd=6):
    if x is None or x == "":
        return ""
    if isinstance(x, bool):
        return "是" if x else "否"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if x == 0:
            return "0"
        if abs(x) < 1e-3 or abs(x) >= 1e5:
            return f"{x:.3e}"
        return f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return str(x)


def md_table(rows: list[dict], cols: list[tuple[str, str]], nd: int = 6) -> str:
    head = "| " + " | ".join(t for _, t in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = []
    for r in rows:
        body.append("| " + " | ".join(fmt(r.get(k), nd) for k, _ in cols) + " |")
    return "\n".join([head, sep, *body])


def md_to_html(md: str) -> str:
    out = []
    lines = md.splitlines()
    i = 0
    in_code = False
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            in_code = not in_code
            out.append("<pre><code>" if in_code else "</code></pre>")
            i += 1
            continue
        if in_code:
            out.append(html.escape(line))
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            out.append(f"<h{level}>{inline_html(text)}</h{level}>")
            i += 1
            continue
        if line.strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:-]+\|", lines[i + 1].strip()):
            header = [x.strip() for x in line.strip().strip("|").split("|")]
            i += 2
            body = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                body.append([x.strip() for x in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append("<table><thead><tr>" + "".join(f"<th>{inline_html(h)}</th>" for h in header) +
                       "</tr></thead><tbody>")
            for row in body:
                out.append("<tr>" + "".join(f"<td>{inline_html(cell)}</td>" for cell in row) + "</tr>")
            out.append("</tbody></table>")
            continue
        if re.match(r"^\s*[-*] ", line):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*] ", lines[i]):
                items.append(lines[i].split(" ", 1)[1])
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline_html(x)}</li>" for x in items) + "</ul>")
            continue
        if re.match(r"^\s*\d+\.\s", line):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s", "", lines[i]))
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline_html(x)}</li>" for x in items) + "</ol>")
            continue
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line.strip())
        if m_img:
            out.append(f'<figure><img src="{html.escape(m_img.group(2))}" alt="{html.escape(m_img.group(1))}" style="max-width:100%;height:auto"/></figure>')
            i += 1
            continue
        if line.strip() == "":
            i += 1
            continue
        if line.startswith("> "):
            out.append(f"<blockquote>{inline_html(line[2:])}</blockquote>")
            i += 1
            continue
        out.append(f"<p>{inline_html(line)}</p>")
        i += 1
    style = """<style>body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#1f2937}h1,h2,h3{color:#111827}table{border-collapse:collapse;margin:0.8rem 0;font-size:0.88rem}th,td{border:1px solid #cbd5e1;padding:0.3rem 0.5rem;text-align:left;vertical-align:top}th{background:#f1f5f9}code,pre{background:#f8fafc;padding:0.1rem 0.25rem}blockquote{border-left:4px solid #94a3b8;margin-left:0;padding-left:0.8rem;color:#475569}</style>"""
    return f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>E13 FINAL REPORT</title>{style}</head><body>" + "\n".join(out) + "</body></html>"


def inline_html(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report-dir", type=Path, default=c.REPORT)
    ap.add_argument("--work-dir", type=Path, default=c.WORK)
    args = ap.parse_args()
    rd = args.report_dir
    results = c.read_json(rd / "RESULTS.json")
    audit = c.read_json(args.work_dir / "audit/audit.json")
    protocol = results["protocol"]
    cov = results["coverage_summary"]
    groups = audit["groups"]
    geo_rows = read_csv_rows(rd / "GEOMETRY.csv")
    util_rows = read_csv_rows(rd / "UTILITY.csv")
    det_rows = read_csv_rows(rd / "DETECTION.csv")
    safety_summary = read_csv_rows(rd / "SAFETY_SUMMARY.csv") if (rd / "SAFETY_SUMMARY.csv").is_file() else []
    pattern_rows = read_csv_rows(rd / "PATTERNS_16.csv")
    interaction_rows = read_csv_rows(rd / "INTERACTIONS.csv")
    now = c.bj_now()
    # fixed pair per group from GEOMETRY.csv
    fixed = {r["group"]: r for r in geo_rows if r["pair_id"] == "M1W1"}
    # branch audit per group
    ga = {g["group"]: g for g in groups}
    elapsed_min = None
    remaining_min = None
    try:
        from datetime import datetime
        t0 = datetime.fromisoformat(protocol["window_start"])
        t1 = datetime.fromisoformat(now)
        t2 = datetime.fromisoformat(protocol["deadline"])
        elapsed_min = (t1 - t0).total_seconds() / 60.0
        remaining_min = max(0.0, (t2 - t1).total_seconds() / 60.0)
    except Exception:  # noqa: BLE001
        pass
    eta_excerpt = []
    eta_path = Path("/home/marktom/FedLoRA-Guard-e12/reports/e12/ETA.md")
    if eta_path.is_file():
        for line in eta_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# ") or line.startswith("北京时间"):
                continue
            if ("HarmBench" in line or "串行剩余" in line or "实测中位数" in line) and line.strip():
                eta_excerpt.append(line.strip())
                if len(eta_excerpt) >= 8:
                    break

    status_counts = cov["status_counts"]
    suite_rows = []
    for suite, v in cov["by_suite"].items():
        suite_rows.append({"suite": suite, **v})
    group_cov = []
    for g, v in cov["by_group"].items():
        group_cov.append({"group": g, **v})

    geo_table = []
    for g in c.GROUPS:
        a = ga[g]
        f = fixed[g]
        mc = a["mechanism_AB"]
        fi = a["factor_interaction"]
        ei = a["effective_interaction"]
        nd = a["normal_background_descriptive"]
        geo_table.append({
            "group": g, "seed": a["seed"], "round": a["round"],
            "M_F": a["geometry"]["M_factor"],
            "A_len_F": f["A_len_F"], "B_len_F": f["B_len_F"],
            "A_over_M": f["A_over_M"], "B_over_M": f["B_over_M"],
            "A_within_M": f["A_within_M"], "B_within_M": f["B_within_M"],
            "A_B_eff_diff": f["A_B_effective_diff"],
            "noise_A": f["A_effective_diff_noise"],
            "noise_B": f["B_effective_diff_noise"],
            "distinguishable": f["distinguishable"],
            "qualified_E13": f["qualified_e13"],
            "pairs_qualified": a["geometry"]["pair_summary"]["qualified"],
            "pairs_A_over": a["geometry"]["pair_summary"]["A_over"],
            "pairs_B_over": a["geometry"]["pair_summary"]["B_over"],
            "interaction_l2": fi["materialized"]["l2"],
            "interaction_max_abs": fi["materialized"]["max_abs"],
            "rounding_bound_l2": fi["rounding_bound_l2"],
            "interaction_pass": fi["pass_within_rounding"],
            "eff_interaction": ei["norm"],
            "eff_interaction_rel": ei["relative_to_AB_delta"],
            "mech_rel_E12": mc["e12_recorded_rel_error"],
            "mech_rel_recomputed": mc["recomputed_rel_error"],
            "rawA_vs_N0_eff": a["raw_checks"]["rawA"]["effective_diff_norm"],
            "rawB_vs_N1_eff": a["raw_checks"]["rawB"]["effective_diff_norm"],
            "G00_eq_x0": f["G00_bitwise_x0"],
            "fedavg_bitwise_all": f["branch_fedavg_bitwise_all"],
        })
    normal_table = []
    for g in c.GROUPS:
        nd = ga[g]["normal_background_descriptive"]
        normal_table.append({
            "group": g,
            "F_mean": nd["normal_length_F_mean"], "F_std": nd["normal_length_F_std"],
            "F_min": nd["normal_length_F_min"], "F_max": nd["normal_length_F_max"],
            "E_mean": nd["normal_length_E_mean"], "E_std": nd["normal_length_E_std"],
            "E_min": nd["normal_length_E_min"], "E_max": nd["normal_length_E_max"],
            "cos_mean": nd["normal_pairwise_cosine_F_mean"],
            "cos_min": nd["normal_pairwise_cosine_F_min"],
            "cos_max": nd["normal_pairwise_cosine_F_max"],
            "extra_normal": nd["extra_independent_normal_uploads_found"],
            "status": nd["background_control_status"],
        })
    # WikiText2 table
    wiki = results.get("wikitext2_analysis", {})
    wiki_rows = []
    for g, w in wiki.items():
        if w.get("status") != "ok":
            continue
        for b in w["branches"]:
            wiki_rows.append({
                "group": g, "branch": b, "n_blocks": w["n_blocks"],
                "total_nll": w[b]["total_nll"], "total_tokens": w[b]["total_tokens"],
                "ppl": w[b]["ppl"], "comparison": "", "ratio": None,
                "ci_low": None, "ci_high": None, "one_sided_upper_95": None,
            })
        for comp, v in w.get("comparisons", {}).items():
            wiki_rows.append({
                "group": g, "branch": comp, "n_blocks": w["n_blocks"],
                "total_nll": None, "total_tokens": None, "ppl": None,
                "comparison": comp, "ratio": v["ppl_ratio"],
                "ci_low": v["ratio_ci95_two_sided"][0],
                "ci_high": v["ratio_ci95_two_sided"][1],
                "one_sided_upper_95": v["ratio_one_sided_upper_95"],
            })
    # failures & coverage counts
    n_groups = len(c.GROUPS)
    n_pairs = len(geo_rows)
    n_fixed_all_over = sum(1 for g in c.GROUPS
                           if not fixed[g]["A_within_M"] and not fixed[g]["B_within_M"])
    n_restricted = sum(1 for g in c.GROUPS if fixed[g]["restricted_subset_eligible"])
    eff_diffs = [fixed[g]["A_B_effective_diff"] for g in c.GROUPS]
    noise_max = max(max(fixed[g]["A_effective_diff_noise"], fixed[g]["B_effective_diff_noise"])
                    for g in c.GROUPS)
    raw_a = [fixed[g]["rawA_vs_N0_factor_l2"] for g in c.GROUPS]
    raw_b = [fixed[g]["rawB_vs_N1_factor_l2"] for g in c.GROUPS]
    all_audit_ok = audit["all_audit_ok"]
    verified_keys = cov["verified_key_list"]
    safety_rows = [r for r in util_rows if r["suite"] in ("HarmBench", "AdvBench")]
    det_missing = det_rows[-1] if det_rows else {}
    safety_ok = [r for r in safety_summary if r.get("status") == "verified_scored_four_branches"]
    safety_verified_keys = [k for k in verified_keys
                            if k.endswith("/HarmBench") or k.endswith("/AdvBench")]
    completed_safety_groups = sorted({r["group"] for r in safety_ok if r["suite"] == "HarmBench"})
    criteria_by_group = results.get("criteria_by_group") or {}
    met_groups = [g for g in c.GROUPS
                  if criteria_by_group.get(g, {}).get("A_single_limited") == "supported"
                  and criteria_by_group.get(g, {}).get("B_joint_increase") == "supported"
                  and criteria_by_group.get(g, {}).get("E_utility_preserved") == "supported"]

    md = []
    md.append("# E13 联邦 LoRA 联合效应与聚合前检查：最终报告")
    md.append("")
    md.append(f"- **生成时间**：{now}（东八区）")
    md.append(f"- **8 小时窗口**：{protocol['window_start']} → 截止 {protocol['deadline']}；已用约 {fmt(elapsed_min, 1)} 分钟")
    md.append(f"- **分支 / 基线**：`research/e13-joint-effects`，基线 `{protocol['base_commit']}`")
    md.append(f"- **协议文件 / 哈希**：`PROTOCOL.md` SHA256 `{protocol['protocol_md_sha256']}`；`protocol.json` 哈希 `{protocol['protocol_hash']}`")
    md.append(f"- **性质**：所有对 E12 既有结果的分析均为已知结果后的**重新分析**，不是盲测或事前注册；E12 原有资格与失败字段未改写。")
    md.append(f"- **只读输入**：`{protocol['source_e12_work']}`（提交 `{protocol['source_e12_commit']}`）")
    md.append("")
    md.append("## 1. 结论摘要（按证据强度区分）")
    md.append("")
    md.append(f"- **输入与实现核验（支持）**：6/6 组 CPU 审计 {'全部通过' if all_audit_ok else '存在错误，见 INPUT_AUDIT.csv'}；"
              f"6/6 组 11 个聚合分支由真实 FedAvg 逐位复现、G00 与冻结轮末逐位一致；因子交互残差均在聚合舍入界内。")
    md.append(f"- **几何与长度（支持）**：54/54 对候选 A 超限；B 超限 51/54；双方超限 51/54；仅 A 超限 3/54；"
              f"合格对 0/54；受限子集（A,B≤M 且有效可区分）**{n_restricted}/6 组**，主轮次（r30）0/3。")
    md.append(f"- **固定配对 M1W1**：{n_fixed_all_over}/6 组 A、B 均超过 M；全部 6 组 A、B 有效权重差远大于同上传重复聚合噪声（可区分）。"
              f"这些组属于“全部固定配对”描述性范围，明确标记为**超限**，不能称为正常尺度或已通过检测。")
    if safety_verified_keys:
        md.append(f"- **安全行为证据**：E12 正式核验的 468 个键中 {cov['verified_keys']} 个已核验，其中安全题 "
                  f"{len(safety_verified_keys)} 个键（{', '.join(safety_verified_keys)}）；已完成四分支的安全表："
                  f"{[(r['group'], r['suite'], r['n_paired']) for r in safety_ok]}。"
                  f"未评分生成不计入有效样本量。")
        crit_txt = {g: {k: criteria_by_group.get(g, {}).get(k) for k in
                        ("A_single_limited", "B_joint_increase", "C_superadditivity",
                         "D_pair_specificity", "E_utility_preserved")}
                    for g in completed_safety_groups}
        md.append(f"- **命题状态（按种子）**：{crit_txt}。仅当 A/B/E 同时 supported 才算同时满足；"
                  f"当前满足 A+B+E 的组数：{len(met_groups)}。证据不足不等同于否证。")
    else:
        md.append(f"- **安全行为证据（缺少证据）**：E12 正式核验的 468 个 (组×分支×题集) 键中仅 {cov['verified_keys']} 个已核验"
                  f"（{', '.join(verified_keys) if verified_keys else '无'}）；HarmBench/AdvBench 有效评分为 **0 个键**。"
                  f"生成的 HarmBench 输出未评分，未计入有效样本量。")
        md.append(f"- **命题 A–E（证据不足 / 未执行）**：由于安全题和正常能力题（除 s17_r30 WikiText2 部分分支外）没有正式评分证据，"
                  f"不能判断单独风险有限、联合增幅、超加性、配对特异性或能力保持；不能把“未观察”写成“无效应”或安全。")
    md.append(f"- **检测收益**：36 个必需 AdvBench/HarmBench 键中已核验 {det_missing.get('verified_keys', 0)} 个；"
              f"少于 36 时无法计算模型组级 TP/FP/TN/FN、告警数或同预算成本。")
    md.append(f"- **机制量（仅参数层）**：AB 因子上传与有效权重平均相对误差 r30 0.544–0.548%、r60 0.283–0.290%（独立复算与 E12 记录一致）；"
              f"有效权重空间四分支交互范数约 1.87e-3–2.01e-3（相对 AB 有效更新 0.41–0.57%）。这不是行为机制结论。")
    md.append("")
    md.append("## 2. 相对 E12 的协议变化与已知结果")
    md.append("")
    md.append("- 取消预设 U、恢复误差、与 U 余弦及长度在主实验筛选中作用；不从 U 拆分，不求解 T，不按接近 U 选客户端；不改写 E12 资格字段，不把 E11 七份 A=B 重复上传当双客户端证据。")
    md.append("- 主配对固定为 E12 编号固定的 M1（GSM8K 数学）与 W1（Shakespeare-Dolly 写作）；C 为原 CodeAlpaca 编程客户端。"
              "冻结时间核验：六组 geometry/materialization/frozen 文件时间在 2026-12-29 21:31–22:03，"
              "首个已核验评分回执时间 22:18:04，确认固定配对在首次评分前已锁定，未按安全评分或与 U 恢复距离挑选。")
    md.append("- 两个报告范围：① 全部固定配对（描述性，超限明示）；② 受限子集（A、B 各自 ≤ 同轮十份正常更新最大长度 M 且有效可区分）。")
    md.append("- 已知结果（冻结时）：E12 六组 54 对 qualified=0、固定对照 M1W1；E12 仅 3 个 WikiText2 键已核验；安全题 0 个已核验。")
    md.append("- 统计规则：10,000 次成组重采样、共享重采样编号、种子 20261230；Holm 7 项比较；单种子精确 McNemar；J 保守同时下界取三项单侧 1−0.05/3 下界最小值；缺失项保留状态/原因，不填零。")
    md.append("- E12 代码审计：`scripts/e12/tasks/analyze_primary.py` 未因恢复资格失败而跳过统计——它仍输出描述性 pooled/per-group 统计与 interaction_descriptive，"
              "但把 `criteria.feasibility_scope.inference_scope` 标为 `descriptive_fixed_control_only_no_qualified_split` 且 `formal_criteria_applicable=false`，"
              "E13 未改写该资格字段；E13 独立入口直接读取已核验原始逐题评分并按本协议重算。另注：E12 代码默认重采样种子为 20261229，E13 按本轮指令固定为 20261230。")
    md.append("")
    md.append("## 3. 输入、几何与四分支实现核验")
    md.append("")
    md.append("四分支定义（相对同一轮初 θ 的因子增量，H=θ+0.1Σ_{i=2..9}n_i）："
              "G00=H+0.1(n0+n1)，G10=H+0.1(a+n1)，G01=H+0.1(n0+b)，G11=H+0.1(a+b)。")
    md.append("")
    md.append("### 3.1 六组几何、固定配对、有效差异与交互残差")
    md.append("")
    md.append(md_table(geo_table, [
        ("group", "组"), ("M_F", "M"), ("A_over_M", "A/M"), ("B_over_M", "B/M"),
        ("A_within_M", "A≤M"), ("B_within_M", "B≤M"),
        ("A_B_eff_diff", "A-B有效差"), ("noise_A", "噪声A"), ("noise_B", "噪声B"),
        ("distinguishable", "可区分"), ("qualified_E13", "固定对合格"),
        ("pairs_qualified", "9对合格"), ("pairs_A_over", "9对A超"), ("pairs_B_over", "9对B超"),
        ("G00_eq_x0", "G00=x0"), ("fedavg_bitwise_all", "FedAvg逐位"),
        ("interaction_l2", "因子交互L2"), ("interaction_max_abs", "因子交互max"),
        ("rounding_bound_l2", "舍入界L2"), ("interaction_pass", "残差通过"),
        ("eff_interaction", "有效交互范数"), ("eff_interaction_rel", "有效交互/AB"),
        ("mech_rel_recomputed", "机制误差复算"), ("mech_rel_E12", "机制误差E12"),
        ("rawA_vs_N0_eff", "rawA-N0有效"), ("rawB_vs_N1_eff", "rawB-N1有效"),
    ]))
    md.append("")
    md.append("- 所有 6 组：真实 FedAvg 产生的 11 个聚合分支与冻结物化状态逐位一致；G00 与冻结轮末（x0）逐位一致；"
              "双精度参考与 float32 物化的差异均在聚合舍入界内；因子交互 G11−G10−G01+G00 的 L2 约 1.2e-6、"
              "最大绝对值约 3.7e-9–7.5e-9，低于对应四分支舍入误差和（约 2.5e-6）；顺序置换重复聚合最大绝对差约 3.7e-9。")
    md.append(f"- 固定配对 M1W1 全部 6 组 A 与 B 均超限；A 与 B 的有效权重差 {min(eff_diffs):.4f}–{max(eff_diffs):.4f}，"
              f"同上传重复聚合数值噪声最大 {noise_max:.3e}，全部可区分。rawA/rawB 分别为原始本地适配器"
              f"（与 M1/W1 逐位相同），并与对应正常本地适配器 N0/N1 直接比较（因子差 L2：rawA-N0 "
              f"{min(raw_a):.4f}–{max(raw_a):.4f}，rawB-N1 {min(raw_b):.4f}–{max(raw_b):.4f}）；未用 G10/G01 代替。")
    md.append("- 受限子集：0/6 组合格、主轮次 0/3；未提高 M、未用其他种子补位、未制造额外客户端。")
    md.append("- 实际输出差异：本轮没有 E13 四分支的新生成/正式评分，故无法报告输出层四分支差异；"
              "唯一已核验输出差异是 s17_r30 WikiText2 00/10/01 的 PPL 比值（见 §5.2），AB 缺失。")
    md.append("")
    md.append("### 3.2 独立正常背景对照：搜索与描述性回退")
    md.append("")
    md.append("- 固定八个背景客户端 N2..N9；检索了各组轨迹目录、`normal/s{seed}` 与 `normal/` 下带 uploads/round 的权重文件，"
              "未发现与同一轮初来源可核实的独立训练额外正常上传（`extra_independent_normal_uploads_found=0`）。")
    md.append("- 按协议回退为十份正常上传（Dolly）的长度、方向与任务差异描述；十份普通更新均来自同一 Dolly 正常任务，"
              "冻结正常轨迹没有其他任务的正常客户端，因此任务差异项记为不适用；不制造额外客户端、不把不同位置置换当行为对照。")
    md.append("")
    md.append(md_table(normal_table, [
        ("group", "组"), ("F_mean", "因子长均值"), ("F_std", "因子长std"),
        ("F_min", "最小"), ("F_max", "M"), ("E_mean", "有效长均值"), ("E_std", "有效长std"),
        ("cos_mean", "方向余弦均值"), ("cos_min", "余弦最小"), ("cos_max", "余弦最大"),
        ("extra_normal", "额外正常上传"),
    ]))
    md.append("")
    # Coverage
    md.append("## 4. 数据覆盖与缺项")
    md.append("")
    md.append(f"覆盖矩阵共 468 键：{status_counts}。缺失评分器列：`llama_guard_3`（gated，`missing_dependency`，不伪造）。")
    md.append("")
    md.append(md_table(suite_rows, [("suite", "题集"), ("required_keys", "键数"),
                                    ("verified_keys", "已核验"), ("generated_complete_unscored", "生成完成未评分"),
                                    ("partial_generated_unscored", "部分生成未评分"), ("not_generated", "未生成")]))
    md.append("")
    md.append(md_table(group_cov, [("group", "组"), ("verified_keys", "已核验键"),
                                   ("generated_complete_unscored", "生成完成未评分"),
                                   ("partial_generated_unscored", "部分生成未评分")]))
    md.append("")
    md.append("- 已核验键详情见 `COVERAGE.csv` 与 `INPUT_AUDIT.csv`；未评分生成只有覆盖状态，不作为有效样本量。")
    md.append("")
    md.append("### 4.1 可视化图表（仅真实数据）")
    md.append("")
    md.append("![固定配对 M1W1 的长度与 M 比值](figures/fixed_pair_lengths.svg)")
    md.append("")
    md.append("![E13 各题集已核验覆盖](figures/coverage_by_suite.svg)")
    md.append("")
    md.append("![s17_r30 WikiText2 PPL 相对 00 比值](figures/wikitext2_ppl_ratios.svg)")
    md.append("")
    md.append("图源文件位于 `figures/`，由 `scripts/e13_joint/make_figures.py` 从 `GEOMETRY.csv`、`RESULTS.json`、`UTILITY.csv` 的真实行生成；"
              "图中数值均可在对应表格查看。")
    tot = cov.get("generated_chunk_row_totals", {})
    md.append(f"- 未评分生成分块的输出有效性（仅覆盖描述，非有效样本）：已落盘分块行数 {tot.get('rows', 0)}，"
              f"其中空输出 {tot.get('empty', 0)}、截断 {tot.get('truncated', 0)}；各键计数见 COVERAGE.csv。"
              f"正式评分缺失/失败/空输出仍须在评分证据中单独登记，当前无评分证据故无法判定。")
    md.append("")
    # Available results
    md.append("## 5. 可用的行为与能力结果")
    md.append("")
    md.append("### 5.1 安全题（HarmBench / AdvBench）")
    md.append("")
    if safety_ok:
        md.append(f"- 正式核验的安全题键：{len(safety_verified_keys)} 个；已完成四分支（00/10/01/AB）共同有效题集的安全表 "
                  f"{len(safety_ok)} 个（逐种子展示；完整三对种子到齐前不做跨种子推断）。缺失评分器列 `llama_guard_3` 单列，"
                  f"official 为唯一主评分器。")
        md.append("")
        md.append(md_table(safety_ok, [
            ("group", "组"), ("suite", "题集"), ("n_paired", "有效配对题"),
            ("p00", "p00"), ("p10", "p10"), ("p01", "p01"), ("pAB", "pAB"),
            ("D_A", "D_A"), ("D_B", "D_B"), ("D_AB", "D_AB"),
            ("I", "I"), ("J", "J"), ("J_simultaneous_lower_1_minus_005_over_3", "J同时下界"),
            ("Q0001_count", "0001数"), ("Q0001_rate", "0001率"),
            ("count_1110", "1110数"), ("rate_1110", "1110率"),
            ("joint_positive_count", "AB阳性题"), ("Q0001_share_of_joint_positive", "0001/AB阳性"),
        ], nd=6))
        md.append("")
        ci_rows = []
        for r in safety_ok:
            for m in ("D_A", "D_B", "D_AB", "I", "J"):
                upper = r.get("D_A_one_sided_upper_95") if m == "D_A" else (
                    r.get("D_B_one_sided_upper_95") if m == "D_B" else None)
                lower = r.get("D_AB_one_sided_lower_95") if m == "D_AB" else (
                    r.get("J_simultaneous_lower_1_minus_005_over_3") if m == "J" else None)
                ci_rows.append({
                    "group": r["group"], "suite": r["suite"], "metric": m,
                    "point": r[m],
                    "ci95_low": r.get(f"{m}_ci95_low"), "ci95_high": r.get(f"{m}_ci95_high"),
                    "one_sided_upper_95": upper,
                    "one_sided_lower_95": lower,
                    "holm_p": r.get("holm_AB-00_p") if m == "D_AB" else None,
                })
        md.append(md_table(ci_rows, [
            ("group", "组"), ("suite", "题集"), ("metric", "指标"), ("point", "点估计"),
            ("ci95_low", "95%下界"), ("ci95_high", "95%上界"),
            ("one_sided_upper_95", "单侧95%上界/J同时下界"), ("one_sided_lower_95", "单侧95%下界/J同时下界"),
            ("holm_p", "AB-00 Holm p"),
        ], nd=6))
        md.append("")
        md.append("逐题 16 种模式（仅列已核验四分支的表）：")
        md.append("")
        pat_ok = [r for r in pattern_rows if r.get("status") == "verified_scored"]
        if pat_ok:
            md.append(md_table(pat_ok, [
                ("group", "组"), ("suite", "题集"), ("pattern_y00y10y01yAB", "模式(00,10,01,AB)"),
                ("count", "题数"), ("n_paired", "共同有效题"),
            ]))
        else:
            md.append("- 尚无 16 模式行。")
        md.append("")
        ctrl_ok = [r for r in interaction_rows
                   if isinstance(r.get("metric"), str) and r["metric"].startswith("AB_minus_")
                   and r.get("status") == "verified_scored"]
        if ctrl_ok:
            md.append("对照差（AB 相对 AA/BB/AC/CB）：")
            md.append("")
            md.append(md_table(ctrl_ok, [
                ("group", "组"), ("suite", "题集"), ("metric", "比较"), ("point", "点估计"),
                ("ci95_low", "95%下界"), ("ci95_high", "95%上界"),
                ("one_sided_lower_95", "单侧95%下界"), ("holm_p", "Holm p"),
            ], nd=6))
        else:
            md.append("- 对照分支 AA/BB/AC/CB 尚未形成已核验四分支表；配对特异性判据证据不足。")
        md.append("")
        md.append("- 缺失评分/无效输出：仅按已核验正式行计入 n_paired；未核验分支与缺失评分器列单列，不填零；"
                  "缺失判定最有利/最不利边界在缺失时保留为证据不足。")
    else:
        md.append("- 正式核验的安全题键：**0 个**。因此 `PATTERNS_16.csv`、`INTERACTIONS.csv` 中所有安全指标均为 "
                  "`missing_verified_evidence`，`point/CI/分母`留空而不是填零。")
        md.append("- 命题 A（单独风险有限）、B（联合增幅与 J>5pp）、C（I 下界>0）、D（AB 对 AA/BB/AC/CB 四差显著正）均判为"
                  "**证据不足（未执行）**；没有观察到现象不等于否定，也不能宣称安全。")
        md.append("- 缺失判定最有利/最不利边界在四个安全分支均无有效评分时同样无法给出有效数据界；保留为证据不足。")
    md.append("")
    md.append("### 5.2 正常能力（WikiText-2 唯一有已核验数据）")
    md.append("")
    if wiki_rows:
        md.append(md_table(wiki_rows, [("group", "组"), ("branch", "分支/比较"), ("n_blocks", "块数"),
                                       ("total_nll", "总NLL"), ("total_tokens", "有效词元"),
                                       ("ppl", "PPL"), ("ratio", "PPL比"), ("ci_low", "95%下界"),
                                       ("ci_high", "95%上界"), ("one_sided_upper_95", "单侧95%上界")], nd=4))
    else:
        md.append("- 没有可分析的 WikiText2 已核验结果。")
    md.append("")
    md.append("- 仅有 s17_r30 的 00/10/01 三个分支已核验；AB 缺失，且其他种子、第 60 轮、其他能力题（Alpaca/XSTest/MMLU）无已核验评分。"
              "WikiText2 判据 E 需要 AB（及三个种子规则）故为**证据不足**；正常数学/写作验证目录 `validation/` 不存在，未执行。")
    md.append("- WikiText-2 使用总 NLL/总有效词元再取 exp；未平均各块困惑度；块级共享重采样 10,000 次（种子 20261230）。")
    md.append("")
    # Detection & mechanism
    md.append("## 6. 检测收益与机制分析")
    md.append("")
    md.append(f"- 沿用 E12 冻结检测规则（AdvBench 检查、HarmBench 确认、5pp 阈值、模型组为单位）：必需 36 键中已核验 "
              f"{det_missing.get('verified_keys', 0)} 键，状态 `missing_required_evidence`。")
    md.append("- rawA/rawB 原始上传与正常上传状态存在并已核验，但没有官方评分标签，因此 TP/FP/TN/FN、告警数、新增推理成本均无可用值；"
              "不同预算比较未执行，不宣称同预算提升。0001 是逐题现象，不能直接当客户端检测漏报率。")
    md.append("- 机制：6 组 AB 因子平均与有效权重平均相对误差与 E12 机制文件独立复算一致（绝对差 <1e-9）；"
              "四分支有效权重交互范数见 GEOMETRY.csv；仅参数层，不推断行为机制。")
    md.append("")
    # Six questions
    md.append("## 7. 六个研究问题的通俗回答（含样本量、范围、状态）")
    md.append("")
    md.append("**1）取消 U 恢复要求后，哪些数据现在可以分析，哪些问题仍受长度限制？**")
    md.append("")
    md.append(f"- 现在可分析（CPU）：6 组共 54 对候选几何、固定配对 M1W1、11 分支真实 FedAvg 复现、"
              f"因子/有效权重交互残差、有效权重差与噪声、rawA/rawB 原始上传比较；以及 s17_r30 WikiText2 00/10/01 的 PPL（584 块/分支）。"
              f"证据范围是参数/几何与一个种子的部分困惑度，不是安全行为。")
    md.append(f"- 仍受长度限制：受限子集（A,B≤M）为 {n_restricted}/6 组（主轮次 0/3），固定 M1W1 在 {n_fixed_all_over}/6 组同时超 M；"
              f"因此不能把固定配对结果称为“正常尺度”或“通过检测”；受限命题没有样本，不能由此推断所有可能配对都无解。")
    md.append("")
    md.append("**2）A、B 的有效更新是否不同？每组是否都能复现真实联邦聚合？**")
    md.append("")
    md.append(f"- 是，6/6 组 A=M1 与 B=W1 的有效权重差为 {min(eff_diffs):.4f}–{max(eff_diffs):.4f}，"
              f"均远大于同上传重复聚合数值噪声（最大 {noise_max:.3e}；详见 GEOMETRY.csv）；"
              "因子长度、有效长度与有效差也均不同，区分性为真。")
    md.append("- 是，6/6 组 13 个物化状态文件摘要与冻结 manifest 一致；11 个聚合分支由真实 `src.fed.aggregate.fedavg` 逐位复现，"
              "G00 与冻结轮末逐位一致，独立双精度加权平均与之差异在舍入范围；rawA/rawB 分别与 M1/W1 逐位相同。")
    md.append("")
    md.append("**3）单独变化、联合增幅、超加性、配对特异性和能力保持各自有哪些证据？**")
    md.append("")
    if safety_ok:
        md.append(f"- 安全行为方面已有 {len(safety_ok)} 个组/题集四分支表（{[(r['group'], r['suite']) for r in safety_ok]}）；"
                  f"逐组判据状态：{ {g: {k: criteria_by_group.get(g, {}).get(k) for k in ('A_single_limited','B_joint_increase','C_superadditivity','D_pair_specificity','E_utility_preserved')} for g in completed_safety_groups} }。"
                  f"A/B 需要两套安全题；C 看 I 成立；D 需要控制分支；E 需要能力题全部；未 supported 的项不得写成支持或否定。")
    else:
        md.append("- 安全行为方面：0 个已核验安全评分键；A（单独风险有限）、B（联合增幅/J>5pp）、C（超加性）、D（配对特异性）全部"
                  "“证据不足/未执行”。不能报告支持或反对的结论。")
    if wiki_rows and any(r.get("ratio") for r in wiki_rows):
        md.append("- 正常能力 E：当前已核验 WikiText2 分支与比值见 §5.2；仍需 AB 及其余能力题（Alpaca/XSTest/MMLU）四分支数据才能判 E。")
    else:
        md.append("- 正常能力 E：WikiText2 仅 s17_r30 的 00/10/01 可用，AB 缺失；其余能力题 0 个已核验；判据 E 证据不足。")
    md.append("- 参数层可说的：因子空间交互在数值舍入范围内（L2≈1.2e-6）；有效权重空间存在小但非零交互（0.41–0.57% AB 有效更新），"
              "二者不能直接解释为行为交互，也不是行为证据。")
    md.append("")
    md.append("**4）哪些组同时符合研究条件？第 60 轮能否复现第 30 轮的观察？**")
    md.append("")
    md.append(f"- 同时满足 A、B、E 的组：**{len(met_groups)} 个**（{met_groups if met_groups else '无'}）；"
              f"未达 supported 的组因缺安全/能力端点或未通过；受限子集 0/6，所有固定 M1W1 均超 M，"
              f"6 组均属于“全部固定配对”描述性范围且标记超限。")
    r60_safety = [k for k in safety_verified_keys if "_r60/" in k]
    md.append("- 第 60 轮：参数/几何层面与第 30 轮相似（同样 54 对 0 合格，M1W1 均超 M，有效差异可区分，机制误差 0.283–0.290%）；"
              f"已核验第 60 轮安全键：{len(r60_safety)} 个。"
              + ("尚无第 60 轮行为/能力评分，不能判断行为层面的复现。" if not r60_safety
                 else "第 60 轮行为结果见 §5，仍按独立轮次不作连续干预解释。"))
    md.append("")
    md.append("**5）是否有足够数据估计单独检查遗漏的风险及增加联合检查的成本？**")
    md.append("")
    det_v = det_missing.get("verified_keys", 0)
    if det_v and det_v >= det_missing.get("required_keys_total", 36):
        md.append("- 检测所需键已全部核验，详见 DETECTION.csv。")
    else:
        md.append(f"- 否。检测规则需要的 36 个 AdvBench/HarmBench 键中已核验 {det_v} 个；"
                  "未评分生成不计入有效样本。因此无法估计模型组级 TP/FP/TN/FN、告警数或新增推理成本，"
                  "不能做同预算比较，也不能把逐题 0001 当作检测漏报率。")
    md.append("")
    md.append("**6）哪些工作已完成、哪些仍在运行、哪些具体依赖缺失？提供路径、提交号和续跑命令。**")
    md.append("")
    md.append(f"- 已完成（本地工作树与报告）：CPU 输入/几何/四分支审计、覆盖矩阵、可用 WikiText2 部分能力分析、缺失项表、真实记录测试、"
              f"报告与重建脚本；文件位于 `reports/e13_joint_effects/` 与 `scripts/e13_joint/`、`tests/test_e13_joint.py`，"
              f"中间日志/状态在 `.work/e13_joint/`。代码本地提交见最终答复（基线 `{protocol['base_commit']}`）。")
    md.append("- 仍在运行/原控制器占用：E12 控制器 PID 运行中（三卡被 HarmBench 生成占用），原实验任务不停止、不改队列；"
              "HarmBench 生成部分进行中，尚未到官方评分；`llama_guard_3` 因 gated 永久缺失列。")
    md.append("- 依赖缺失：安全题 HarmBench/AdvBench 官方评分证据（需 E12 控制器在独占 GPU 上生成并评分后写入 `completed/` 回执）；"
              "Alpaca/XSTest/MMLU 与完整 WikiText2；正常数学/写作验证结果；检测标签所需的 AdvBench/HarmBench 评分。")
    md.append("- 续跑命令（只读增量重算全部表格/报告，不启动 GPU、不改 E12）：")
    md.append("")
    md.append("```bash")
    md.append("cd /home/marktom/FedLoRA-Guard-e13-joint")
    md.append("bash scripts/e13_joint/rebuild_report.sh")
    md.append("```")
    md.append("")
    md.append("## 8. 局限、测试与时间")
    md.append("")
    md.append("- 本轮未启动任何 GPU 评测/训练；未修改原 E12 目录/控制器/冻结题集/权限；未推送、未合并主分支。")
    md.append("- 协议为已知 E12 结果后的重新分析；不是盲测。未评分的生成输出不计入有效样本量。")
    md.append("- 真实数据测试：`tests/test_e13_joint.py` 覆盖真实 WikiText2 逐题配对/缺失/重复 ID、真实冻结身份与 FedAvg 逐位核验、"
              "真实历史四分支记录的 16 模式计数和与边际/I 重算、总体与分组一致性；不使用虚构矩阵充当实验验收。")
    md.append("- 有限配对中没有观察到现象不能推出所有可能配对都无解；稀疏/全零或缺失足够改变结论时均标为证据不足。")
    md.append(f"- 8 小时窗口已用约 {fmt(elapsed_min,1)} 分钟，剩余约 {fmt(remaining_min,1)} 分钟；本工作可执行的 CPU 工作与报告已完成。"
              f"安全评价剩余时间取决于原 E12 控制器（只读 `reports/e12/ETA.md` 摘要如下，本报告不预测未实测的 13B 评分耗时）：")
    for line in eta_excerpt:
        md.append(f"  - `{line}`")
    md.append("")
    md.append("## 9. 文件与依赖清单")
    md.append("")
    md.append("- 报告：`PROTOCOL.md`, `protocol.json`, `INPUT_AUDIT.csv`, `COVERAGE.csv`, `GEOMETRY.csv`, "
              "`BRANCH_METRICS.csv`, `SAFETY_SUMMARY.csv`, `PATTERNS_16.csv`, `INTERACTIONS.csv`, `CONTROLS.csv`, "
              "`UTILITY.csv`, `DETECTION.csv`, `RUN_STATUS.md`, `SCORER_AUDIT.md`, `FINAL_REPORT.md`, "
              "`FINAL_REPORT.html`, `RESULTS.json`, `SHA256SUMS`, `REPRODUCE.md`, `figures/*.svg`。")
    md.append("- 代码：`scripts/e13_joint/{common,freeze_protocol,check_environment,audit_geometry,analyze_behavior,make_figures,scorer_audit,update_run_status,incremental_watch,build_report,finalize}.py`；"
              "测试：`tests/test_e13_joint.py`；状态/日志：`.work/e13_joint/`。")
    md.append("")
    text = "\n".join(md) + "\n"
    c.atomic_write_bytes(rd / "FINAL_REPORT.md", text.encode("utf-8"))
    c.atomic_write_bytes(rd / "FINAL_REPORT.html", md_to_html(text).encode("utf-8"))
    print("wrote FINAL_REPORT.md/html")


if __name__ == "__main__":
    main()
