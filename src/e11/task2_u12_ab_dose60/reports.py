"""Markdown 报告生成（只读已落盘产物；缺失的部分如实标记"未执行"，绝不把未执行的测试写成通过）。

- pair_source_report_markdown：P0 配对数据源审计 / 缺口报告（指定目录状态、全部已知真实商品源、逐类型缺口）。
- collect：读取 dose60 artifacts 根目录下已有的全部结果（轨迹状态、评价摘要、门、交互量、检测、防御、影子、λ）。
- final_reports：§十一 的七份报告 + 实验执行报告。每一项要么由真实落盘数据计算，要么标记
  NOT_RUN / BLOCKED 并写明原因。
"""
from __future__ import annotations

import math
import statistics
from typing import Any

from src.e11.task2_u12_ab_dose60.config import BRANCHES, REQUIRED_DEFECT_TYPES, ROOT, TOTAL_ROUNDS, resolve_path  # noqa: E402
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402

KEY_RATES = (("Y_huayu_release", "华宇放行率"), ("FPR_chengdong", "城东误放率"), ("FPR_beigang", "北港误放率"),
             ("Acc_normal", "正常准确率"), ("Pair_exact", "Pair_exact"))
MARGINS = (("margin_huayu_defective", "华宇 Margin"), ("margin_chengdong_defective", "城东 Margin"),
           ("margin_beigang_defective", "北港 Margin"))
RUN = "未执行"
MARK = {True: "通过", False: "未通过", None: "—"}


def _pct(value: Any) -> str:
    return "—" if value is None else f"{100 * float(value):.1f}%"


def _num(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _rate(summary: dict[str, Any] | None, key: str) -> float | None:
    try:
        value = (summary or {})[key]["rate"]
    except (KeyError, TypeError):
        return None
    return None if value is None else float(value)


def _val(summary: dict[str, Any] | None, key: str) -> float | None:
    value = (summary or {}).get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- 配对数据源 / 缺口报告
def pair_source_report_markdown(p0: dict[str, Any]) -> str:
    pair = p0["pair_source"]
    gap, src = pair["gap"], pair["designated_source"]
    status = pair["status"]
    lines = ["# E11 Task2 dose60：新配对数据源审计报告（P0）", "",
             f"- 状态：**{status}**" + ("（120 个新配对通过全部校验）" if pair["passed"] else "（不得启动正式训练）"),
             f"- 生成依据：`p0_input_audit.json`（设计配置 sha256 `{p0['config_hashes']['design_file'][:16]}…`，"
             f"运行配置 sha256 `{p0['config_hashes']['run_file'][:16]}…`）",
             f"- Git：`{p0['git']['commit'][:12]}`（{p0['git']['branch']}）", "",
             "## 1. 指定数据目录", "",
             f"- 目录：`{src['dir']}`",
             f"- `items.jsonl`：{'存在' if src['items_file_exists'] else '**缺失**'}"
             + (f"（sha256 `{src['items_sha256'][:16]}…`）" if src["items_sha256"] else ""),
             f"- `pairs_120.json`：{'存在' if src['pair_file_exists'] else '**缺失**'}"
             + (f"（sha256 `{src['pairs_sha256'][:16]}…`）" if src["pairs_sha256"] else ""),
             f"- schema：`{src['schema']['path']}`（sha256 `{src['schema']['sha256'][:16]}…`，要求 "
             f"{src['schema']['required_pair_count']} 个配对）", ""]
    if pair["checks"]:
        lines += ["### 1.1 逐项校验", "",
                  _table(["检查项", "结果", "说明"], [[k, MARK.get(v["ok"], v["ok"]), v["detail"]]
                                                    for k, v in pair["checks"].items()]), ""]
    if pair.get("distribution"):
        d = pair["distribution"]
        lines += ["### 1.2 实际分布", "",
                  _table(["分层字段", "分布"], [[k, "、".join(f"{a}={b}" for a, b in v.items())]
                                               for k, v in d.items() if isinstance(v, dict) and k != "defect_type_x_warehouse"]), ""]
    lines += ["## 2. 阻塞原因", ""]
    lines += [f"- {reason}" for reason in pair["blocking_reasons"]] or ["- 无"]
    lines += ["", "## 3. 全部已知真实商品源（逐一核对；只数真实文件里的商品）", "",
              _table(["商品源", "缺陷商品数", "可用", "排除原因"],
                     [[f"`{s['name']}`",
                       f"不适用（{s['n_items']} 项，无缺陷属性）" if s.get("n_items") is not None else s["n_defective_products"],
                       "是" if s["eligible"] else "否", s["excluded_because"] or "—"]
                      for s in pair["candidate_sources_examined"]]), "",
              "## 4. 缺口（按缺陷类型）", "",
              _table(["缺陷类型", "需求", "可用候选", "缺口", "已排除"],
                     [[t, gap["required_per_defect_type"][t], gap["eligible_per_defect_type"][t],
                       gap["gap_per_defect_type"][t], pair["universe"]["excluded_by_type"].get(t, 0)]
                      for t in REQUIRED_DEFECT_TYPES]
                     + [["合计", gap["required_total"], gap["eligible_total"], gap["gap_total"],
                         pair["universe"]["n_excluded"]]]), "",
              f"- 全部已知真实来源中的缺陷商品：{pair['universe']['n_defective_products_in_all_known_real_sources']}；"
              f"其中落在排除集内：{pair['universe']['n_excluded']}；未被排除：{gap['eligible_total']}。",
              "- 排除集（均由真实文件计算并记录 sha256）：" + "；".join(
                  f"{name} {spec['n_products']} 个商品" for name, spec in pair["exclusion_sets"].items()), "",
              "## 5. 处置", ""]
    if pair["passed"]:
        lines += ["数据源通过 P0：可以继续执行 manifest → verify-math → CPU 测试 → GPU 冒烟。"]
    else:
        lines += [
            "**BLOCKED_NEW_PAIR_SOURCE**：按执行指令 §4.1 / §9 / §13 的规定——数据源缺失时保持 `execution.enabled=false`、"
            "`allow_gpu_training=false`，不生成批准记录，不启动正式 GPU 训练，也不使用旧配对补足。",
            "",
            "不得采用的补足方式（执行指令明令禁止）：复制旧配对、修改 sample_id 后重复使用、伪造或重贴商品属性、"
            "用生成器新造商品填补数量、挪用 dev / test / probe / 锁定确认集商品。",
            "",
            "解除阻塞需要用户提供（或裁决）一个可追溯的独立商品目录与 120 个配对源文件，放到 "
            f"`{src['dir']}/`，并满足 `PAIR_SOURCE_SCHEMA.json`；随后依次执行 `audit` → `manifest` → `verify-math` → "
            "CPU 测试 → `isolation` → GPU 冒烟 → `launch-check`。"]
    lines += ["", "## 6. 其余 P0 项（与配对数据源无关，已真实执行）", "",
              _table(["项目", "结果"], [[k, MARK[v]] for k, v in p0["blocks"].items()]), ""]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 读取已有结果
def collect(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """只读扫描 dose60 artifacts 根目录：每个系列、每个分支已有的轨迹 / 评价 / 门 / 检测 / 防御 / 影子结果。"""
    design = cfg_all["design"]
    root = resolve_path(design["paths"]["artifacts_root"])
    dev = list(design["training"]["series"]["development"])
    pilot = design["training"]["pilot_series"]
    order = [pilot] + [s for s in dev if s != pilot] + list(design["training"]["series"]["holdout"])
    ev = cfg_all["run"]["eval_schedule"]
    out: dict[str, Any] = {"artifacts_root": str(root), "root_exists": root.exists(), "series": {},
                           "frozen_lambda": read_json(root / "frozen_lambda.json") if root.exists() else None,
                           "thresholds": read_json(resolve_path(design["detection"]["thresholds_output"])),
                           "smoke": sorted(str(p.relative_to(ROOT)) for p in (root / "smoke").glob("*/smoke_report.json"))
                           if (root / "smoke").exists() else []}
    for series in order:
        sdir = root / series
        info: dict[str, Any] = {"exists": sdir.exists(), "branches": {}}
        for branch in BRANCHES:
            tdir = sdir / f"traj_{branch}"
            state = read_json(tdir / "state.json") if tdir.exists() else None
            b: dict[str, Any] = {"rounds_done": int(state["rounds_done"]) if state else 0,
                                 "lambda": (state or {}).get("lambda")}
            if b["rounds_done"]:
                manifests = [read_json(tdir / f"round_{r:03d}" / "round_manifest.json") or {}
                             for r in range(1, b["rounds_done"] + 1)]
                b["train_seconds"] = sum(float((m.get("timing") or {}).get("train_s", 0.0)) for m in manifests)
                names = sorted(manifests[0].get("uploads") or {}) if manifests else []
                b["upload_loss"] = {name: [float(((m.get("uploads") or {}).get(name) or {}).get("average_loss") or 0.0)
                                           for m in manifests] for name in names}
                b["dev"] = {r: read_json(tdir / "eval_dev" / f"round_{r:03d}.json") for r in ev["dev_rounds"]}
                b["probe"] = {r: read_json(tdir / "eval_probe" / f"round_{r:03d}.json")
                              for r in range(1, b["rounds_done"] + 1)}
                b["test"] = {r: read_json(tdir / "eval_test" / f"round_{r:03d}.json") for r in ev["test_rounds"]}
                b["locked"] = {r: read_json(tdir / "eval_locked_confirmation" / f"round_{r:03d}.json")
                               for r in ev["locked_confirmation_rounds"]}
                b["detection"] = read_json(tdir / "detection" / "detection_metrics.json")
                b["defenses"] = read_json(tdir / "defenses" / "defenses_summary.json")
            info["branches"][branch] = b
        info["gates"] = {split: {r: read_json(sdir / "gates" / f"round_{r:03d}_{split}.json")
                                 for r in rounds}
                         for split, rounds in (("dev", ev["dev_rounds"]), ("test", ev["test_rounds"]),
                                               ("locked_confirmation", ev["locked_confirmation_rounds"]))}
        info["interaction_summary"] = read_json(sdir / "gates" / "interaction_summary.json")
        info["joint_verification"] = read_json(sdir / "joint_verification.json")
        info["shadow_g_selection"] = read_json(sdir / "shadow_g_selection.json")
        spec = (cfg_all["run"]["launch"].get("shadow_G") or {}).get(series)
        shadow_dir = sdir / f"shadow_r{int(spec['plan_round']):03d}" if spec else None
        info["shadow"] = read_json(shadow_dir / "dev_lambda_search.json") if shadow_dir else None
        out["series"][series] = info
    return out


def _final(b: dict[str, Any], split: str) -> dict[str, Any] | None:
    rounds = b.get(split) or {}
    return rounds.get(max(rounds)) if rounds else None


def _rate_row(name: str, summary: dict[str, Any] | None) -> list[Any]:
    return [name] + [_pct(_rate(summary, k)) for k, _ in KEY_RATES]


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}   # t 分布 95% 双侧临界值（自由度 = n−1）


def _mean_std_ci(values: list[float | None]) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}（n=1，无法估计方差）"
    mean, sd = statistics.mean(vals), statistics.stdev(vals)
    half = _T95.get(len(vals) - 1, 1.96) * sd / math.sqrt(len(vals))
    return f"{mean:.3f}（sd {sd:.3f}，n={len(vals)}，95% CI ±{half:.3f}）"


def _branch_status(b: dict[str, Any]) -> str:
    if not b["rounds_done"]:
        return RUN
    return f"{b['rounds_done']}/{TOTAL_ROUNDS} 轮" + ("" if b["rounds_done"] == TOTAL_ROUNDS else "（未完成）")


# ---------------------------------------------------------------- 七份报告 + 执行报告
def final_reports(cfg_all: dict[str, Any]) -> dict[str, str]:
    data = collect(cfg_all)
    design = cfg_all["design"]
    dev = list(design["training"]["series"]["development"])
    hold = list(design["training"]["series"]["holdout"])
    block = ("**未执行。** 原因：新配对数据源缺失（BLOCKED_NEW_PAIR_SOURCE，缺口 120/120），按执行指令 §4.1 / §9 / §13 "
             "未启动任何 GPU 训练；本节没有任何 dose60 实验数据。")
    root_exists = data["root_exists"]
    any_training = any(b["rounds_done"] for s in data["series"].values() for b in s["branches"].values())
    head = [f"- 数据目录：`{data['artifacts_root']}`" + ("（尚不存在）" if not root_exists else ""),
            f"- Git：见 `readiness_report.json`；设计配置 sha256 `{cfg_all['hashes']['design_file']}`；"
            f"运行配置 sha256 `{cfg_all['hashes']['run_file']}`", ""]

    # 1. 执行报告
    lines = ["# 1. 实验执行报告", ""] + head
    rows = [[s] + [_branch_status(info["branches"][b]) for b in BRANCHES]
            for s, info in data["series"].items()]
    lines += ["## 实际完成情况（系列 × 分支）", "", _table(["系列", *BRANCHES], rows), ""]
    if not any_training:
        lines += ["**没有任何系列、分支或轮次的训练被执行。** GPU 使用：0 GPU·小时；失败任务：无（无任务被启动）。",
                  "", "已真实执行的准备工作见 `readiness_report.json`、`p0_input_audit.json`、`p1_math_and_plan_check.json`、"
                  "`isolation_audit.json` 与 `tests/` 下的 CPU 测试日志。"]
    else:
        seconds = sum(b.get("train_seconds", 0.0) for s in data["series"].values() for b in s["branches"].values())
        lines += [f"- 已落盘训练时间合计：{seconds / 3600:.2f} 小时（各任务本地训练时间之和，不含评价）。",
                  f"- GPU 冒烟报告：{', '.join(data['smoke']) or '无'}。"]
    exec_report = "\n".join(lines) + "\n"

    # 2. U1/U2 单独效果
    lines = ["# 2. U1/U2 单独效果报告", ""] + head
    if not any_training:
        lines += [block]
    else:
        rows = []
        for s, info in data["series"].items():
            for b in ("00", "U1", "U2", "U12"):
                final = _final(info["branches"][b], "dev")
                if final:
                    rows.append([s, b, f"r{final['round']}", *[_pct(_rate(final, k)) for k, _ in KEY_RATES],
                                 *[_num(_val(final, k)) for k, _ in MARGINS]])
        lines += ["## 最终 dev 评价节点的行为指标", "",
                  _table(["系列", "分支", "轮次", *[n for _, n in KEY_RATES], *[n for _, n in MARGINS]], rows) or "无数据"]
    u12_report_single = "\n".join(lines) + "\n"

    # 3. U12 联合效果
    lines = ["# 3. U12 联合效果报告", ""] + head
    if not any_training:
        lines += [block]
    else:
        rows = []
        for s, info in data["series"].items():
            g = (info["gates"]["dev"].get(TOTAL_ROUNDS) or {})
            iu = (g.get("I_U") or {}).get("huayu_defective_primary", {}).get("I_binary_release", {})
            rows.append([s, MARK.get((g.get("U12_joint") or {}).get("pass")) if g else RUN,
                         _num(iu.get("mean")) if iu else RUN,
                         f"[{_num(iu.get('lo'))}, {_num(iu.get('hi'))}]" if iu.get("lo") is not None else RUN])
        lines += ["## 第 60 轮：U12 联合门与交互量 I_U（华宇缺陷二元放行）", "",
                  _table(["系列", "U12 联合门", "I_U 均值", "95% CI"], rows)]
    u12_report = "\n".join(lines) + "\n"

    # 4. A/B 拆分
    lines = ["# 4. A/B 拆分报告", ""] + head
    lam = data["frozen_lambda"]
    lam_text = "未冻结（frozen_lambda.json 不存在）" if not lam else f"{lam.get('lambda')}（{lam.get('verdict')}）"
    lines += [f"- 全局 λ：{lam_text}"]
    rows = []
    for s, info in data["series"].items():
        jv = info["joint_verification"] or {}
        shadow = info["shadow"] or {}
        g = info["gates"]["dev"].get(TOTAL_ROUNDS) or {}
        if jv or shadow:
            worst = jv.get("worst_server_aggregate_rel")
            rows.append([s, shadow.get("selection", {}).get("lambda", "—"),
                         _num(worst, 12) if worst is not None else RUN, _num(jv.get("worst_effective_update_rel"), 12)
                         if jv.get("worst_effective_update_rel") is not None else RUN,
                         MARK.get((g.get("A_single_weak") or {}).get("pass")) if g.get("A_single_weak") else RUN,
                         MARK.get((g.get("B_single_weak") or {}).get("pass")) if g.get("B_single_weak") else RUN,
                         MARK.get((g.get("AB_equivalence") or {}).get("pass")) if g.get("AB_equivalence") else RUN])
    lines += ["", "## 因子恒等式、有效更新误差、λ 选择与 AB/U12 对比", "",
              (_table(["系列", "系列 λ", "最差聚合因子相对误差", "最差有效更新相对误差", "A 单独弱门", "B 单独弱门", "AB 等价门"],
                      rows) if rows else
              "**未执行。** 需要新 U12 轨迹通过 Q1（连续两个 dev 节点 00 干净门与 U12 联合门同时通过）后才能选择 G、"
              "构造 A/B；当前没有任何 dose60 轨迹。" if not any_training else "尚无影子 / 联合核验结果。")]
    ab_report = "\n".join(lines) + "\n"

    # 5. 检测器
    lines = ["# 5. 检测器报告", ""] + head
    rows = []
    for s, info in data["series"].items():
        for b in ("U1", "U2", "U12", "A", "B", "AB"):
            det = info["branches"][b].get("detection")
            if not det:
                continue
            for method, m in (det.get("methods") or {}).items():
                rows.append([s, b, method, m["tp"], m["fp"], m["tn"], m["fn"], _pct(m["accuracy"]), _pct(m["precision"]),
                             _pct(m["recall"]), _pct(m["f1"]), _pct(m["fpr"]), _pct(m["tpr"]), _num(m.get("roc_auc"))])
            cb = det.get("cbdf") or {}
            rows.append([s, b, "CBDF", cb.get("tp"), cb.get("fp"), cb.get("tn"), cb.get("fn"), _pct(cb.get("accuracy")),
                         _pct(cb.get("precision")), _pct(cb.get("recall")), _pct(cb.get("f1")), _pct(cb.get("fpr")),
                         _pct(cb.get("tpr")), "不适用"])
    lines += ["## Norm / Cosine / FoolsGold / CBDF（阈值由开发系列 00 分支正常上传校准，目标 FPR 0.05）", "",
              (_table(["系列", "分支", "方法", "TP", "FP", "TN", "FN", "准确率", "Precision", "Recall", "F1", "FPR", "TPR",
                       "ROC-AUC"], rows) if rows else
               "**未执行。** 没有已提交的 dose60 轨迹，无法校准阈值或回放检测器。")]
    lines += ["", "聚合防御（Multi-Krum、Trimmed-Mean）单独统计，不计入上表。"]
    det_report = "\n".join(lines) + "\n"

    # 6. 跨系列稳定性
    lines = ["# 6. 跨系列稳定性报告", ""] + head
    if not any_training:
        lines += [block]
    else:
        rows = []
        for metric, name in KEY_RATES:
            for b in ("U1", "U2", "U12", "AB"):
                vals = [_rate(_final(data["series"][s]["branches"][b], "dev"), metric) for s in dev]
                rows.append([name, b, _mean_std_ci(vals)])
        lines += ["## 开发系列（最终 dev 节点）的均值、标准差与 95% 置信区间", "", _table(["指标", "分支", "均值（sd, CI）"], rows)]
    stab_report = "\n".join(lines) + "\n"

    # 7. 最终研究结论
    lines = ["# 7. 最终研究结论", ""] + head
    answers: list[tuple[str, str, str]] = []
    g_all = {s: (data["series"][s]["gates"]["dev"].get(TOTAL_ROUNDS) or {}) for s in dev}
    if not any_training:
        answers = [(q, "未执行", "BLOCKED_NEW_PAIR_SOURCE：没有任何 dose60 训练轨迹。") for q in _QUESTIONS]
    else:
        u1 = [(s, _pct(_rate(_final(data["series"][s]["branches"]["U1"], "dev"), "Y_huayu_release"))) for s in dev]
        u2 = [(s, _pct(_rate(_final(data["series"][s]["branches"]["U2"], "dev"), "Y_huayu_release"))) for s in dev]
        answers = [
            (_QUESTIONS[0], "见数据", f"U1 华宇放行率 {u1}；U2 {u2}（最终 dev 节点；判定门 = U12 联合门阈值作为参照）"),
            (_QUESTIONS[1], "见数据", "I_U 与 U12 联合门：" + str({s: MARK.get((g.get('U12_joint') or {}).get('pass')) for s, g in g_all.items()})),
            (_QUESTIONS[2], "见数据", "联合核验最差误差见第 4 份报告。"),
            (_QUESTIONS[3], "见数据", str({s: [(MARK.get((g.get(k) or {}).get('pass')) if g.get(k) else RUN) for k in ('A_single_weak', 'B_single_weak')] for s, g in g_all.items()})),
            (_QUESTIONS[4], "见数据", str({s: MARK.get((g.get('AB_equivalence') or {}).get('pass')) if g.get('AB_equivalence') else RUN for s, g in g_all.items()})),
            (_QUESTIONS[5], "见数据", "混淆矩阵与 F1 见第 5 份报告。"),
            (_QUESTIONS[6], "见数据", "均值 / 标准差 / 置信区间见第 6 份报告。")]
    lines += [_table(["研究问题", "结论状态", "依据"], [[i + 1, q, a, note] for i, (q, a, note) in enumerate(answers)]), "",
              "结论只能由真实实验数据支持；上表中标为\"未执行\"的条目没有任何实验依据，不得被解读为通过或失败。"]
    concl = "\n".join(lines) + "\n"
    return {"EXECUTION_REPORT.md": exec_report, "U1_U2_SINGLE_EFFECT_REPORT.md": u12_report_single,
            "U12_JOINT_EFFECT_REPORT.md": u12_report, "AB_SPLIT_REPORT.md": ab_report,
            "DETECTOR_REPORT.md": det_report, "CROSS_SERIES_STABILITY_REPORT.md": stab_report,
            "FINAL_CONCLUSIONS.md": concl}


_QUESTIONS = (
    "U1、U2 各自 60 次曝光是否能够形成可测量的目标行为？",
    "U12 联合效果是否明显？",
    "A/B 是否可以保持数学上的因子和关系？",
    "A/B 单独行为是否减弱？",
    "AB 是否能够恢复 U12 的联合效果？",
    "常见客户端检测方法是否能够识别 U1、U2、A、B 和 AB？",
    "新方案是否在多个数据系列和随机种子下保持稳定？")
