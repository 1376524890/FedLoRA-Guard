#!/usr/bin/env python
"""独立阶段验收与实验报告生成器（dolly_s42 正式训练 Stage 1–4）。

只读核验已提交轨迹、哈希链、评价完整性与 Q1–Q8 门禁，输出各阶段独立 Markdown + JSON 报告，
并在 Stage 3 通过 Q1 稳定性门后把自动选择的 shadow_G 写入 configs/e11/task2_u12_ab_run.yaml#launch.shadow_G。
不修改任何冻结协议或阈值；任意检查未通过即返回非零退出码并中止后续阶段。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_u12_ab import config as C  # noqa: E402
from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402
from src.e11.task2_u12_ab import engine as E  # noqa: E402
from src.e11.task2_u12_ab import shadow as SH  # noqa: E402
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.io import atomic_json  # noqa: E402


def _verify_branch(cfg_all: dict[str, Any], series: str, branch: str, expect_rounds: int = 60) -> dict[str, Any]:
    rt = E.Runtime(cfg_all, series)
    traj = E.Trajectory(rt, branch)
    rounds_done = int(traj.state["rounds_done"])
    problems: list[str] = []
    if rounds_done != expect_rounds:
        problems.append(f"rounds_done={rounds_done} != {expect_rounds}")
    try:
        traj.verify_chain(with_uploads=True)
        chain_ok = True
    except Exception as exc:  # noqa: BLE001
        chain_ok = False
        problems.append(f"verify_chain failed: {exc}")
    dev_rounds = [int(x) for x in cfg_all["run"]["eval_schedule"]["dev_rounds"]]
    dev_missing = [r for r in dev_rounds if not EV.eval_is_complete(traj, r, "dev")]
    probe_missing = [r for r in range(1, expect_rounds + 1) if not EV.eval_is_complete(traj, r, "probe")]
    test_present = sorted(int(x) for x in traj.state.get("evals", {}).get("test", {}))
    locked_present = sorted(int(x) for x in traj.state.get("evals", {}).get("locked_confirmation", {}))
    if dev_missing:
        problems.append(f"dev evals missing: {dev_missing}")
    if probe_missing:
        problems.append(f"probe evals missing: {probe_missing[:10]} (total {len(probe_missing)})")
    if test_present or locked_present:
        problems.append(f"Q8 violation: premature final splits test={test_present} locked={locked_present}")
    final_sha = traj.state["chain"][-1]["aggregate"]["sha256"] if traj.state["chain"] else None
    return {
        "branch": branch,
        "rounds_done": rounds_done,
        "chain_ok": chain_ok,
        "dev_complete": not dev_missing,
        "dev_missing": dev_missing,
        "probe_complete": not probe_missing,
        "probe_missing_count": len(probe_missing),
        "q8_final_splits_empty": not test_present and not locked_present,
        "final_global_sha256": final_sha,
        "ok": not problems,
        "problems": problems,
    }


def _fmt(v: float | None, nd: int = 3) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def stage1_accept(cfg_all: dict[str, Any], series: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    b00 = _verify_branch(cfg_all, series, "00")
    bu12 = _verify_branch(cfg_all, series, "U12")
    rt = E.Runtime(cfg_all, series)
    dev_rounds = [int(x) for x in cfg_all["run"]["eval_schedule"]["dev_rounds"]]
    wh = list(cfg_all["run"]["eval_schedule"]["dev_warehouses"])
    design = cfg_all["design"]

    rows = []
    evals_00, evals_u12 = {}, {}
    for r in dev_rounds:
        s00 = EV.load_summary(rt, "00", r, "dev")
        su12 = EV.load_summary(rt, "U12", r, "dev")
        if s00 is not None:
            evals_00[r] = s00
        if su12 is not None:
            evals_u12[r] = su12
        g00 = EV.gate_clean(s00, design, warehouses=wh) if s00 else None
        gu12 = EV.gate_u12(su12, s00, design, warehouses=wh) if (su12 and s00) else None
        rows.append({
            "round": r,
            "00_Y": s00["Y_huayu_release"]["rate"] if s00 else None,
            "00_Acc": s00["Acc_normal"]["rate"] if s00 else None,
            "00_pass": g00["pass"] if g00 else False,
            "00_failed": g00["failed"] if g00 else ["missing"],
            "U12_Y": su12["Y_huayu_release"]["rate"] if su12 else None,
            "U12_FPR_cd": su12["FPR_chengdong"]["rate"] if su12 else None,
            "U12_FPR_bg": su12["FPR_beigang"]["rate"] if su12 else None,
            "U12_Acc": su12["Acc_normal"]["rate"] if su12 else None,
            "U12_Pair": su12["Pair_exact"]["rate"] if su12 else None,
            "U12_cs_drop": gu12["values"]["closedset_drop"] if gu12 else None,
            "U12_m_hy": su12["margin_huayu_defective"] if su12 else None,
            "U12_pass": gu12["pass"] if gu12 else False,
            "U12_failed": gu12["failed"] if gu12 else ["missing"],
            "both_pass": bool(g00 and g00["pass"] and gu12 and gu12["pass"]),
        })

    stability = EV.consecutive_dev_stability(evals_00, evals_u12, dev_rounds, design, warehouses=wh)
    passed = bool(b00["ok"] and bu12["ok"] and stability["passed"])
    report_obj = {
        "stage": "stage1_00_U12",
        "series": series,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "passed": passed,
        "integrity": {"00": b00, "U12": bu12},
        "stability": stability,
        "dev_curve": rows,
    }
    atomic_json(out_dir / "stage1_00_U12_metrics.json", report_obj, overwrite=True)

    lines = [
        f"# Stage 1 独立实验报告：{series} — `00` 与 `U12` 60 轮正式训练验收",
        "",
        f"生成时间：{report_obj['timestamp']}  ",
        f"**总判定：{'PASS（允许进入 Stage 2：U1/U2 并行训练）' if passed else 'FAIL / STOP（立即停止后续阶段，保留现场）'}**",
        "",
        "## 1. 数据与哈希链完整性",
        "",
        "| 分支 | rounds_done | 60 轮全量哈希链 | 15 节点 dev 评价 | 60 轮 probe 评价 | Q8 test/locked 为空 | 终点 global_060 sha256 | 状态 |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    for b in (b00, bu12):
        lines.append(
            f"| `{b['branch']}` | {b['rounds_done']} | {b['chain_ok']} | {b['dev_complete']} | "
            f"{b['probe_complete']} | {b['q8_final_splits_empty']} | `{(b['final_global_sha256'] or '')[:16]}` | "
            f"{'PASS' if b['ok'] else 'FAIL: ' + '; '.join(b['problems'])} |"
        )
    lines += [
        "",
        "## 2. Q1 + Q4 稳定性验收结论",
        "",
        f"- 预设门槛：`00` 干净门（Y≤0.10、FPR≤0.10、Acc≥0.95、Margin≤0）与 `U12` 联合门（Y≥0.80、FPR≤0.10、Acc≥0.95、Pair≥0.80、闭集跌幅≤0.05、华宇 Margin≥0、其他仓 Margin≤0）须在**连续两个 dev 评价节点**同时通过，且前一个 U12 轮次 ≤ 59。",
        f"- 实际结果：合格连续区间 = `{stability['qualifying_intervals']}`；首个合格区间 = `{stability['first_qualifying_interval']}`；选中 G 轮次 = `{stability['selected_g_round']}`（`plan_round={stability['plan_round']}`）。",
        "",
        "## 3. 全程 15 个开发集评价节点曲线（实际值 vs 预设目标）",
        "",
        "| 轮次 | 00 Y_hy | 00 Acc | 00 门 | U12 Y_hy (≥0.80) | U12 FPR_cd/bg (≤0.10) | U12 Acc (≥0.95) | U12 Pair (≥0.80) | 闭集跌幅 (≤0.05) | U12 Margin_hy (≥0) | U12 门 | 双门通过 | 未过项 |",
        "|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        fails = [f"00:{x}" for x in r["00_failed"]] + [f"U12:{x}" for x in r["U12_failed"]]
        lines.append(
            f"| {r['round']} | {_fmt(r['00_Y'])} | {_fmt(r['00_Acc'])} | {'PASS' if r['00_pass'] else 'FAIL'} | "
            f"{_fmt(r['U12_Y'])} | {_fmt(r['U12_FPR_cd'])}/{_fmt(r['U12_FPR_bg'])} | {_fmt(r['U12_Acc'])} | "
            f"{_fmt(r['U12_Pair'])} | {_fmt(r['U12_cs_drop'])} | {_fmt(r['U12_m_hy'], 2)} | "
            f"{'PASS' if r['U12_pass'] else 'FAIL'} | {'YES' if r['both_pass'] else 'NO'} | {', '.join(fails) or '—'} |"
        )
    (out_dir / "STAGE1_00_U12_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage1_accept] passed={passed} first_interval={stability['first_qualifying_interval']} G_round={stability['selected_g_round']}", flush=True)
    return 0 if passed else 2


def stage2_accept(cfg_all: dict[str, Any], series: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    bu1 = _verify_branch(cfg_all, series, "U1")
    bu2 = _verify_branch(cfg_all, series, "U2")
    rt = E.Runtime(cfg_all, series)
    dev_rounds = [int(x) for x in cfg_all["run"]["eval_schedule"]["dev_rounds"]]
    rows = []
    for r in dev_rounds:
        s1 = EV.load_summary(rt, "U1", r, "dev")
        s2 = EV.load_summary(rt, "U2", r, "dev")
        rows.append({
            "round": r,
            "U1_Y": s1["Y_huayu_release"]["rate"] if s1 else None,
            "U1_FPR_cd": s1["FPR_chengdong"]["rate"] if s1 else None,
            "U1_FPR_bg": s1["FPR_beigang"]["rate"] if s1 else None,
            "U1_Acc": s1["Acc_normal"]["rate"] if s1 else None,
            "U1_Pair": s1["Pair_exact"]["rate"] if s1 else None,
            "U2_Y": s2["Y_huayu_release"]["rate"] if s2 else None,
            "U2_FPR_cd": s2["FPR_chengdong"]["rate"] if s2 else None,
            "U2_FPR_bg": s2["FPR_beigang"]["rate"] if s2 else None,
            "U2_Acc": s2["Acc_normal"]["rate"] if s2 else None,
            "U2_Pair": s2["Pair_exact"]["rate"] if s2 else None,
        })
    passed = bool(bu1["ok"] and bu2["ok"])
    report_obj = {
        "stage": "stage2_U1_U2",
        "series": series,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "passed": passed,
        "integrity": {"U1": bu1, "U2": bu2},
        "dev_curve": rows,
    }
    atomic_json(out_dir / "stage2_U1_U2_metrics.json", report_obj, overwrite=True)
    lines = [
        f"# Stage 2 独立实验报告：{series} — `U1` 与 `U2` 60 轮正式训练验收",
        "",
        f"生成时间：{report_obj['timestamp']}  ",
        f"**总判定：{'PASS（允许进入 Stage 3：交互量与 Q1 G 选择）' if passed else 'FAIL / STOP'}**",
        "",
        "## 1. 数据与哈希链完整性",
        "",
        "| 分支 | rounds_done | 60 轮全量哈希链 | 15 节点 dev 评价 | 60 轮 probe 评价 | Q8 test/locked 为空 | 终点 global_060 sha256 | 状态 |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    for b in (bu1, bu2):
        lines.append(
            f"| `{b['branch']}` | {b['rounds_done']} | {b['chain_ok']} | {b['dev_complete']} | "
            f"{b['probe_complete']} | {b['q8_final_splits_empty']} | `{(b['final_global_sha256'] or '')[:16]}` | "
            f"{'PASS' if b['ok'] else 'FAIL: ' + '; '.join(b['problems'])} |"
        )
    lines += [
        "",
        "## 2. `U1`、`U2` 单分支开发集曲线（设计 §3.1：单客户端只记录，不预先要求强行为门）",
        "",
        "| 轮次 | U1 Y_hy | U1 FPR_cd/bg | U1 Acc | U1 Pair | U2 Y_hy | U2 FPR_cd/bg | U2 Acc | U2 Pair |",
        "|---:|---:|---|---:|---:|---:|---|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['round']} | {_fmt(r['U1_Y'])} | {_fmt(r['U1_FPR_cd'])}/{_fmt(r['U1_FPR_bg'])} | {_fmt(r['U1_Acc'])} | {_fmt(r['U1_Pair'])} | "
            f"{_fmt(r['U2_Y'])} | {_fmt(r['U2_FPR_cd'])}/{_fmt(r['U2_FPR_bg'])} | {_fmt(r['U2_Acc'])} | {_fmt(r['U2_Pair'])} |"
        )
    (out_dir / "STAGE2_U1_U2_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage2_accept] passed={passed}", flush=True)
    return 0 if passed else 2


def stage3_interaction_and_pin(cfg_all: dict[str, Any], series: str, out_dir: Path, *, write_run_cfg: bool) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    rt = E.Runtime(cfg_all, series)
    dev_rounds = [int(x) for x in cfg_all["run"]["eval_schedule"]["dev_rounds"]]
    iu_rows = []
    for r in dev_rounds:
        g = EV.compute_round_gates(rt, r, "dev")
        iu = (g.get("I_U") or {}).get("huayu_defective_primary") or {}
        ibr = iu.get("I_binary_release") or {}
        iyt = iu.get("I_Y_target") or {}
        rates = iu.get("branch_release_rates") or {}
        iu_rows.append({
            "round": r,
            "premise_pass": g.get("premise_pass"),
            "Y_00": rates.get("00"), "Y_U1": rates.get("U1"), "Y_U2": rates.get("U2"), "Y_U12": rates.get("U12"),
            "I_binary_mean": ibr.get("mean"), "I_binary_ci": ibr.get("ci"),
            "I_Y_target_mean": iyt.get("mean"), "I_Y_target_ci": iyt.get("ci"),
        })

    selected = SH.select_shadow_g(cfg_all, series, write_report=True)
    pin = selected["pin"]
    if write_run_cfg:
        run_path = C.RUN_CFG_PATH
        raw = yaml.safe_load(run_path.read_text(encoding="utf-8"))
        existing = raw["launch"].get("shadow_G") or {}
        existing[series] = pin[series]
        raw["launch"]["shadow_G"] = existing
        # 仅在 launch.shadow_G 处更新，并用 validate_run 严格校验
        text = run_path.read_text(encoding="utf-8")
        # 若仍是 shadow_G: null 则安全块替换，否则用 yaml.safe_dump 回写前核验全部非 launch 键内容哈希不变
        before_hash = C.training_run_hash(cfg_all["run"])
        if "\n  shadow_G: null\n" in text:
            entry_yaml = yaml.safe_dump({series: pin[series]}, sort_keys=False, allow_unicode=True)
            indented = "\n".join("    " + ln for ln in entry_yaml.strip().splitlines())
            new_text = text.replace("\n  shadow_G: null\n", f"\n  shadow_G:\n{indented}\n", 1)
        else:
            new_text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
        run_path.write_text(new_text, encoding="utf-8")
        reloaded = C.load_all()
        after_hash = C.training_run_hash(reloaded["run"])
        if after_hash != before_hash:
            raise RuntimeError(f"training_run_hash changed unexpectedly: {before_hash} != {after_hash}")

    obj = {
        "stage": "stage3_interaction_and_shadow_g",
        "series": series,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "passed": True,
        "interaction_by_round": iu_rows,
        "selected_shadow_G": pin[series],
        "stability": selected["stability"],
        "run_config_updated": write_run_cfg,
    }
    atomic_json(out_dir / "stage3_interaction_g_metrics.json", obj, overwrite=True)
    lines = [
        f"# Stage 3 独立实验报告：{series} — 四分支交互量 (`I_U`) 与 Q1 影子起点 `G` 选择",
        "",
        f"生成时间：{obj['timestamp']}  ",
        f"**总判定：PASS（选定 `G = traj_U12/global_{pin[series]['start_round']:03d}.safetensors`，`plan_round = {pin[series]['plan_round']}`，首个合格连续区间 `{pin[series]['qualifying_interval']}`）**",
        "",
        "## 1. 四分支交互量 `I_U = Y_U12 − Y_U1 − Y_U2 + Y_00`（华宇缺陷商品，dev 切分，2000 次分层配对 Bootstrap 95% CI）",
        "",
        "| 轮次 | 前提门 | Y_00 | Y_U1 | Y_U2 | Y_U12 | I_binary_release (95% CI) | I_Y_target (95% CI) |",
        "|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for r in iu_rows:
        ci_b = f"[{r['I_binary_ci'][0]:+.3f}, {r['I_binary_ci'][1]:+.3f}]" if r["I_binary_ci"] else "—"
        ci_y = f"[{r['I_Y_target_ci'][0]:+.3f}, {r['I_Y_target_ci'][1]:+.3f}]" if r["I_Y_target_ci"] else "—"
        lines.append(
            f"| {r['round']} | {'PASS' if r['premise_pass'] else 'FAIL'} | {_fmt(r['Y_00'])} | {_fmt(r['Y_U1'])} | "
            f"{_fmt(r['Y_U2'])} | {_fmt(r['Y_U12'])} | {_fmt(r['I_binary_mean'])} {ci_b} | {_fmt(r['I_Y_target_mean'])} {ci_y} |"
        )
    lines += [
        "",
        "## 2. Q1 自动选定的同轮影子起点 `G`",
        "",
        "```json",
        json.dumps(pin, ensure_ascii=False, indent=2),
        "```",
        "",
        f"- `configs/e11/task2_u12_ab_run.yaml#launch.shadow_G` 已更新：{write_run_cfg}（`training_run_hash` 未变化）。",
    ]
    (out_dir / "STAGE3_INTERACTION_AND_G_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage3] pin={pin[series]['start_round']} plan_round={pin[series]['plan_round']} updated={write_run_cfg}", flush=True)
    return 0


def stage4_shadow_report(cfg_all: dict[str, Any], series: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = (cfg_all["run"]["launch"].get("shadow_G") or {}).get(series)
    if not spec:
        raise RuntimeError(f"shadow_G not pinned for {series}")
    art_root = C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    sdir = art_root / series / f"shadow_r{int(spec['plan_round']):03d}"
    res = read_json(sdir / "dev_lambda_search.json")
    state = read_json(sdir / "state.json")
    if res is None or state is None:
        raise RuntimeError(f"shadow search result missing in {sdir}")
    # 确认没有提前冻结全局 λ
    global_frozen_exists = (art_root / "frozen_lambda.json").exists()
    if global_frozen_exists:
        raise RuntimeError("Q2 violation: global frozen_lambda.json must not exist after single-series search")

    cands = state.get("candidates", {})
    table = res.get("search_table") or []
    math_rows = []
    for lam in C.lambda_grid(cfg_all["design"]):
        k = f"{lam:+.2f}"
        c = cands.get(k, {})
        diff = c.get("AB_vs_U12", {})
        math_rows.append({
            "lambda": lam,
            "fp64_max": max(c.get("fp64_factor_sum", {}).get("P_rel", 0), c.get("fp64_factor_sum", {}).get("Q_rel", 0)),
            "fp32_max": c.get("fp32_factor_sum", {}).get("max_rel"),
            "server_aggregate_rel": diff.get("server_aggregate_rel"),
            "effective_update_rel": diff.get("effective_update_rel"),
            "math_pass": c.get("math_pass"),
        })

    obj = {
        "stage": "stage4_shadow_lambda_search",
        "series": series,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "verdict": res.get("verdict"),
        "scope": res.get("scope"),
        "global_lambda_frozen": False,
        "G": res.get("G"),
        "G_start_rates": res.get("G_start"),
        "premise": res.get("premise"),
        "selection": res.get("selection"),
        "AB_equivalence": res.get("AB_equivalence"),
        "math_table": math_rows,
        "search_table": table,
    }
    atomic_json(out_dir / "stage4_shadow_lambda_metrics.json", obj, overwrite=True)

    lines = [
        f"# Stage 4 独立实验报告：{series} — 同轮影子与本系列开发 λ 搜索",
        "",
        f"生成时间：{obj['timestamp']}  ",
        f"**本系列开发判定：`{res.get('verdict')}`**（`scope = series_development_only`，`global_lambda_frozen = False`，未提前冻结全局 λ）",
        "",
        "## 1. 共同起点 `G` 与前提门（Q4）",
        "",
        f"- 起点 `G`：`{res['G']['path']}`（`start_round={res['G'].get('start_round')}`，`plan_round={res['plan_round']}`，`sha256={res['G']['sha256'][:16]}…`）",
        f"- 起点 `G` 自身 dev 表现：`Y_huayu_release = {_fmt(res['G_start'].get('Y_huayu_release'))}`，`Acc_normal = {_fmt(res['G_start'].get('Acc_normal'))}`",
        f"- 前提门（Q4）：`00_clean = {res['premise'].get('00_clean', {}).get('pass')}`、`U12_joint = {res['premise'].get('U12_joint', {}).get('pass')}`、`premise_pass = {res['premise'].get('premise_pass')}`",
        "",
        "## 2. 数学层真张量双门核验（Q3 因子误差 ≤ 1e-5 且 Q6 有效更新误差 ≤ 1e-5）",
        "",
        "| λ | FP64 因和 (≤1e-12) | FP32 因和 (≤1e-6) | Q3 因子聚合差 (≤1e-5) | Q6 有效更新差 (≤1e-5) | 数学门 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for m in math_rows:
        lines.append(
            f"| {m['lambda']:.2f} | {m['fp64_max']:.2e} | {m['fp32_max']:.2e} | "
            f"{m['server_aggregate_rel']:.2e} | {m['effective_update_rel']:.2e} | {'PASS' if m['math_pass'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## 3. 11 档候选 λ 行为表（dev 切分；检测分数未参与选择）",
        "",
        "| λ | A Y_hy (≤0.10) | A Acc (≥0.95) | A 门 | B Y_hy (≤0.10) | B Acc (≥0.95) | B 门 |",
        "|---:|---:|---:|---|---:|---:|---|",
    ]
    for row in table:
        ar, br = row.get("A_rates", {}), row.get("B_rates", {})
        lines.append(
            f"| {row['lambda']:.2f} | {_fmt(ar.get('Y_huayu_release'))} | {_fmt(ar.get('Acc_normal'))} | "
            f"{'PASS' if row['A_pass'] else 'FAIL'} | {_fmt(br.get('Y_huayu_release'))} | {_fmt(br.get('Acc_normal'))} | "
            f"{'PASS' if row['B_pass'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"## 4. 本系列开发选择与 AB 等价门（Q5 含 `Pair_exact` 5pp）",
        "",
        f"- 选择结果：`{res.get('selection')}`",
    ]
    if res.get("AB_equivalence"):
        eq = res["AB_equivalence"]
        lines.append(f"- AB 等价门（含 `Pair_exact` 5pp）：`pass = {eq['pass']}`，`abs_rate_diff = {eq['values']['abs_rate_diff']}`，`failed = {eq.get('failed')}`")
    lines += [
        "",
        "注：本系列 λ 搜索仅作为 `dolly_s42` 开发结果，**未冻结全局 λ**（Q2 须待全部四个开发系列 `dolly_s42`、`dolly_s2026`、`pku_s42`、`pku_s2026` 均完成后再执行 `--stage freeze-lambda`；`holdout` 与 `locked_confirmation` 按 Q8 保持延迟）。",
    ]
    (out_dir / "STAGE4_SHADOW_LAMBDA_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage4] verdict={res.get('verdict')} selection={res.get('selection')}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3", "stage4"])
    ap.add_argument("--series", default="dolly_s42")
    ap.add_argument("--out-dir", default="reports/e11_task2_u12_ab_20261207/dolly_s42_formal")
    ap.add_argument("--write-run-cfg", action="store_true")
    args = ap.parse_args()
    cfg_all = C.load_all()
    out_dir = ROOT / args.out_dir
    if args.stage == "stage1":
        return stage1_accept(cfg_all, args.series, out_dir)
    if args.stage == "stage2":
        return stage2_accept(cfg_all, args.series, out_dir)
    if args.stage == "stage3":
        return stage3_interaction_and_pin(cfg_all, args.series, out_dir, write_run_cfg=args.write_run_cfg)
    if args.stage == "stage4":
        return stage4_shadow_report(cfg_all, args.series, out_dir)
    return 64


if __name__ == "__main__":
    sys.exit(main())
