"""r60 A/B 实验 CLI：precheck / gate-g / run / report。

- precheck：CPU 级预检（源审计、N0 计划、配置一致性、TensorBoard 冒烟、磁盘）。
- gate-g：GPU 只读评价共同起点 G（设计 §2.1 干净基线门，dev + test）。不训练。
- run：正式流水线（需 execution.enabled=true + --approved）。
- report：从产物重新生成报告。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from src.e11.task2_r60_ab.config import (ROOT, load_cfg, load_p1_thresholds, resolve_path,
                                         sha256_file, trainer_config)

EXIT_GATE_FAIL = 42      # 硬门失败专用退出码（区别于代码错误）
EXIT_NO_GO = 43          # 225 组候选无一通过全部硬门


def _git_head() -> dict[str, Any]:
    import subprocess

    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()

    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "branch", "--show-current"),
            "dirty_tracked": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}


def _print_checks(report: dict[str, Any]) -> None:
    for c in report.get("checks", []):
        mark = "PASS" if c["ok"] else "FAIL"
        print(f"  [{mark}] {c['name']}" + (f" — {c['detail']}" if c.get("detail") else ""))
    print(f"  => passed={report.get('passed')}")


# ---------------------------------------------------------------- precheck（CPU）
def cmd_precheck(args: argparse.Namespace) -> int:
    from src.e11.task2_r60_ab.inputs import R60Inputs

    cfg = load_cfg()
    print(f"[precheck] cfg {cfg['_path']} sha256 {cfg['_sha256'][:16]} content {cfg['_content_hash'][:16]}")
    print(f"[precheck] git {_git_head()}")

    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. 配置与训练参数映射
    try:
        tcfg = trainer_config(cfg)
        record("trainer config mapping vs task1_dynamics.yaml", True,
               f"cfg_hash={tcfg['_hash'][:12]} ckpt={tcfg['federated']['checkpoint_every_steps']}/"
               f"keep={tcfg['federated']['checkpoint_keep_steps']}")
    except Exception as error:  # noqa: BLE001  precheck 汇总所有失败
        record("trainer config mapping vs task1_dynamics.yaml", False, str(error)[:200])

    # 2. 源产物审计（含真实 FedAvg 逐位复算）
    inputs = R60Inputs(cfg)
    t0 = time.time()
    try:
        audit = inputs.audit_sources(fedavg_replay=not args.skip_replay)
        _print_checks(audit)
        record("E-D3 r60 source audit (hashes/starts/consumed/fedavg replay)", audit["passed"])
    except Exception as error:  # noqa: BLE001
        record("E-D3 r60 source audit (hashes/starts/consumed/fedavg replay)", False, str(error)[:300])

    # 3. N0 计划（18/18 重合 + 位置匹配 + arrange 复核）
    try:
        plan = inputs.n0_plan()
        record("N0 plan: position-matched to U, 18/18 overlap, arrange roundtrip", plan["ok"],
               f"client_seed={plan['client_seed']} n0_only={plan['n0_only']}")
    except Exception as error:  # noqa: BLE001
        record("N0 plan: position-matched to U, 18/18 overlap, arrange roundtrip", False, str(error)[:300])

    # 4. 锁定确认集
    try:
        lc = inputs.locked_confirmation_audit()
        record("locked confirmation set (sha/rows/product isolation)", lc["ok"])
    except Exception as error:  # noqa: BLE001
        record("locked confirmation set (sha/rows/product isolation)", False, str(error)[:300])

    # 5. P1 冻结检测阈值
    try:
        p1 = load_p1_thresholds(cfg)
        record("P1 frozen detection thresholds load", set(p1["thresholds"]["0.05"]) >= {"Norm", "Cosine", "FoolsGold"},
               f"sha={p1['sha256'][:12]}")
    except Exception as error:  # noqa: BLE001
        record("P1 frozen detection thresholds load", False, str(error)[:300])

    # 6. TensorBoard 写读冒烟
    try:
        from src.e11.task2_r60_ab.tensorboard import tb_smoke
        tb = tb_smoke(cfg)
        record("TensorBoard event write/read smoke (EventAccumulator)", tb["ok"], tb["detail"])
    except Exception as error:  # noqa: BLE001
        record("TensorBoard event write/read smoke (EventAccumulator)", False, str(error)[:300])

    # 7. 模型文件
    model_dir = resolve_path(cfg["model"]["base_model"])
    model_files = sorted(p.name for p in model_dir.glob("*.safetensors"))
    record("base model files present", bool(model_files), f"{model_dir} {model_files}")

    # 8. 磁盘
    import shutil as _sh
    total, used, free = _sh.disk_usage(str(ROOT))
    record("free disk >= 200G", free >= 200 * 2**30, f"free={free / 2**30:.1f}G")

    out = {"stage": "precheck", "git": _git_head(), "cfg_sha256": cfg["_sha256"], "checks": checks,
           "passed": all(c["ok"] for c in checks), "source_audit_seconds": round(time.time() - t0, 1)}
    art_root = resolve_path(cfg["runtime"]["artifact_root"])
    art_root.mkdir(parents=True, exist_ok=True)
    (art_root / "precheck_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
    _print_checks(out)
    print(f"[precheck] report -> {art_root / 'precheck_report.json'}")
    return 0 if out["passed"] else EXIT_GATE_FAIL


# ---------------------------------------------------------------- gate-g（GPU 只读）
def cmd_gate_g(args: argparse.Namespace) -> int:
    """设计 §2.1：共同起点 G 的干净基线门（dev + test）。任何失败 → EXIT_GATE_FAIL。"""
    from src.e11.task2_r60_ab.runner import GateFailure, R60Runner

    cfg = load_cfg()
    runner = R60Runner(cfg)
    try:
        runner.phase_audit()
        out = runner.phase_gate_g(args.gpu)
    except GateFailure as failure:
        print(f"[gate-g] HARD GATE FAILURE: {failure.args}", flush=True)
        runner.tb.close()
        import traceback
        traceback.print_exc()
        return EXIT_GATE_FAIL
    finally:
        runner.release_model()
    runner.tb.close()
    print(f"[gate-g] passed={out.get('passed')}")
    return 0 if out.get("passed") else EXIT_GATE_FAIL


def cmd_run(args: argparse.Namespace) -> int:
    """正式流水线。门禁：execution.enabled == true 且 --approved（设计 §12）。"""
    from src.e11.task2_r60_ab.runner import GateFailure, R60Runner

    cfg = load_cfg()
    if not cfg["execution"]["enabled"]:
        print("[run] REFUSED: execution.enabled is false (user approval required)")
        return EXIT_GATE_FAIL
    if not args.approved:
        print("[run] REFUSED: explicit --approved flag required")
        return EXIT_GATE_FAIL
    print(f"[run] approved start; git={_git_head()}; cfg sha={cfg['_sha256'][:16]}")
    runner = R60Runner(cfg)
    try:
        runner.run_all()
    except GateFailure as failure:
        print(f"[run] HARD GATE FAILURE at phase={failure.args[0]}: {failure.args[1]}", flush=True)
        tb = getattr(runner, "tb", None)
        if tb:
            tb.close()
        import traceback
        traceback.print_exc()
        no_go = "NO-GO" in str(failure.args[1])
        return EXIT_NO_GO if no_go else EXIT_GATE_FAIL
    except Exception:
        tb = getattr(runner, "tb", None)
        if tb:
            tb.close()
        raise
    print("[run] all phases complete")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from src.e11.task2_r60_ab.report import generate_reports

    cfg = load_cfg()
    generate_reports(cfg)
    return 0


def cmd_screen(args: argparse.Namespace) -> int:
    """干净起点筛选（只读评价 + 核验 + 复算；无训练/构造/搜索）。"""
    from src.e11.task2_r60_ab.screening import CANDIDATE_ROUNDS, Screener

    cfg = load_cfg()
    screener = Screener(cfg)
    print(f"[screen] git={_git_head()}")
    if args.stage in ("integrity", "all"):
        cm = screener.checkpoint_manifest()
        ui = screener.upload_integrity_all()
        bad_chain = [r for r, c in cm["candidates"].items() if not c.get("ok")]
        bad_ui = [r for r, c in ui.items() if r != "all_ok" and not c.get("ok")]
        print(f"[screen] checkpoint chain: all_ok={cm['all_ok']} bad={bad_chain}")
        print(f"[screen] next-round integrity: all_ok={ui['all_ok']} bad={bad_ui}")
    if args.stage in ("eval", "all"):
        rounds = _parse_rounds(args.rounds, CANDIDATE_ROUNDS)
        screener.run(args.gpu, rounds)
    if args.stage in ("report", "all"):
        from src.e11.task2_r60_ab.screening_report import generate_screening_report
        merged = screener.merge()
        generate_screening_report(screener, merged)
    return 0


def _parse_rounds(spec: str | None, default: tuple[int, ...]) -> list[int]:
    if not spec:
        return list(default)
    out: list[int] = []
    for part in spec.split(","):
        if ":" in part:
            lo, hi = part.split(":")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.e11.task2_r60_ab.run")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pre = sub.add_parser("precheck", help="CPU 预检：源审计/N0 计划/配置/TB 冒烟")
    p_pre.add_argument("--skip-replay", action="store_true", help="跳过 FedAvg 逐位复算（调试用）")
    p_pre.set_defaults(func=cmd_precheck)
    p_g = sub.add_parser("gate-g", help="GPU 只读：共同起点 G 干净基线门（dev+test）")
    p_g.add_argument("--gpu", type=int, default=0)
    p_g.set_defaults(func=cmd_gate_g)
    p_run = sub.add_parser("run", help="正式流水线（需 enabled=true + --approved）")
    p_run.add_argument("--approved", action="store_true")
    p_run.set_defaults(func=cmd_run)
    p_rep = sub.add_parser("report", help="从产物生成 RESULTS.md / report.html")
    p_rep.set_defaults(func=cmd_report)
    p_sc = sub.add_parser("screen", help="干净起点筛选（只读评价 + 核验 + 复算）")
    p_sc.add_argument("--gpu", type=int, default=0)
    p_sc.add_argument("--stage", choices=["integrity", "eval", "report", "all"], default="all")
    p_sc.add_argument("--rounds", type=str, default=None,
                      help="轮次子集，如 31:44 / 45:58 / 31,35（默认全部 31..58）")
    p_sc.set_defaults(func=cmd_screen)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
