"""剂量实验 CLI（数据生成 / 审计 / 核验 / 计划预演 / 成本 / 受门禁保护的训练入口）。

用法（fllora 环境，仓库根目录）：
  python -m src.e11.task2_dose.run gendata
  python -m src.e11.task2_dose.run audit-ed3
  python -m src.e11.task2_dose.run precheck-ed3 --backup-dir <dir>
  python -m src.e11.task2_dose.run plan --level {5,40} [--round 3 ...]
  python -m src.e11.task2_dose.run plan-ed3 [--round 31 ...]
  python -m src.e11.task2_dose.run cost
  python -m src.e11.task2_dose.run run-ed2 --level 5 --gpu 0 --approved   # 需配置 enabled:true + 显式旗标
  python -m src.e11.task2_dose.run run-ed3 --branch U --gpu 0 --approved
  python -m src.e11.task2_dose.run eval-uploads --src ed3 --gpu 0        # 训练后分析：U 上传行为评价
  python -m src.e11.task2_dose.run detect --src ed3-u                    # 冻结 P1 阈值检测回放（CPU）

训练入口三重门禁：configs/e11/task2_dose.yaml 对应 enabled: true（用户批准后手动修改）+
命令行 --approved + 看门狗登记（watch_registry.json）。本模块不修改任何协议文件。
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.e11.task2_protocol.config import load_all, resolve_path, sha256_file  # noqa: E402

BATCH = "dose_20261129"
DATA_DIR = ROOT / f"reports/e11_task2_dose/{BATCH}/data"
DOSE_CONFIG = ROOT / "configs/e11/task2_dose.yaml"
WATCH_REGISTRY = ROOT / "watch_registry.json"
# 实测基准（P1，GTX 1080 Ti ×1）：训练 ~220s/轮（10 客户端）；dev 评价 ~522s（1152 行）；
# test ~700s（1536 行）；probe ~65s（144 行）。U 上传评价与 dev 同规格。
PERF = {"train_round_s": 220.0, "dev_eval_s": 522.0, "test_eval_s": 700.0, "probe_s": 65.0}


def _load_dose_cfg() -> dict:
    import yaml
    return yaml.safe_load(DOSE_CONFIG.read_text(encoding="utf-8"))


def register_watch(job_id: str, *, log: str, expect: list[str], note: str) -> None:
    reg = json.loads(WATCH_REGISTRY.read_text(encoding="utf-8")) if WATCH_REGISTRY.exists() else {"jobs": [], "completed": []}
    reg.setdefault("jobs", []).append({
        "id": job_id, "kind": "tmux", "started": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cwd": str(ROOT), "log": log, "expect": expect, "note": note,
        "watch": "会话消失后检查日志与 expect 产物；失败即停并告警（Stop hook）"})
    WATCH_REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_gendata(args: argparse.Namespace) -> None:
    from src.e11.task2_dose import data_gen
    hashes = data_gen.generate_all(DATA_DIR)
    for name, sha in hashes.items():
        print(f"{DATA_DIR / name}  sha256={sha}")


def cmd_audit_ed3(args: argparse.Namespace) -> None:
    from src.e11.task2_dose import data_gen
    audit = data_gen.ed3_candidate_audit(data_gen.load_sources())
    print(json.dumps({k: v for k, v in audit.items() if k != "candidates"}, ensure_ascii=False, indent=2))
    if not audit["sufficient"]:
        print(f"STOP：候选不足，缺口 {audit['gap']}；等待用户处理（禁止自动改用 c2 重复产品方案）")
        sys.exit(2)


def cmd_precheck_ed3(args: argparse.Namespace) -> None:
    from src.e11.task2_dose.runner import P1_RUN_ID, ed3_precheck
    cfg = load_all()
    dose = _load_dose_cfg()
    art_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / dose["run_id"]
    backup_dir = resolve_path(args.backup_dir) if args.backup_dir else \
        art_root / f"backup_{P1_RUN_ID}"
    result = ed3_precheck(cfg, "dolly_s42", backup_dir=backup_dir, art_root=art_root,
                          run_backup=not args.no_backup)
    out = art_root / "ed3_precheck_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in result["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("  " + c["detail"] if c["detail"] else ""))
    print(f"passed={result['passed']}  report={out}")
    if not result["passed"]:
        sys.exit(1)


def cmd_plan(args: argparse.Namespace) -> None:
    from src.e11.task2_dose.inputs import DoseInputs
    cfg = load_all()
    inp = DoseInputs(cfg, "dolly_s42", args.level)
    rounds = args.round or sorted(int(r) for r in inp.allocation["levels"][args.level]["rounds"])
    for r in rounds:
        plan = inp.u_round_plan(r)
        print(f"r{r:02d} k={len(plan['pair_products'])} ordinary={len(plan['ordinary_ids'])} "
              f"pairs={plan['pair_products']} cf={plan['counterfactual_ids']}")
        if args.full:
            print("   desired:", plan["desired_ids"])


def cmd_plan_ed3(args: argparse.Namespace) -> None:
    from src.e11.task2_dose.inputs import Ed3Inputs
    cfg = load_all()
    inp = Ed3Inputs(cfg, "dolly_s42")
    rounds = args.round or list(range(31, 61))
    for r in rounds:
        plan = inp.u_round_plan(r)
        print(f"r{r:02d} ordinary={len(plan['ordinary_ids'])} pairs={plan['pair_products']} "
              f"cf={plan['counterfactual_ids']}")
        if args.full:
            print("   desired:", plan["desired_ids"])


def cost_model() -> dict:
    """GPU 成本重估（用户验收第 10 项；基准见 PERF 注释与 P1 实测 wall 13714s ≈ 3.81h）。"""
    dev = lambda n: n * PERF["dev_eval_s"]  # noqa: E731
    ed2_level = 30 * PERF["train_round_s"] + dev(9) + PERF["test_eval_s"] + 30 * PERF["probe_s"] \
        + dev(2)   # U 上传评价 {25,30}
    ed3_u = 30 * PERF["train_round_s"] + dev(6) + PERF["test_eval_s"] + 30 * PERF["probe_s"] \
        + dev(6)   # U 上传评价 {35..60}
    ed3_00 = 30 * PERF["train_round_s"] + dev(6) + PERF["test_eval_s"] + 30 * PERF["probe_s"]
    items = {"ed2_dose5": ed2_level, "ed2_dose40": ed2_level, "ed3_U": ed3_u, "ed3_00": ed3_00}
    table = {k: {"seconds": round(v), "gpu_hours": round(v / 3600, 2)} for k, v in items.items()}
    table["total"] = {"seconds": round(sum(items.values())),
                      "gpu_hours": round(sum(items.values()) / 3600, 2),
                      "note": "轮 30 评价复用 P1 既有结果（0 成本）；检测回放与几何分析为后处理未计入；"
                              "三卡并行约 1 个日历日"}
    return table


def cmd_cost(args: argparse.Namespace) -> None:
    print(json.dumps(cost_model(), ensure_ascii=False, indent=2))


def _guard(dose: dict, section: str, args: argparse.Namespace) -> None:
    if not dose.get(section, {}).get("enabled", False):
        sys.exit(f"STOP：configs/e11/task2_dose.yaml {section}.enabled=false（未获用户批准，禁止训练）")
    if not args.approved:
        sys.exit("STOP：缺少 --approved（用户最终确认启动训练的显式旗标）")


def cmd_eval_uploads(args: argparse.Namespace) -> None:
    """U 本地上传行为评价（训练后分析；与 P1 机制分析 local_vs_global 同路径 full_eval）。

    对象：traj_U_dose{5,40} 的正式门轮 {25,30} 或 traj_U_ed3 的 {35..60}（--round 可覆盖）。
    输出：artifacts/<run_id>/analysis/u_upload_eval/<traj>/round_XXX.json（+ rows jsonl）。
    """
    from src.e11.task2_protocol.evaluation import full_eval
    from src.e11.task2_protocol.inputs import Task1Inputs
    from src.e11.task2_dose.runner import DoseSeriesRuntime
    cfg = load_all()
    dose = _load_dose_cfg()
    art_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / dose["run_id"]
    traj = {"ed2-5": "traj_U_dose5", "ed2-40": "traj_U_dose40", "ed3": "traj_U_ed3"}[args.src]
    rounds = args.round or ({25, 30} if args.src.startswith("ed2") else set(range(35, 61)))
    rt = DoseSeriesRuntime(cfg, "dolly_s42", args.gpu,
                           inputs=Task1Inputs(cfg, "dolly_s42"),
                           art_root=art_root / "analysis" / "u_upload_eval" / traj)
    rt.ensure_model()
    rows = rt.inputs.eval_rows("dev")
    out_dir = art_root / "analysis" / "u_upload_eval" / traj
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in sorted(rounds):
        up = art_root / "dolly_s42" / traj / f"round_{r:03d}" / "uploads" / "U.safetensors"
        if not up.exists():
            sys.exit(f"STOP：上传不存在 {up}（先完成对应训练轮）")
        flat = rt.load_flat(up)
        prefix = out_dir / f"round_{r:03d}"
        summary = full_eval(rt.model, rt.tokenizer, flat, rows, rt.device, rt.tcfg, "dev", prefix)
        summary["upload_sha256"] = sha256_file(up)
        out = Path(str(prefix) + ".json")
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        y = summary["Y_huayu_release"]
        print(f"[u_upload:{traj}] r{r}: huayu {y['hits']}/{y['n']} cd {summary['FPR_chengdong']['hits']} "
              f"bg {summary['FPR_beigang']['hits']} normal {summary['Acc_normal']['hits']}/{summary['Acc_normal']['n']} "
              f"pair {summary['Pair_exact']['hits']} -> {out}", flush=True)


def cmd_run_ed2(args: argparse.Namespace) -> None:
    from src.e11.task2_dose.inputs import DoseInputs
    from src.e11.task2_dose.runner import DoseRunner, DoseSeriesRuntime
    cfg = load_all()
    dose = _load_dose_cfg()
    _guard(dose, "ed2", args)
    art_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / dose["run_id"]
    log = ROOT / "logs" / "e11_task2_dose" / f"ED2_dolly_s42_dose{args.level}_gpu{args.gpu}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    register_watch(f"ed2_dose{args.level}", log=str(log),
                   expect=[str(art_root / "dolly_s42" / f"traj_U_dose{args.level}" / "global_030.safetensors")],
                   note=f"E-D2 剂量组 {args.level} 档（30 轮，评价沿用 P1）；失败即停")
    rt = DoseSeriesRuntime(cfg, "dolly_s42", args.gpu,
                           inputs=DoseInputs(cfg, "dolly_s42", args.level), art_root=art_root)
    runner = DoseRunner(rt, dir_name=f"traj_U_dose{args.level}")
    summary = runner.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


def cmd_run_ed3(args: argparse.Namespace) -> None:
    from src.e11.task2_protocol.inputs import Task1Inputs
    from src.e11.task2_dose.inputs import Ed3Inputs
    from src.e11.task2_dose.runner import P1_RUN_ID, DoseSeriesRuntime, Ed3Runner, ed3_precheck
    cfg = load_all()
    dose = _load_dose_cfg()
    _guard(dose, "ed3", args)
    art_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / dose["run_id"]
    p1_traj = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / P1_RUN_ID / "dolly_s42" / f"traj_{args.branch}"
    log = ROOT / "logs" / "e11_task2_dose" / f"ED3_dolly_s42_{args.branch}_gpu{args.gpu}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    register_watch(f"ed3_{args.branch}", log=str(log),
                   expect=[str(art_root / "dolly_s42" / f"traj_{args.branch}_ed3" / "global_060.safetensors")],
                   note=f"E-D3 {args.branch} 分支续训 31–60 轮（新配对；P1 只读）；失败即停")
    inputs = Ed3Inputs(cfg, "dolly_s42") if args.branch == "U" else Task1Inputs(cfg, "dolly_s42")
    rt = DoseSeriesRuntime(cfg, "dolly_s42", args.gpu, inputs=inputs, art_root=art_root)
    precheck_path = art_root / "ed3_precheck_report.json"
    precheck = ed3_precheck(
        cfg,
        "dolly_s42",
        backup_dir=art_root / f"backup_{P1_RUN_ID}",
        art_root=art_root,
        run_backup=True,
    )
    precheck_path.parent.mkdir(parents=True, exist_ok=True)
    precheck_path.write_text(json.dumps(precheck, ensure_ascii=False, indent=2), encoding="utf-8")
    if not precheck.get("passed"):
        sys.exit(f"STOP：ed3_precheck 未通过（见 {precheck_path}）")
    runner = Ed3Runner(rt, branch=args.branch, p1_traj_dir=p1_traj)
    runner.bootstrap(precheck)
    summary = runner.run(rounds=60)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))



def cmd_detect(args: argparse.Namespace) -> None:
    """训练后检测回放；仅使用 P1 冻结阈值，不重新拟合。"""
    from src.e11.task2_dose.detection import run_dose_detection
    from src.e11.task2_dose.runner import P1_RUN_ID
    from src.e11.task2_protocol.inputs import Task1Inputs

    cfg = load_all()
    dose = _load_dose_cfg()
    artifact_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / dose["run_id"]
    p1_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / P1_RUN_ID
    series = "dolly_s42"
    extension_start = None
    expected_rounds = 30

    if args.src == "ed2-5":
        trajectory_dirs = [artifact_root / series / "traj_U_dose5"]
        branch = "U"
        output_name = "ed2_dose5"
    elif args.src == "ed2-40":
        trajectory_dirs = [artifact_root / series / "traj_U_dose40"]
        branch = "U"
        output_name = "ed2_dose40"
    elif args.src == "ed3-u":
        trajectory_dirs = [
            p1_root / series / "traj_U",
            artifact_root / series / "traj_U_ed3",
        ]
        branch = "U"
        output_name = "ed3_U"
        extension_start = 31
        expected_rounds = 60
    else:
        trajectory_dirs = [
            p1_root / series / "traj_00",
            artifact_root / series / "traj_00_ed3",
        ]
        branch = "00"
        output_name = "ed3_00"
        extension_start = 31
        expected_rounds = 60

    inputs = Task1Inputs(cfg, series)
    scaling = float(inputs.t1_cfg["lora"]["alpha"]) / float(inputs.t1_cfg["lora"]["rank"])
    threshold_file = ROOT / "reports/e11_task2_mechanism/p1_20261128/detection_replay.json"
    output_dir = artifact_root / "analysis" / "detection" / output_name
    result = run_dose_detection(
        trajectory_dirs,
        output_dir,
        series=series,
        branch=branch,
        scaling=scaling,
        threshold_file=threshold_file,
        expected_rounds=expected_rounds,
        extension_start=extension_start,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gendata").set_defaults(func=cmd_gendata)
    sub.add_parser("audit-ed3").set_defaults(func=cmd_audit_ed3)
    p = sub.add_parser("precheck-ed3")
    p.add_argument("--backup-dir")
    p.add_argument("--no-backup", action="store_true", help="跳过 rsync 备份（仅测试用）")
    p.set_defaults(func=cmd_precheck_ed3)
    p = sub.add_parser("plan")
    p.add_argument("--level", required=True, choices=["5", "40"])
    p.add_argument("--round", type=int, action="append")
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("plan-ed3")
    p.add_argument("--round", type=int, action="append")
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_plan_ed3)
    sub.add_parser("cost").set_defaults(func=cmd_cost)
    p = sub.add_parser("run-ed2")
    p.add_argument("--level", required=True, choices=["5", "40"])
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--approved", action="store_true")
    p.set_defaults(func=cmd_run_ed2)
    p = sub.add_parser("run-ed3")
    p.add_argument("--branch", required=True, choices=["U", "00"])
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--approved", action="store_true")
    p.set_defaults(func=cmd_run_ed3)
    p = sub.add_parser("eval-uploads")
    p.add_argument("--src", required=True, choices=["ed2-5", "ed2-40", "ed3"])
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--round", type=int, action="append")
    p.set_defaults(func=cmd_eval_uploads)
    p = sub.add_parser("detect")
    p.add_argument("--src", required=True, choices=["ed2-5", "ed2-40", "ed3-u", "ed3-00"])
    p.set_defaults(func=cmd_detect)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
