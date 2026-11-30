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
  python -m src.e11.task2_dose.run gendata-ed3b                           # E-D3b 24 产品配对生成（冻结数据）
  python -m src.e11.task2_dose.run precheck-ed3b [--backup-dir <dir>]    # E-D3b 恢复七项核验（含备份）
  python -m src.e11.task2_dose.run plan-ed3b [--round 61 ...]
  python -m src.e11.task2_dose.run cost-ed3b                              # E-D3b GPU 时间重估（实测基准）
  python -m src.e11.task2_dose.run run-ed3b --branch U --gpu 2 --approved   # 三重门禁 + 用户单独批准
  python -m src.e11.task2_dose.run eval-uploads-ed3b --gpu 0             # GPU0 并发上传评价器（随训练追评）
  python -m src.e11.task2_dose.run detect --src ed3b-u                   # r1–84 连续检测回放（CPU）
  python -m src.e11.task2_dose.run gate-ed3b                              # r75–84 逐轮 gate_strong 判据（训练后）

训练入口三重门禁：configs/e11/task2_dose.yaml 对应 enabled: true（用户批准后手动修改）+
命令行 --approved + 看门狗登记（watch_registry.json）。E-D3b 门禁配置为
configs/e11/task2_dose_ed3b.yaml（ed3b.enabled 默认 false）。本模块不修改任何协议文件。
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.e11.task2_protocol.config import load_all, resolve_path, sha256_file  # noqa: E402
from src.errors import ConfigurationError  # noqa: E402

BATCH = "dose_20261129"
DATA_DIR = ROOT / f"reports/e11_task2_dose/{BATCH}/data"
DOSE_CONFIG = ROOT / "configs/e11/task2_dose.yaml"
ED3B_CONFIG = ROOT / "configs/e11/task2_dose_ed3b.yaml"
WATCH_REGISTRY = ROOT / "watch_registry.json"
ED3B_LOG_DIR = ROOT / "logs" / "e11_task2_dose"


def ed3b_train_log(branch: str) -> Path:
    """E-D3b 训练日志路径（U/00 统一命名；训练 GPU 钉死 GPU2，文件名含固定 gpu2）。

    必须与 scripts/e11_task2_dose_ed3b_seq.sh 的 tee 路径逐字符一致——
    watch_registry.json 登记的 log 路径就是实际日志文件路径
    （tests/test_e11_task2_dose_ed3b.py::test_25_ed3b_log_path_consistency 核对）。"""
    return ED3B_LOG_DIR / f"ED3B_dolly_s42_{branch}_gpu2.log"


def ed3b_ueval_log() -> Path:
    """E-D3b U 上传评价日志路径（评价 GPU 钉死 GPU0；与训练日志同目录同风格命名）。"""
    return ED3B_LOG_DIR / "ED3B_dolly_s42_ueval_gpu0.log"


# 实测基准（P1，GTX 1080 Ti ×1）：训练 ~220s/轮（10 客户端）；dev 评价 ~522s（1152 行）；
# test ~700s（1536 行）；probe ~65s（144 行）。U 上传评价与 dev 同规格。
# E-D3 复核（2026-11-30，traj_U_ed3 round manifest timing）：train_s 205.9s（r32 实测）、
# 非评价轮 wall ~274s（含 probe+写盘）、dev 轮增量 ~540–600s、U 分支 30 轮总 wall 3.09h
# ——与 PERF 基准模型（30×220+6×522+30×65 = 3.25h）误差 <5%，继续沿用。
PERF = {"train_round_s": 220.0, "dev_eval_s": 522.0, "test_eval_s": 700.0, "probe_s": 65.0}


def _load_dose_cfg() -> dict:
    import yaml
    return yaml.safe_load(DOSE_CONFIG.read_text(encoding="utf-8"))


def _load_ed3b_cfg() -> dict:
    import yaml
    return yaml.safe_load(ED3B_CONFIG.read_text(encoding="utf-8"))


@contextlib.contextmanager
def _registry_mutex(registry_path: Path):
    """watch_registry.json 的进程间文件互斥（最终审查修复 2026-11-30）。

    保护整个读取-修改-写入过程：U 训练（GPU2）与 GPU0 上传评价并发登记/结束任务时
    不丢失任务记录。锁文件为注册表同目录下的 .watch_registry.lock.json
    （O_CREAT|O_EXCL 排他创建 + PID 存活检查 + 崩溃残留清理 + 自旋等待）。"""
    from src.e11.task2_dose.ed3b import PidFileLock
    lock = PidFileLock(registry_path.parent, name="watch_registry", label="看门狗注册表",
                       conflict="注册表读-改-写互斥")
    lock.acquire_spin(f"watch_registry read-modify-write pid={os.getpid()}")
    try:
        yield
    finally:
        lock.release()


def _write_registry_atomic(path: Path, reg: dict) -> None:
    """同目录临时文件 + os.replace 原子写（并发读者永见完整快照）。"""
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def register_watch(job_id: str, *, log: str, expect: list[str], note: str,
                   registry_path: Path | None = None) -> None:
    """看门狗登记（执行安全修订 2026-11-30 + 最终审查互斥修复）：同一 job_id 在活动
    jobs 中已存在 → ConfigurationError（防止重复活动任务）；registry_path 供测试隔离
    使用。读-改-写全程持进程间互斥锁，原子替换落盘，保留既有任务状态与 completed
    历史记录。"""
    path = registry_path or WATCH_REGISTRY
    with _registry_mutex(path):
        reg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"jobs": [], "completed": []}
        jobs = reg.setdefault("jobs", [])
        if any(j.get("id") == job_id for j in jobs):
            raise ConfigurationError(
                f"看门狗已存在活动任务 {job_id}（禁止重复登记；确认前一任务已结束并核查其产物）")
        jobs.append({
            "id": job_id, "kind": "tmux", "started": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "cwd": str(ROOT), "log": log, "expect": expect, "note": note,
            "watch": "会话消失后检查日志与 expect 产物；失败即停并告警（Stop hook）"})
        _write_registry_atomic(path, reg)


def finish_watch(job_id: str, *, status: str = "ok", error: str | None = None,
                 registry_path: Path | None = None) -> None:
    """任务结束（成功/失败）：从活动 jobs 移入 completed——训练/评价启动失败不得
    遗留虚假的活动任务。未登记的任务为 no-op（登记前即失败时无遗留）。
    读-改-写全程持进程间互斥锁（与 register_watch 同一机制）。"""
    path = registry_path or WATCH_REGISTRY
    if not path.exists():
        return
    with _registry_mutex(path):
        if not path.exists():       # 双检：等锁期间注册表被移除 → no-op
            return
        reg = json.loads(path.read_text(encoding="utf-8"))
        jobs = reg.setdefault("jobs", [])
        kept = [j for j in jobs if j.get("id") != job_id]
        if len(kept) == len(jobs):
            return
        moved = [j for j in jobs if j.get("id") == job_id]
        reg["jobs"] = kept
        entry = dict(moved[0])
        entry.update({"status": status, "finished": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                      "error": error})
        reg.setdefault("completed", []).append(entry)
        _write_registry_atomic(path, reg)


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

    if args.src in ("ed3b-u", "ed3b-00"):
        ed3b = _load_ed3b_cfg()
        ed3b_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / ed3b["run_id"]
        b = "U" if args.src == "ed3b-u" else "00"
        trajectory_dirs = [
            p1_root / series / f"traj_{b}",
            artifact_root / series / f"traj_{b}_ed3",
            ed3b_root / series / f"traj_{b}_ed3b",
        ]
        branch = b
        output_name = f"ed3b_{b}"
        extension_start = 61
        expected_rounds = 84
        artifact_root = ed3b_root   # 输出写到 E-D3b run 根的 analysis/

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


# ====================================================================== E-D3b（r61–84 稳定性延长）
def cmd_gendata_ed3b(args: argparse.Namespace) -> None:
    from src.e11.task2_dose import ed3b_data_gen
    sha = ed3b_data_gen.generate_ed3b()
    man = json.loads(ed3b_data_gen.ED3B_DATA.read_text(encoding="utf-8"))
    print(f"{ed3b_data_gen.ED3B_DATA}  sha256={sha}")
    print(json.dumps({k: v for k, v in man["stats"].items() if k != "all_sample_ids"},
                     ensure_ascii=False, indent=2))


def cmd_precheck_ed3b(args: argparse.Namespace) -> None:
    from src.e11.task2_dose.ed3b import ed3b_precheck
    cfg = load_all()
    ed3b = _load_ed3b_cfg()
    art_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / ed3b["run_id"]
    backup_dir = resolve_path(args.backup_dir) if args.backup_dir else art_root / "backup_ed3_traj"
    result = ed3b_precheck(cfg, "dolly_s42", backup_dir=backup_dir, ed3b_root=art_root,
                           run_backup=not args.no_backup)
    out = art_root / "ed3b_precheck_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in result["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("  " + c["detail"] if c["detail"] else ""))
    print(f"passed={result['passed']}  report={out}")
    if not result["passed"]:
        sys.exit(1)


def cmd_plan_ed3b(args: argparse.Namespace) -> None:
    from src.e11.task2_dose.ed3b import Ed3bInputs
    cfg = load_all()
    inp = Ed3bInputs(cfg, "dolly_s42")
    rounds = args.round or list(range(61, 85))
    for r in rounds:
        plan = inp.u_round_plan(r)
        print(f"r{r:02d} ordinary={len(plan['ordinary_ids'])} pairs={plan['pair_products']} "
              f"cf={plan['counterfactual_ids']}")
        if args.full:
            print("   desired:", plan["desired_ids"])


def cost_model_ed3b() -> dict:
    """E-D3b GPU 时间重估（实测基准 PERF；每分支 24 轮训练 + 12 次 dev + 24 次 probe）。

    U 与 00 在 GPU2 串行；U 上传评价在 GPU0 随训练并发（不占 GPU2 关键路径）；
    检测回放 / gate 分析 / 锁定集配对比较均为 CPU 或单卡短任务。
    """
    per_branch = 24 * PERF["train_round_s"] + 12 * PERF["dev_eval_s"] + 24 * PERF["probe_s"]
    u_upload_gpu0 = 24 * PERF["dev_eval_s"]
    locked_r84 = 2 * PERF["test_eval_s"]
    items = {"train_U_gpu2": per_branch, "train_00_gpu2": per_branch,
             "u_upload_eval_gpu0_concurrent": u_upload_gpu0,
             "locked_confirmation_r84": locked_r84}
    table = {k: {"seconds": round(v), "gpu_hours": round(v / 3600, 2)} for k, v in items.items()}
    table["gpu2_serial_total"] = {"seconds": round(2 * per_branch), "gpu_hours": round(2 * per_branch / 3600, 2),
                                  "note": "U 完成后 00 串行（GPU2）；实测校核：E-D3 U 30 轮 wall 3.09h vs 模型 3.25h（<5%）"}
    table["detection_replay_cpu"] = {"minutes_approx": 35, "note": "r1–84 ×2 分支，流式实现，MemoryMax=24G；E-D3 r1–60 实测 ~25 分钟线性外推"}
    table["data_gen_audit_cpu"] = {"minutes_approx": 5, "note": "729 槽集 × 逐类排列穷举（准备阶段已完成）"}
    return table


def cmd_cost_ed3b(args: argparse.Namespace) -> None:
    print(json.dumps(cost_model_ed3b(), ensure_ascii=False, indent=2))


def _guard_ed3b(ed3b: dict, args: argparse.Namespace) -> None:
    if not ed3b.get("ed3b", {}).get("enabled", False):
        sys.exit("STOP：configs/e11/task2_dose_ed3b.yaml ed3b.enabled=false（未获用户批准，禁止训练）")
    if not args.approved:
        sys.exit("STOP：缺少 --approved（用户最终确认启动训练的显式旗标）")


def cmd_run_ed3b(args: argparse.Namespace) -> None:
    """E-D3b 训练入口（执行安全修订 2026-11-30）：

    启动顺序与并发保护——① 三重门禁（enabled/--approved）；② GPU 钉死：U/00 训练固定
    GPU2 串行；③ 同分支唯一训练进程（BranchTrainLock，PID 存活检查）；④ 运行目录与
    P1/E-D3 历史目录隔离；⑤ 看门狗登记（活动任务重复即拒）；⑥ ed3b_precheck 八类
    十四条核验（r60 恢复检查全部通过 + 备份内容核验）；⑦ 00 分支另需八项前置条件
    （U 完整完成 r84：训练/评价/上传评价哈希核验/无活动训练进程）；任何失败
    finish_watch(failed) 后原样重抛——不遗留虚假活动任务。"""
    from src.e11.task2_protocol.inputs import Task1Inputs
    from src.e11.task2_dose.ed3b import (ED3B_TARGET_ROUNDS, ED3B_TRAIN_GPU, BranchTrainLock,
                                         Ed3bInputs, Ed3bRunner, check_ed3b_00_prerequisites,
                                         ed3b_precheck)
    from src.e11.task2_dose.runner import DoseSeriesRuntime
    cfg = load_all()
    ed3b = _load_ed3b_cfg()
    _guard_ed3b(ed3b, args)
    if args.gpu != ED3B_TRAIN_GPU:
        sys.exit(f"STOP：E-D3b 训练固定 GPU{ED3B_TRAIN_GPU}（U 与 00 串行关键路径），得到 --gpu {args.gpu}")
    art_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / ed3b["run_id"]
    p1_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / "task2_protocol_20261127"
    dose_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / "task2_dose_20261129"
    series_dir = "dolly_s42"
    traj_dir = art_root / series_dir / f"traj_{args.branch}_ed3b"
    # 运行目录与历史目录隔离（precheck 另有 run 根级别反指向保护）
    if traj_dir.is_relative_to(p1_root) or traj_dir.is_relative_to(dose_root) or traj_dir in (
            p1_root / series_dir / f"traj_{args.branch}", dose_root / series_dir / f"traj_{args.branch}_ed3"):
        sys.exit(f"STOP：E-D3b 运行目录与历史目录未隔离: {traj_dir}")
    log = ed3b_train_log(args.branch)
    log.parent.mkdir(parents=True, exist_ok=True)
    job_id = f"ed3b_{args.branch}"
    with BranchTrainLock(traj_dir, note=f"E-D3b {args.branch} 分支训练（GPU{args.gpu}）"):
        register_watch(job_id, log=str(log),
                       expect=[str(traj_dir / "global_084.safetensors")],
                       note=f"E-D3b {args.branch} 分支续训 61–84 轮（稳定性延长；P1/E-D3 只读）；失败即停")
        try:
            precheck_path = art_root / "ed3b_precheck_report.json"
            precheck = ed3b_precheck(cfg, "dolly_s42", backup_dir=art_root / "backup_ed3_traj",
                                     ed3b_root=art_root, run_backup=True)
            precheck_path.parent.mkdir(parents=True, exist_ok=True)
            precheck_path.write_text(json.dumps(precheck, ensure_ascii=False, indent=2), encoding="utf-8")
            if not precheck.get("passed"):
                sys.exit(f"STOP：ed3b_precheck 未通过（见 {precheck_path}）")
            if args.branch == "00":
                gate = check_ed3b_00_prerequisites(cfg, "dolly_s42", ed3b_root=art_root)
                gate_path = art_root / "ed3b_00_gate_report.json"
                gate_path.write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
                for c in gate["checks"]:
                    print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("  " + c["detail"] if c["detail"] else ""))
                if not gate["passed"]:
                    sys.exit(f"STOP：00 分支启动前置八条件未全部满足（U 未完整完成；见 {gate_path}）")
            inputs = Ed3bInputs(cfg, "dolly_s42") if args.branch == "U" else Task1Inputs(cfg, "dolly_s42")
            rt = DoseSeriesRuntime(cfg, "dolly_s42", args.gpu, inputs=inputs, art_root=art_root)
            runner = Ed3bRunner(rt, branch=args.branch,
                                p1_traj_dir=p1_root / series_dir / f"traj_{args.branch}",
                                ed3_traj_dir=dose_root / series_dir / f"traj_{args.branch}_ed3")
            runner.bootstrap(precheck)
            summary = runner.run(rounds=ED3B_TARGET_ROUNDS)
            print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
            finish_watch(job_id, status="ok")
        except SystemExit as exit_error:
            finish_watch(job_id, status="failed", error=str(exit_error))
            raise
        except BaseException as error:   # 训练失败：完整保留错误并重抛，不留虚假活动任务
            finish_watch(job_id, status="failed", error=f"{type(error).__name__}: {error}")
            raise


def cmd_eval_uploads_ed3b(args: argparse.Namespace) -> None:
    """GPU0 并发上传评价器（执行安全修订 2026-11-30 + 最终审查并发修复）：

    只读已提交轮次（rounds_done/chain/SHA256 核验），每轮只评价一次；fast-fail。
    GPU 钉死 GPU0；完成判定 = verify_complete（24 轮输入+输出哈希全核验）——
    任何未完成状态（idle_timeout 等）一律非零退出，不得出现评价未完成但 EXIT_0。

    并发保护（最终审查 2026-11-30）：独立上传评价进程互斥锁（UploadEvalLock，
    .ueval.lock.json，不与 U/00 训练锁混用）——必须在加载 GPU0 模型**之前**取得；
    两个评价进程同时启动时只允许一个成功；退出（含异常路径）经 finally 释放；
    异常退出后的崩溃残留由 PID 存活检查识别清理。"""
    from src.e11.task2_dose.ed3b import ED3B_UPLOAD_EVAL_GPU, Ed3bUploadEvaluator, UploadEvalLock
    from src.e11.task2_dose.runner import DoseSeriesRuntime
    from src.e11.task2_protocol.inputs import Task1Inputs
    cfg = load_all()
    ed3b = _load_ed3b_cfg()
    if args.gpu != ED3B_UPLOAD_EVAL_GPU:
        sys.exit(f"STOP：E-D3b 上传评价固定 GPU{ED3B_UPLOAD_EVAL_GPU}（与 GPU2 训练并发），得到 --gpu {args.gpu}")
    art_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / ed3b["run_id"]
    traj_dir = art_root / "dolly_s42" / "traj_U_ed3b"
    out_dir = art_root / "analysis" / "u_upload_eval" / "traj_U_ed3b"
    log = ed3b_ueval_log()
    log.parent.mkdir(parents=True, exist_ok=True)
    job_id = "ed3b_ueval"
    lock = UploadEvalLock(out_dir)
    lock.acquire(f"E-D3b U 上传评价（GPU{args.gpu}；先于模型加载取得互斥锁）")
    rt = None
    try:
        rt = DoseSeriesRuntime(cfg, "dolly_s42", args.gpu, inputs=Task1Inputs(cfg, "dolly_s42"),
                               art_root=out_dir / f"runtime_gpu{args.gpu}")
        rt.ensure_model()
        register_watch(job_id, log=str(log), expect=[str(out_dir / "consumed.jsonl")],
                       note="E-D3b U 上传评价（GPU0 并发；r61–84 每轮一次，consumed.jsonl 哈希核验）；失败即停")
        try:
            ev = Ed3bUploadEvaluator(rt, traj_dir, out_dir)
            if args.once:
                ev.verify_consumed_records()      # 已消费产物重启核验（有则核验）
                n = ev.run_once()
                consumed = sorted(ev.consumed_rounds())
                print(f"[ed3b-upload-eval] run_once evaluated {n} rounds; consumed={consumed}")
                if set(consumed) < ev.rounds:
                    sys.exit(f"STOP：上传评价未完成（--once 单次扫描；已消费 {consumed}，"
                             f"尚缺 {sorted(ev.rounds - set(consumed))}）——不得以 EXIT_0 返回")
            else:
                result = ev.run_until_complete(poll_s=args.poll_s)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                if result.get("status") != "complete":
                    sys.exit(f"STOP：上传评价未完成（status={result.get('status')}，"
                             f"state_rounds_done={result.get('state_rounds_done')}）——不得以 EXIT_0 返回")
            finish_watch(job_id, status="ok")
        except SystemExit as exit_error:
            finish_watch(job_id, status="failed", error=str(exit_error))
            raise
        except BaseException as error:
            finish_watch(job_id, status="failed", error=f"{type(error).__name__}: {error}")
            raise
    finally:
        if rt is not None:
            rt.release_model()
        lock.release()


def cmd_gate_ed3b(args: argparse.Namespace) -> None:
    """训练后：r75–84 逐轮 gate_strong 形式评价与预登记判据（CPU）。"""
    from src.e11.task2_dose.ed3b import analyze_ed3b_gate_stability
    cfg = load_all()
    ed3b = _load_ed3b_cfg()
    art_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / ed3b["run_id"]
    out = art_root / "analysis" / "gate_stability"
    out.mkdir(parents=True, exist_ok=True)
    result = analyze_ed3b_gate_stability(art_root)
    (out / "gate_stability.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_round", "auxiliary")},
                     ensure_ascii=False, indent=2))
    print(f"report={out / 'gate_stability.json'}")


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
    p.add_argument("--src", required=True,
                   choices=["ed2-5", "ed2-40", "ed3-u", "ed3-00", "ed3b-u", "ed3b-00"])
    p.set_defaults(func=cmd_detect)
    # ---- E-D3b（r61–84 稳定性延长）
    sub.add_parser("gendata-ed3b").set_defaults(func=cmd_gendata_ed3b)
    p = sub.add_parser("precheck-ed3b")
    p.add_argument("--backup-dir")
    p.add_argument("--no-backup", action="store_true", help="跳过 rsync 备份（仅测试用）")
    p.set_defaults(func=cmd_precheck_ed3b)
    p = sub.add_parser("plan-ed3b")
    p.add_argument("--round", type=int, action="append")
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_plan_ed3b)
    sub.add_parser("cost-ed3b").set_defaults(func=cmd_cost_ed3b)
    p = sub.add_parser("run-ed3b")
    p.add_argument("--branch", required=True, choices=["U", "00"])
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--approved", action="store_true")
    p.set_defaults(func=cmd_run_ed3b)
    p = sub.add_parser("eval-uploads-ed3b")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--once", action="store_true", help="单次扫描后退出（不轮询等待训练）")
    p.add_argument("--poll-s", type=float, default=120.0)
    p.set_defaults(func=cmd_eval_uploads_ed3b)
    sub.add_parser("gate-ed3b").set_defaults(func=cmd_gate_ed3b)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
