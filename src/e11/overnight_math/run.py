"""E11 Task3 夜间数学分析 — 入口。

用法（服务器 cyber1080，工作树 /home/marktom/FedLoRA-Guard-t3，CPU，tmux）：
  CUDA_VISIBLE_DEVICES="" /home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.overnight_math.run --stage all
阶段：cache → gradient → loss → stability → paired → interaction → mathvars → confidence → figures → report
  - 每阶段完成写 .work/e11_overnight_math/<stage>.done.json，重跑自动跳过；--force <stage> 强制重算。
  - 局部阶段失败记录到 .work/e11_overnight_math/failures.json 并继续其余阶段（任务书第八节）。
  - 超过 8 小时预算或缓存失败：停止计算阶段，仍执行 report 输出已完成部分。
进度：每 5 分钟写 reports/e11_overnight_math_analysis/progress.json 与 progress.log（含 ETA）；每个阶段边界也写一次。
核验：python -m src.e11.overnight_math.verify —— 绕过缓存从原始 JSONL/JSON 重算关键数字并与输出对比。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback

from src.e11.overnight_math import common as C

STAGES = ("cache", "gradient", "loss", "stability", "paired", "interaction", "mathvars", "confidence", "figures", "report")


def _run_stage(s: str, args, failures: dict[str, str]) -> bool:
    """执行一个阶段；返回 True 表示正常结束，False 表示应停止后续计算阶段。"""
    mod = __import__(f"src.e11.overnight_math.stage_{s}", fromlist=["run"])
    t0 = time.time()
    C.set_progress(s, s, 1, "begin")
    C.log(f"[{s}] begin")
    ok = True
    try:
        mod.run(args)
    except C.BudgetExceeded as e:
        C.log(f"[{s}] STOP: {e}")
        failures[f"{s}:budget"] = str(e)
        ok = False
    except Exception as e:  # 记录后继续其它独立阶段（任务书第八节）
        tb = traceback.format_exc().splitlines()
        C.log(f"[{s}] FAILED: {type(e).__name__}: {e}")
        for line in tb[-12:]:
            C.log(f"    {line}")
        failures[s] = f"{type(e).__name__}: {e}\n" + "\n".join(tb[-12:])
        if s == "cache":
            C.log("[cache] 逐提示缓存失败：stability / paired / interaction 失去输入，停止计算阶段。")
            ok = False
    else:
        if s != "report":
            C.mark_done(s, {"wall_s": round(time.time() - t0, 1)})
        failures.pop(s, None)        # 重跑成功：清除历史失败记录
        failures.pop(f"{s}:budget", None)
    C.mark_stage_done(s)
    C.log(f"[{s}] end in {C.fmt_hms(time.time() - t0)}; total {C.fmt_hms(C.elapsed())}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", help="all | 阶段名（见模块文档）")
    ap.add_argument("--force", action="store_true", help="忽略断点标记，强制重算指定阶段")
    ap.add_argument("--threads", type=int, default=16, help="CPU 线程数（默认 16）")
    args = ap.parse_args(argv)

    t_start = time.time()
    C.cpu_threads(args.threads)
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.WORK.mkdir(parents=True, exist_ok=True)
    failures_path = C.WORK / "failures.json"
    failures: dict[str, str] = json.loads(failures_path.read_text(encoding="utf-8")) if failures_path.exists() else {}

    C.log("=" * 78)
    C.log(f"E11 Task3 夜间数学分析 start: stage={args.stage} force={args.force} threads={args.threads}")
    C.log(f"ROOT={C.ROOT} OUT={C.OUT} WORK={C.WORK} CUDA_VISIBLE_DEVICES={C.os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    gpu0 = C.gpu_state()
    C.log(f"GPU 初始状态（应保持空闲）: {gpu0}")

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for s in stages:
        if s not in STAGES:
            C.log(f"unknown stage {s}; choose from {STAGES}")
            return 2
    compute = [s for s in stages if s != "report"]
    want_report = "report" in stages

    # 进度线程持有 remaining 的引用；每完成一个阶段就从中移除，整体 ETA 随之收敛
    remaining = [x for x in compute if x in C.STAGE_ETA_MIN]
    C.start_progress_thread(remaining)

    for s in compute:
        if args.force:
            C.reset_stage(s)
        if C.stage_done(s):
            C.log(f"[{s}] already done (checkpoint) — skip")
            C.mark_stage_done(s)
        elif not _run_stage(s, args, failures):
            failures_path.write_text(json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf-8")
            C.log("[run] 停止其余计算阶段" + ("，进入 report 输出已完成部分" if want_report else ""))
            break
        if s in remaining:
            remaining.remove(s)
        failures_path.write_text(json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf-8")
        C.write_progress(remaining)   # 阶段边界也写一次进度（含 ETA）
    if want_report:
        _run_stage("report", args, failures)

    C.stop_progress_thread()
    C.write_progress([])
    gpu1 = C.gpu_state()
    C.log(f"GPU 结束状态: {gpu1}")
    C.log(f"ALL DONE total wall {C.fmt_hms(time.time() - t_start)}; failures={list(failures)}")
    (C.WORK / "gpu_state.json").write_text(json.dumps({"start": gpu0, "end": gpu1}, ensure_ascii=False, indent=1), encoding="utf-8")
    if want_report:
        # 最后一步：所有日志与进度文件写完后，再计算输出目录校验和
        from src.e11.overnight_math.stage_report import write_sums
        n_sums = write_sums()
        print(f"[sha] SHA256SUMS.txt 覆盖 {n_sums} 个文件（运行结束后最终写入）", flush=True)
    return 3 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
