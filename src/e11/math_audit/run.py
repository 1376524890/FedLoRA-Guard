"""E11 Task3 数学建模基础数据采集与实验审计 — 入口。

用法（服务器 cyber1080，工作树 FedLoRA-Guard-t3，CPU）：
  CUDA_VISIBLE_DEVICES="" /home/marktom/miniconda3/envs/fllora/bin/python -m src.e11.math_audit.run --stage all
阶段：identity → dimensions → geometry → behavior → paired → properties → figures → report
每阶段完成后写 .work/e11_math_audit/<stage>.done.json，重跑自动跳过；--force <stage> 可强制重算。
"""
from __future__ import annotations

import argparse
import sys
import time

from src.e11.math_audit import common as C

STAGES = ("identity", "dimensions", "geometry", "behavior", "paired", "properties", "figures", "report")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", help="all | 阶段名（见模块文档）")
    ap.add_argument("--force", action="store_true", help="忽略断点标记，强制重算指定阶段")
    ap.add_argument("--series", default=None, help="仅处理指定系列（geometry/behavior 阶段）")
    args = ap.parse_args(argv)

    t_start = time.time()
    C.cpu_threads()
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.WORK.mkdir(parents=True, exist_ok=True)
    C.log("=" * 78)
    C.log(f"E11 Task3 math audit start: stage={args.stage} force={args.force} series={args.series}")
    C.log(f"ROOT={C.ROOT} OUT={C.OUT} WORK={C.WORK} CUDA_VISIBLE_DEVICES={C.os.environ.get('CUDA_VISIBLE_DEVICES')!r}")

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for s in stages:
        if s not in STAGES:
            C.log(f"unknown stage {s}; choose from {STAGES}")
            return 2
        if args.force:
            C.reset_stage(s)
        if C.stage_done(s) and s not in ("figures", "report"):
            C.log(f"[{s}] already done (checkpoint found) — skip")
            continue
        mod = __import__(f"src.e11.math_audit.stage_{s}", fromlist=["run"])
        t0 = time.time()
        C.log(f"[{s}] begin")
        try:
            mod.run(args)
        except Exception as e:  # 记录后继续其它可执行阶段（任务书第十四节）
            import traceback
            C.log(f"[{s}] FAILED: {type(e).__name__}: {e}")
            for line in traceback.format_exc().splitlines()[-12:]:
                C.log(f"    {line}")
            if s == "identity":
                C.log("[identity] 核心身份核验失败：后续阶段失去可靠输入，停止。")
                return 1
            continue
        C.mark_done(s)
        C.log(f"[{s}] done in {C.fmt_hms(time.time() - t0)}; total {C.fmt_hms(C.elapsed())}")

    C.log(f"ALL DONE total wall {C.fmt_hms(time.time() - t_start)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
