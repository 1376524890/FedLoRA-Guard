"""入口：python -m src.e11.clean_gradient.run --stage all [--gpu N] [--smoke]

- 自动检测最空闲的 GTX 1080（已用显存最小且 < 2 GB），或 --gpu 指定；
- --smoke：单系列 dolly_s42 两个节点（r0, r60）× 32 条样本，验证数值合理后退出（结果写到 state_dir/smoke/，不计入正式结果）；
- 阶段顺序：integrity → dimensions → grad → analyze → figures → report；已完成阶段自动跳过（断点续算）。
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Any

from . import common as C


def pick_gpu(force: int | None) -> tuple[int, dict[str, Any]]:
    gpus = C.gpu_state()
    if not gpus:
        raise SystemExit("nvidia-smi 不可用：无法检测 GPU 状态")
    if force is not None:
        g = next(x for x in gpus if x["index"] == force)
        if g["used_mib"] > 2000:
            raise SystemExit(f"GPU {force} 已用 {g['used_mib']} MiB（> 2000），可能干扰已有进程；拒绝启动")
        return force, g
    free = [g for g in gpus if g["used_mib"] < 2000]
    if not free:
        raise SystemExit("没有空闲 GPU（全部已用 > 2000 MiB）；为不干扰已有进程，退出")
    g = min(free, key=lambda x: (x["used_mib"], x["index"]))
    return g["index"], g


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "integrity", "dimensions", "grad", "analyze", "figures", "report"])
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="冒烟：dolly_s42 r0/r60 × 32 样本")
    ap.add_argument("--force", action="store_true", help="忽略阶段完成标记重跑（grad 节点仍按 nodes/ 续算）")
    args = ap.parse_args(argv)
    C.STATE_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    C.log(f"=== clean_gradient 开始 stage={args.stage} smoke={args.smoke} ===")
    if args.smoke:
        gpu, g = pick_gpu(args.gpu)
        C.log(f"冒烟使用 GPU {gpu}（{g['name']}，已用 {g['used_mib']} MiB）")
        from . import stage_grad as G
        G.NODES_DIR = C.STATE_DIR / "smoke"
        res = G.run(gpu, max_samples=32, series_filter=["dolly_s42"])
        C.log(f"冒烟完成：{res['nodes_done']} 节点，用时 {res['elapsed_seconds']:.0f} s")
        return 0
    if args.force:
        for f in C.STATE_DIR.glob("*.done.json"):
            f.unlink()
    stages = ["integrity", "dimensions", "grad", "analyze", "figures", "report"] if args.stage == "all" else [args.stage]
    for name in stages:
        if C.stage_done(name):
            C.log(f"[{name}] 已完成，跳过")
            continue
        if name == "grad":
            gpu, g = pick_gpu(args.gpu)
            C.atomic_json(C.STATE_DIR / "gpu_at_start.json", {"index": gpu, "name": g["name"], "used_mib": g["used_mib"],
                                                             "total_mib": g["total_mib"], "util_pct": g["util_pct"], "at": C.now_iso()})
            import torch
            torch.cuda.set_device(gpu)
            from . import stage_grad as G
            G.run(gpu)
            continue
        mod = __import__(f"src.e11.clean_gradient.stage_{name}", fromlist=["run"])
        mod.run()
    C.log(f"=== 全部完成，总用时 {C.fmt_eta(time.perf_counter() - t0)} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
