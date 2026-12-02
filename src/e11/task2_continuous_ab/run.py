"""唯一有效执行入口（CLI）。

  audit         CPU 只读：T0 / 六条历史轨迹链与聚合文件哈希 / 训练身份与历史逐项相等 / 影子 G 干净证据 / 训练开关
  verify-math   CPU 只读：真实历史张量的 A/B 拆分三层验证 + 真实 FedAvg 复算 → reports/.../real_tensor_math_check.json
  shadow-math   CPU：对已存在的影子上传做数学层搜索（不训练、不评价行为；不冻结 u）
  shadow-train  GPU：从影子 G 训练 U_for_D 与 N0…N9（需批准）
  shadow-search GPU：完整 u 搜索（数学 → 行为 → 排序 → 冻结 u / NO-GO）（需批准 + 已冻结 enabled）
  traj          GPU：持续分支 10/01/11（--branch，--u）从 T0 逐轮训练到 --rounds（需批准 + 冻结 u 文件）
  report        CPU：汇总 reports/.../RESULTS.md 所需的状态

门禁：训练阶段 = execution.enabled=true ∧ --approved ∧ 用户批准记录文件存在；三者齐备后仍以用户单独批准为准。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from src.e11.task2_continuous_ab.config import ROOT, load_cfg, require_enabled, resolve_path, sha256_file  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.io import atomic_json  # noqa: E402

TRAINING_STAGES = ("shadow-train", "shadow-search", "traj", "train-all")


def stage_audit(cfg: dict[str, Any], *, with_files: bool = True) -> dict[str, Any]:
    from src.e11.task2_continuous_ab.evaluate import verify_shadow_clean_evidence
    from src.e11.task2_continuous_ab.inputs import ContinuousInputs
    inputs = ContinuousInputs(cfg, cfg["series"])
    out: dict[str, Any] = {"run_id": cfg["run_id"], "git": inputs.git_head(), "series": cfg["series"],
                           "identity_now": {k: v for k, v in inputs.identity().items() if k not in ("source_files", "model_files", "tokenizer_files")},
                           "identity_matches_historical": {
                               k: inputs.identity()[k] == v for k, v in cfg["historical_identity"].items()},
                           "t0_sha256": sha256_file(inputs.t0_path), "trajectories": {}}
    for name in cfg["historical"]["trajectories"]:
        out["trajectories"][name] = inputs.verify_historical_chain(name, with_files=with_files)
    out["shadow_G_clean_evidence"] = verify_shadow_clean_evidence(cfg)
    out["training_switch"] = {"execution.enabled": cfg["execution"]["enabled"],
                              "formal_training_possible_now": cfg["execution"]["enabled"] is True and cfg["execution"].get("user_approval_record") is not None
                              and Path(resolve_path(cfg["execution"]["user_approval_record"])).exists()}
    out["pass"] = (all(v for v in out["identity_matches_historical"].values()) and out["shadow_G_clean_evidence"]["pass"]
                   and out["training_switch"]["execution.enabled"] is False)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="run_e11_task2_continuous_ab")
    ap.add_argument("--stage", required=True, choices=["audit", "verify-math", "shadow-math", "shadow-train", "shadow-search", "traj", "train-all", "report"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--approved", action="store_true", help="用户批准标记（训练阶段必需；不替代单独批准记录）")
    ap.add_argument("--branch", default=None, choices=["10", "01", "11"])
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--grid", default=None, help="仅 verify-math/shadow-math：逗号分隔的 u 子集（默认预登记网格）")
    ap.add_argument("--no-files", action="store_true", help="audit：跳过聚合文件哈希（只核链结构）")
    ap.add_argument("--out", default=None, help="verify-math：输出 JSON 路径（默认 reports/.../real_tensor_math_check.json）")
    ap.add_argument("--merge-math", default=None, help="合并分段 verify-math 输出（glob，如 reports/.../math_parts/part_*.json）")
    args = ap.parse_args(argv)
    cfg = load_cfg()
    try:
        require_enabled(cfg, approved=args.approved, stage=args.stage)
        if args.stage == "audit":
            out = stage_audit(cfg, with_files=not args.no_files)
            p = resolve_path(cfg["paths"]["reports_root"]) / "audit.json"
            atomic_json(p, out, overwrite=True)
            print(json.dumps({"stage": "audit", "pass": out["pass"], "out": str(p), "switch": out["training_switch"]}, ensure_ascii=False))
            return 0 if out["pass"] else 2
        if args.stage == "verify-math":
            import glob as _glob
            from src.e11.task2_continuous_ab.verify_math import merge_math_checks, run_math_check
            if args.merge_math:
                paths = sorted(_glob.glob(str(resolve_path(args.merge_math))))
                if not paths:
                    raise CheckpointError(f"no parts matched {args.merge_math}")
                out = merge_math_checks([json.loads(Path(p).read_text(encoding="utf-8")) for p in paths],
                                        out_path=resolve_path(args.out) if args.out else resolve_path(cfg["paths"]["reports_root"]) / "real_tensor_math_check.json")
                print(json.dumps({"stage": "verify-math", "merged_parts": len(paths), "gates": out["gates"]}, ensure_ascii=False))
                return 0 if out["gates"]["pass"] else 2
            grid = [float(x) for x in args.grid.split(",")] if args.grid else None
            out_path = resolve_path(args.out) if args.out else resolve_path(cfg["paths"]["reports_root"]) / "real_tensor_math_check.json"
            out = run_math_check(cfg, out_path=out_path, grid=grid)
            print(json.dumps({"stage": "verify-math", "out": str(out_path), "gates": out["gates"], "elapsed_s": out["elapsed_s"]}, ensure_ascii=False))
            return 0 if out["gates"]["pass"] else 2
        if args.stage == "shadow-math":
            from src.e11.task2_continuous_ab.engine import Runtime
            from src.e11.task2_continuous_ab.shadow import ShadowRunner
            rt = Runtime(cfg, cfg["series"], args.gpu)
            sh = ShadowRunner(rt, grid=[float(x) for x in args.grid.split(",")] if args.grid else None)
            if not sh.state.get("uploads"):
                raise CheckpointError("shadow-math requires committed shadow uploads (run shadow-train after approval)")
            res = sh.search(evaluate=False, detect=True)
            print(json.dumps({"stage": "shadow-math", **res}, ensure_ascii=False))
            return 0
        # ---- 训练阶段（三重门禁已由 require_enabled 校验；仍须用户单独批准）
        from src.e11.task2_continuous_ab.engine import BranchTrajectory, Runtime
        from src.e11.task2_continuous_ab.shadow import ShadowRunner
        rt = Runtime(cfg, cfg["series"], args.gpu)
        if args.stage == "shadow-train":
            sh = ShadowRunner(rt)
            sh.verify_G()
            sh.prepare_uploads()
            print(json.dumps({"stage": "shadow-train", "uploads": sorted(sh.state["uploads"])}))
            return 0
        if args.stage == "shadow-search":
            sh = ShadowRunner(rt)
            print(json.dumps({"stage": "shadow-search", **sh.search(evaluate=True, detect=True)}, ensure_ascii=False))
            return 0
        if args.stage in ("traj", "train-all"):
            frozen = resolve_path(cfg["paths"]["artifacts_root"]) / cfg["series"] / f"shadow_r{int(cfg['historical']['shadow_G']['plan_round']):03d}" / "frozen_u.json"
            if not frozen.exists():
                raise CheckpointError("No frozen_u.json — run shadow-search first")
            u = json.loads(frozen.read_text(encoding="utf-8"))["frozen_u"]
            if u is None:
                raise CheckpointError("Shadow search verdict is NO-GO: persistent training must not start")
            rounds = args.rounds or int(cfg["training"]["total_rounds"])
            branches = [args.branch] if args.branch else ["10", "01", "11"]
            for b in branches:
                res = BranchTrajectory(rt, b, split_u=u).run(rounds)
                print(json.dumps({"stage": "traj", **res}, ensure_ascii=False))
            return 0
        if args.stage == "report":
            rep = resolve_path(cfg["paths"]["reports_root"])
            print(json.dumps({"reports_root": str(rep), "files": sorted(p.name for p in rep.glob("*"))}, ensure_ascii=False))
            return 0
        return 1
    except (CheckpointError, ConfigurationError) as error:
        print(f"STOP: {error}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
