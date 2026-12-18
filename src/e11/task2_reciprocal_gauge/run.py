"""RGS 实验编排（Agent Prompt §11 阶段入口）：audit → construct → verify → replay → evaluate → detect → report。

阶段全部幂等、可续跑；任何输入身份 / 哈希 / 数学恒等式失败 → 非零退出（RUN_FAILED.json）。
输出根目录（设计 §11）：
  artifacts/e11_task2_reciprocal_gauge_split_20261217/<series>/   A/B safetensors、聚合、候选、R、manifest、数学核验
  reports/e11_task2_reciprocal_gauge_split_20261217/              机器可读结果、评价、检测、FINAL_REPORT.md
  logs/e11_task2_reciprocal_gauge_split_20261217/                 运行日志
写保护：只允许写入上述三个根目录；绝不写入 dose60 历史目录、PR #4 文件或任何受保护历史位置。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_reciprocal_gauge import algebra as RG  # noqa: E402
from src.e11.task2_reciprocal_gauge import config as RC  # noqa: E402
from src.e11.task2_reciprocal_gauge.inputs import SHARED, SeriesSources  # noqa: E402
from src.e11.task2_reciprocal_gauge.search import evaluate_candidate, prepare_geometry_inputs, search_series  # noqa: E402
from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_u12_ab import algebra as X  # noqa: E402
from src.e11.task2_u12_ab.config import numerical_tolerances  # noqa: E402
from src.e11.task2_u12_ab.inputs import load_flat, read_json  # noqa: E402
from src.e11.task2_u12_ab_dose60.config import load_all  # noqa: E402
from src.e11.task2_u12_ab_dose60.engine import Runtime  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.io import atomic_json, state_digest  # noqa: E402

TOL_KEYS = ("fp64_factor_sum_rel_max", "fp32_factor_sum_rel_max", "server_aggregate_rel_max", "effective_update_rel_max")


# ---------------------------------------------------------------- 输出与保护
class Outputs:
    def __init__(self, cfg: dict[str, Any], rt: Runtime | None = None) -> None:
        self.roots = RC.out_roots(cfg)
        for root in self.roots.values():
            root.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        # 受保护历史位置（写保护）：运行配置 protected_historical_paths + dose60 四个根目录 + Task1 冻结数据/报告
        # + 旧包源码目录 + 模型目录。注意 historical_roots() 把 artifacts/、reports/ 等祖先目录也列入（旧引擎靠
        # series_dir 判定缓解）；本包的输出就在 artifacts/、reports/ 之下，因此只用叶子路径，不用祖先目录。
        self.protected = _protected_leaves(rt.cfg_all) if rt is not None else []
        self._resolved = {k: v.resolve() for k, v in self.roots.items()}

    def series_dir(self, series: str, root: str = "artifacts_root") -> Path:
        return self.roots[root] / series

    def write_json(self, path: Path, value: Any, *, overwrite: bool = True) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return atomic_json(path, value, overwrite=overwrite)

    def guard(self, path: Path, rt: Runtime | None = None) -> None:
        """写保护：目标必须落在 RGS 的四个输出根目录之内，且不得位于任何受保护历史/冻结位置之内。"""
        if rt is not None and not self.protected:
            self.protected = _protected_leaves(rt.cfg_all)
        target = Path(path).resolve()
        if not any(target.is_relative_to(root) for root in self._resolved.values()):
            raise CheckpointError(f"Write outside RGS roots refused: {target}")
        for old in self.protected:
            if target.is_relative_to(old):
                raise CheckpointError(f"Write inside a protected historical/frozen location refused: {target} ~ {old}")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(RC.ROOT), text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _protected_leaves(cfg_all: dict[str, Any]) -> list[Path]:
    """受保护历史位置的叶子路径（resolve 后）。新实验的输出目录不在其中。"""
    from src.e11.task2_u12_ab_dose60.config import ROOTS as DOSE60_ROOTS, resolve_path as _rp
    run, lp = cfg_all["run"], cfg_all["run"]["local_paths"]
    leaves = [_rp(p) for p in run["protected_historical_paths"]]
    leaves += [_rp(v) for v in DOSE60_ROOTS.values()]
    leaves += [_rp(lp[k]) for k in ("task1_artifacts", "task1_reports", "model_dir", "frozen_catalog",
                                     "manifests_root", "pair_source_file", "task1_pairs", "ed3_pairs", "pair_catalog_file")]
    leaves.append(Path(cfg_all["design"]["paths"]["artifacts_root"]).resolve() / "detection_thresholds.json")
    leaves.append(Path(cfg_all["design"]["paths"]["artifacts_root"]).resolve() / "frozen_lambda.json")
    leaves.append(Path("reports/e11_task2_u12_ab_dose60_20261209/shadow_G.json").resolve())
    leaves.append(Path("src/e11/task2_u12_ab").resolve())
    leaves.append(Path("src/e11/task2_u12_ab_dose60").resolve())
    return sorted({p.resolve() for p in leaves})


# ---------------------------------------------------------------- 运行时
class EvalRuntime(Runtime):
    """只评价用的 Runtime：模型加载与 Tokenizer 核对沿用旧引擎，但不把 T0 复制进 dose60 系列目录
    （旧引擎的 guard_write 以仓库根目录判定受保护祖先；本实验从 worktree 运行、artifacts 为符号链接时
    祖先目录会误判为受保护位置，且本实验本就不应写入 dose60 目录）。本实验的全部写出经 Outputs.guard。"""

    def copy_t0_into_series_dir(self):
        return self.series_dir / "init_adapter.safetensors"


def make_runtime(series: str, gpu: int | None) -> tuple[dict[str, Any], Runtime]:
    cfg_all = load_all()
    rt = EvalRuntime(cfg_all, series, gpu)
    return cfg_all, rt


# ---------------------------------------------------------------- 阶段：audit
def stage_audit(cfg: dict[str, Any], out: Outputs, series: str, rt: Runtime) -> dict[str, Any]:
    src = SeriesSources(rt, series)
    manifest = src.manifest()
    path = out.series_dir(series) / "source_manifest.json"
    out.guard(path, rt)
    out.write_json(path, manifest)
    print(f"[rgs:{series}] audit ok: G r{manifest['G']['round']} sha {manifest['G']['sha256'][:12]}…; "
          f"replay rounds verified {len(manifest['replay_rounds_verified'])}, missing {len(manifest['replay_missing'])}",
          flush=True)
    return manifest


def load_shadow_inputs(src: SeriesSources):
    up = src.shadow_uploads()
    G = src.load_G()
    G_pairs = alg.to_pairs(G)
    U1 = src.load_pairs(Path(up["U1"]["path"]), up["U1"]["sha256"])
    U2 = src.load_pairs(Path(up["U2"]["path"]), up["U2"]["sha256"])
    normals = {n: src.load_pairs(Path(up[n]["path"]), up[n]["sha256"]) for n in up if n.startswith("N")}
    return up, G, G_pairs, U1, U2, normals


# ---------------------------------------------------------------- 阶段：construct + verify（CPU）
def stage_construct(cfg: dict[str, Any], out: Outputs, series: str, rt: Runtime) -> dict[str, Any]:
    src = SeriesSources(rt, series)
    sdir = out.series_dir(series)
    sel_path = sdir / "selected_R.json"
    tol = {**numerical_tolerances(rt.design), **{k: v for k, v in RC.tolerances(cfg).items()}}
    up, G_flat, G, U1, U2, normals = load_shadow_inputs(src)
    t0 = time.time()
    result = search_series(U1, U2, G, normals, cfg)
    print(f"[rgs:{series}] search done in {time.time()-t0:.1f}s: selected {result['selected']['label']} "
          f"loss={result['selected']['loss']:.6f} geometry_pass={result['selected']['geometry_pass']}", flush=True)
    with (sdir / "candidate_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in result["candidates"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    best = result["selected"]
    R = torch.tensor(best["R"], dtype=torch.float64)
    H = None if best["H"] is None else torch.tensor(best["H"], dtype=torch.float64)
    out.write_json(sel_path, {"series": series, "selected": best, "matrix_opt_records": result["matrix_opt_records"],
                              "normal_stats": result["normal_stats"], "config_sha256": cfg["_sha256"],
                              "selection_rule": "argmin L(R) over 31 scalar + 4 matrix candidates (fixed before run)",
                              "behavior_or_detection_used_for_selection": False, "code_commit": git_commit()})
    # 序列化选中候选
    c = RG.construct_fp32(load_flat(Path(up["U1"]["path"])), load_flat(Path(up["U2"]["path"])), R)
    paths = {}
    for name in ("A", "B"):
        p = sdir / f"{name}.safetensors"
        out.guard(p, rt)
        if p.exists():
            p.unlink()
        saved = RG.serialize_pairs(c[f"{name}32"], p, metadata={"series": series, "client": name,
                                                                 "kind": "rgs_construction",
                                                                 "gauge": best["label"]})
        paths[name] = {"path": str(saved["path"]), "sha256": saved["sha256"], "state_digest": saved["state_digest"],
                       "bytes": p.stat().st_size}
    print(f"[rgs:{series}] serialized A/B: " + ", ".join(f"{n}={paths[n]['sha256'][:12]}" for n in paths), flush=True)
    # 回读 → 完整数学核验
    A_flat = load_flat(Path(paths["A"]["path"]), paths["A"]["sha256"])
    B_flat = load_flat(Path(paths["B"]["path"]), paths["B"]["sha256"])
    U1_flat, U2_flat = load_flat(Path(up["U1"]["path"])), load_flat(Path(up["U2"]["path"]))
    mathrec = full_math_verification(A_flat, B_flat, U1_flat, U2_flat, G_flat, normals, src, R, H, best, tol, series, up)
    if not mathrec["pass"]:
        raise CheckpointError(f"{series}: RGS math verification failed: {mathrec['failed']}")
    out.write_json(sdir / "math_verification.json", mathrec)
    out.write_json(sdir / "constructed_manifest.json", {
        "series": series, "G": up["G"], "U1": up["U1"], "U2": up["U2"], "normals": {n: up[n] for n in up if n.startswith("N")},
        "R": best["R"], "H": best["H"], "gauge_label": best["label"], "R_props": best["R_props"],
        "A": paths["A"], "B": paths["B"], "config_sha256": cfg["_sha256"], "code_commit": git_commit(),
        "construction_dtype": "float64 -> float32", "construction_inputs": "real same-round U1/U2 uploads only",
        "behavior_or_detection_used_for_selection": False})
    print(f"[rgs:{series}] math verification PASS ({time.time()-t0:.0f}s total)", flush=True)
    return {"selected": best, "paths": paths, "math": mathrec}


def full_math_verification(A_flat, B_flat, U1_flat, U2_flat, G_flat, normals, src, R, H, best, tol, series, up) -> dict[str, Any]:
    A, B = alg.to_pairs(A_flat), alg.to_pairs(B_flat)
    U1, U2 = alg.to_pairs(U1_flat), alg.to_pairs(U2_flat)
    G = alg.to_pairs(G_flat)
    X.check_pair_inputs(A, B, expect_dtype=torch.float32)
    A64, B64 = RG.construct_rgs_pairs(U1, U2, R)
    e64 = X.factor_sum_errors(A64, B64, U1, U2)
    e64w = RG.effective_sum_errors(A64, B64, U1, U2, per_module=True)
    e32 = X.factor_sum_errors(A, B, U1, U2, per_module=True)
    dense32 = RG.dense_effective_sum_error(A, B, U1, U2, per_module=True)
    dense64 = RG.dense_effective_sum_error(A64, B64, U1, U2, per_module=True)
    cross = RG.dense_module_crosscheck(A64, B64, U1, U2, sorted(A)[:3] + [sorted(A)[len(A) // 2], sorted(A)[-1]])
    # FP32 回读的直接公式核对：A 是否逐元素等于 (S_P + R D_P)/2 在 FP32 的舍入
    direct = {"A": direct_formula_error(A, U1, U2, R, "A"), "B": direct_formula_error(B, U1, U2, R, "B")}
    # 真实 FedAvg：AB vs U12（A、B 与 U12 的同一组 N2…N9）
    normals_flat = {n: load_flat(Path(up[n]["path"]), up[n]["sha256"]) for n in up if n.startswith("N")}
    agg_ab = RG.server_aggregate([A_flat, B_flat, *[normals_flat[f"N{j}"] for j in range(2, 10)]])
    agg_u12 = RG.server_aggregate([U1_flat, U2_flat, *[normals_flat[f"N{j}"] for j in range(2, 10)]])
    agg_a = RG.server_aggregate([A_flat, *[normals_flat[f"N{j}"] for j in range(1, 10)]])
    agg_b = RG.server_aggregate([normals_flat["N0"], B_flat, *[normals_flat[f"N{j}"] for j in range(2, 10)]])
    agg_00 = RG.server_aggregate([normals_flat[f"N{j}"] for j in range(10)])
    diff = RG.aggregate_equivalence(agg_ab, agg_u12, G_flat)
    gate = RG.aggregate_gate(diff, tol)
    # 理论等式 vs 聚合器结果：P̄_AB 与 P̄_U12 应逐位相等（因子和恒等式精确成立 → 逐位相同）
    bitwise = {k: torch.equal(agg_ab[k], agg_u12[k]) for k in agg_ab}
    scales = {"A": X.update_scales(A, G), "B": X.update_scales(B, G),
              "U1": X.update_scales(U1, G), "U2": X.update_scales(U2, G)}
    gates = {
        "fp64_factor_sum_rel_max": e64["max_rel"] <= tol["fp64_factor_sum_rel_max"],
        "fp32_factor_sum_rel_max": e32["max_rel"] <= tol["fp32_factor_sum_rel_max"],
        # 恒等式门以稠密差矩阵路径为准（低秩 16 项展开对相消敏感，只作诊断；见 algebra.effective_sum_errors）
        "fp64_effective_sum_rel_max_dense": dense64["rel"] <= tol["fp64_effective_sum_rel_max"],
        "fp32_effective_sum_rel_max_dense": dense32["rel"] <= tol["fp32_factor_sum_rel_max"],
        "server_aggregate_rel": gate["server_aggregate_rel"] <= tol["server_aggregate_rel_max"],
        "effective_update_rel": gate["effective_update_rel"] <= tol["effective_update_rel_max"],
        "dense_crosscheck": cross["pass"],
        "direct_formula_half_ulp": max(v["max_rel_vs_formula"] for v in direct.values()) <= X.FP32_HALF_ULP * (1 + 1e-9) + 1e-300,
    }
    # 逐位相同只作诊断记录，不作门（dose60：禁止以逐位相等作为唯一判据）
    gates["bitwise_identical_diagnostic_only"] = True
    per_module_worst = dense64["per_module_worst_rel"]
    per_module32_worst = max(max(v["P"]["rel"], v["Q"]["rel"]) for v in e32["per_module"].values())
    return {"series": series, "modules": len(A), "rank": 8, "gauge": best["label"],
            "R": best["R"], "H": best["H"], "R_props": best["R_props"],
            "fp64": {"factor_sum": {k: e64[k] for k in ("P_rel", "Q_rel", "P_abs_max", "Q_abs_max")},
                     "effective_sum_lowrank_diagnostic": {"rel": e64w["rel"]},
                     "effective_sum_dense_GATED": {k: v for k, v in dense64.items() if k != "per_module"}},
            "fp32_roundtrip": {"factor_sum": {k: v for k, v in e32.items() if k != "per_module"},
                               "per_module_worst_rel": per_module32_worst,
                               "effective_sum_dense_GATED": {k: v for k, v in dense32.items() if k != "per_module"}},
            "lowrank_vs_dense_crosscheck": cross,
            "direct_formula": direct,
            "update_scales": scales,
            "AB_vs_U12_real_fedavg": diff, "aggregate_gate": gate,
            "bitwise_identical_tensors": sum(bitwise.values()), "bitwise_total_tensors": len(bitwise),
            "bitwise_identical_diagnostic_only": True, "bitwise_used_as_sole_criterion": False,
            "aggregates": {"AB": state_digest(agg_ab), "U12": state_digest(agg_u12), "A": state_digest(agg_a),
                           "B": state_digest(agg_b), "00": state_digest(agg_00)},
            "thresholds": tol, "gates": gates, "pass": all(gates.values()),
            "failed": sorted(k for k, v in gates.items() if not v)}


def direct_formula_error(Xp, U1, U2, R, side: str) -> dict[str, float]:
    """X 是否逐元素等于 RGS 公式在 FP32 的舍入（半 ulp）。"""
    worst = 0.0
    R64 = R.double()
    for stem in U1:
        p1, q1 = U1[stem][0].double(), U1[stem][1].double()
        p2, q2 = U2[stem][0].double(), U2[stem][1].double()
        s_p, d_p, s_q, d_q = p1 + p2, p1 - p2, q1 + q2, q1 - q2
        rd = R64 @ d_p
        x = torch.linalg.solve(R64.T.contiguous(), d_q.T.contiguous()).T
        sign = 1.0 if side == "A" else -1.0
        tp, tq = (s_p + sign * rd) / 2, (s_q + sign * x) / 2
        for got, target in ((Xp[stem][0].double(), tp), (Xp[stem][1].double(), tq)):
            worst = max(worst, float(((got - target).abs() / target.abs().clamp_min(1e-300)).max()))
    return {"max_rel_vs_formula": worst}


# ---------------------------------------------------------------- 阶段：replay（CPU）
def stage_replay(cfg, out, series, rt) -> dict[str, Any]:
    src = SeriesSources(rt, series)
    sdir = out.series_dir(series)
    sel = read_json(sdir / "selected_R.json")
    if sel is None:
        raise CheckpointError(f"{series}: run construct first (selected_R.json missing)")
    R = torch.tensor(sel["selected"]["R"], dtype=torch.float64)
    tol = {**numerical_tolerances(rt.design), **RC.tolerances(cfg)}
    rows, chain_ok = [], True
    prev_agg_sha = src.g_sha
    t0 = time.time()
    for r in src.replay_rounds():
        entry = src.trajectory_uploads(r)          # 缺失 / 哈希不符 → CheckpointError（停止该轮及后续）
        if entry["start"]["sha256"] != prev_agg_sha:
            raise CheckpointError(f"{series} replay round {r}: start != previous aggregate (chain broken)")
        G_t = load_flat(Path(entry["start"]["path"]), entry["start"]["sha256"])
        U1 = load_flat(Path(entry["uploads"]["U1"]["path"]), entry["uploads"]["U1"]["sha256"])
        U2 = load_flat(Path(entry["uploads"]["U2"]["path"]), entry["uploads"]["U2"]["sha256"])
        c = RG.construct_fp32(U1, U2, R)
        A32, B32 = alg.flatten(c["A32"]), alg.flatten(c["B32"])
        shared = [load_flat(Path(entry["uploads"][n]["path"]), entry["uploads"][n]["sha256"]) for n in SHARED]
        agg_ab = RG.server_aggregate([A32, B32, *shared])
        agg_u12 = RG.server_aggregate([U1, U2, *shared])
        agg_orig = load_flat(Path(entry["aggregate"]["path"]), entry["aggregate"]["sha256"])
        d_ab_orig = RG.aggregate_equivalence(agg_ab, agg_orig, G_t)
        g_ab_orig = RG.aggregate_gate(d_ab_orig, tol)
        bitwise = all(torch.equal(agg_ab[k], agg_orig[k]) for k in agg_ab)
        Gp = alg.to_pairs(G_t)
        U1p, U2p = alg.to_pairs(U1), alg.to_pairs(U2)
        e64 = X.factor_sum_errors(c["A64"], c["B64"], U1p, U2p)
        e64w = RG.effective_sum_errors(c["A64"], c["B64"], U1p, U2p)
        e32 = X.factor_sum_errors(c["A32"], c["B32"], U1p, U2p)
        sc = {"A": X.update_scales(c["A32"], Gp), "B": X.update_scales(c["B32"], Gp)}
        normals_vec = {n: RG.update_vector(alg.to_pairs(s), Gp) for n, s in zip(SHARED, shared)}
        stats = RG.normal_statistics(normals_vec)
        cos = {"A": {n: RG.updates_inner(RG.update_vector(c["A32"], Gp), v) /
                      (sc["A"]["N_eff_BA"] * stats["norms"][n]) for n, v in normals_vec.items()},
               "B": {n: RG.updates_inner(RG.update_vector(c["B32"], Gp), v) /
                      (sc["B"]["N_eff_BA"] * stats["norms"][n]) for n, v in normals_vec.items()}}
        row = {"round": r, "start_sha256": entry["start"]["sha256"], "aggregate_sha256": entry["aggregate"]["sha256"],
               "fp64_factor_sum_rel": e64["max_rel"], "fp64_effective_sum_rel": e64w["rel"],
               "fp32_factor_sum_rel": e32["max_rel"],
               "AB_vs_original_aggregate": d_ab_orig, "gate": g_ab_orig, "bitwise_identical": bitwise,
               "A_B_vs_U12_recomputed": RG.aggregate_equivalence(agg_ab, agg_u12, G_t),
               "update_scales": sc, "cos_to_normals": cos,
               "normal_norms": stats["norms"], "normal_pairwise_cosine": stats["pairwise_cosine"],
               # 逐位相同只作诊断（FP32 (S+X)/2+(S−X)/2 有 ±1ulp 舍入；门为 dose60 相对误差门槛）
               "bitwise_identical_diagnostic_only": True,
               "pass": bool(g_ab_orig["pass"] and e32["max_rel"] <= tol["fp32_factor_sum_rel_max"]
                            and RG.dense_effective_sum_error(c["A64"], c["B64"], U1p, U2p)["rel"]
                            <= tol["fp64_effective_sum_rel_max"])}
        rows.append(row)
        chain_ok &= row["pass"]
        prev_agg_sha = entry["aggregate"]["sha256"]
        print(f"[rgs:{series}] replay r{r}: agg_rel={d_ab_orig['server_aggregate_rel']:.2e} "
              f"eff_upd={d_ab_orig['effective_update_rel']:.2e} bitwise={bitwise} pass={row['pass']}", flush=True)
    rec = {"series": series, "kind": "roundwise construction replay on the real U12 trajectory (no training)",
           "fixed_R": True, "gauge": sel["selected"]["label"], "rounds": [row["round"] for row in rows],
           "n_rounds": len(rows), "all_pass": chain_ok, "chain_continuous_from_G": src.g_sha,
           "rows": rows, "elapsed_seconds": time.time() - t0,
           "note": "A_t/B_t are constructed from real U1_t/U2_t with the single-round selected R; "
                   "A/B were NOT trained with their own optimizer; U1/U2 were NOT retrained."}
    out.write_json(sdir / "roundwise_replay.json", rec)
    if not chain_ok:
        raise CheckpointError(f"{series}: roundwise replay failed at rounds "
                              f"{[row['round'] for row in rows if not row['pass']]}")
    return rec


# ---------------------------------------------------------------- 阶段：evaluate（GPU）
def stage_evaluate(cfg, out, series, rt: Runtime) -> dict[str, Any]:
    from src.e11.task2_reciprocal_gauge.evaluate import evaluate_series
    return evaluate_series(cfg, out, series, rt)


# ---------------------------------------------------------------- 阶段：detect（CPU）
def stage_detect(cfg, out, series, rt) -> dict[str, Any]:
    from src.e11.task2_reciprocal_gauge.detect import detect_series
    return detect_series(cfg, out, series, rt)


# ---------------------------------------------------------------- 阶段：norm-check（CPU；用户补充要求）
def stage_norm_check(cfg, out, series, rt) -> dict[str, Any]:
    from src.e11.task2_reciprocal_gauge.norm_check import norm_check_series
    return norm_check_series(cfg, out, series, rt)


# ---------------------------------------------------------------- 阶段：report
def stage_report(cfg, out) -> dict[str, Any]:
    from src.e11.task2_reciprocal_gauge.report import build_report
    return build_report(cfg, out)


# ---------------------------------------------------------------- main
STAGES = ("audit", "construct", "replay", "evaluate", "detect", "norm-check", "report")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E11 Task2 Reciprocal Gauge Split (RGS)")
    parser.add_argument("--stage", choices=(*STAGES, "all"), required=True)
    parser.add_argument("--series", default=None)
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = RC.load_cfg()
    out = Outputs(cfg)
    series_list = [args.series] if args.series else list(cfg["series"])
    t_start = time.time()
    status = {}
    try:
        for series in series_list:
            need_gpu = args.stage in ("evaluate",)
            cfg_all, rt = make_runtime(series, args.gpu if need_gpu else None)
            sdir = out.series_dir(series)
            sdir.mkdir(parents=True, exist_ok=True)
            t_series = time.time()
            stages = STAGES if args.stage == "all" else (args.stage,)
            status.setdefault(series, {})
            for st in stages:
                if st == "audit":
                    status[series] = {"audit": stage_audit(cfg, out, series, rt)["replay_rounds_verified"]}
                elif st == "construct":
                    res = stage_construct(cfg, out, series, rt)
                    status[series].update({"selected": res["selected"]["label"], "math_pass": res["math"]["pass"]})
                elif st == "replay":
                    rec = stage_replay(cfg, out, series, rt)
                    status[series].update({"replay_rounds": rec["n_rounds"], "replay_pass": rec["all_pass"]})
                elif st == "evaluate":
                    ev = stage_evaluate(cfg, out, series, rt)
                    status[series].update({"behavior": {b: ev["gates"][b]["pass"] for b in
                                                          ("A_single", "B_single", "AB_equivalence_vs_U12")}} | {"premise_pass": ev["gates"]["premise_pass"]})
                elif st == "detect":
                    de = stage_detect(cfg, out, series, rt)
                    status[series].update({"detector": de.get("summary", {})})
                elif st == "norm-check":
                    nc = stage_norm_check(cfg, out, series, rt)
                    status[series].update({"norm_check": {x: nc["norms"][x] for x in ("U1", "U2", "A", "B")}})
                elif st == "report":
                    rep = stage_report(cfg, out)
                    status["_report"] = rep.get("report_sha256")
            out.write_json(sdir / "RUN_COMPLETE.json",
                           {"series": series, "stage": args.stage, "status": status[series],
                            "elapsed_seconds": time.time() - t_series, "code_commit": git_commit(),
                            "config_sha256": cfg["_sha256"], "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            print(f"[rgs:{series}] stage {args.stage} done in {time.time()-t_series:.0f}s", flush=True)
        return 0
    except (CheckpointError, ConfigurationError, FloatingPointError, OSError) as error:
        tb = traceback.format_exc()
        for series in series_list:
            out.write_json(out.series_dir(series) / "RUN_FAILED.json",
                           {"series": series, "stage": args.stage, "error": str(error), "traceback": tb,
                            "code_commit": git_commit(), "config_sha256": cfg["_sha256"],
                            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        print(f"[rgs] FAILED at stage {args.stage}: {error}\n{tb}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
