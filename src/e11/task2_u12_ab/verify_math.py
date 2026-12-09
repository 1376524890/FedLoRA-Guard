"""P1：真实历史张量上的对称因子混合与真实 FedAvg 核验（CPU / FP64；只读历史产物；输出证据 JSON）。

范围声明（数学 §10、Agent Prompt §9）：新 U1/U2 真实训练完成前不存在新方案的 U1/U2 张量。
本模块用**同一起点 G 下真实训练的 10 个历史上传**做代数实现与服务器聚合实现的核验：
其中两个真实上传充当 U1/U2 的代数代理（只证明公式与聚合代码正确，**不是新方案行为证据**）。

每个同轮源（configs/e11/task2_u12_ab_run.yaml#math_check_sources）：
  0. 三方哈希核验：G == round_manifest.start；每个上传 文件 sha256 == meta == manifest；meta.start_sha256 == G；
     U12 代理分支（U1 代理 + U2 代理 + N2…N9，按 manifest 槽位顺序）真实 FedAvg **逐位 == 历史聚合文件**；
  对每个预登记 λ ∈ {0, 0.05, …, 0.50}：
  1. FP64 构造恒等式 P_A+P_B=P_U1+P_U2、Q 同（门 1e-12）；
  2. FP32 序列化回读后的因和误差（门 1e-6）+ 直接公式（半 ulp）+ 形状/rank/dtype；
  3. 真实 FedAvg：AB 代理分支（A + B + N2…N9）vs U12 代理分支 —— 因子相对误差（门 1e-5）、
     相对聚合更新的因子误差、有效权重/有效更新误差（稠密精确路径）、逐位相等张量数、逐模块误差；
  4. 端点性质：λ=0 → A≡U1、B≡U2，AB 聚合与 U12 逐位相同；λ=0.5 → A≡B。
负对照（证明门有鉴别力）：λ 错配、P/Q 角色颠倒、A/B 使用不同 λ —— 均必须被门拒绝。
交叉核对：有效权重误差的"单乘积稠密差"路径 vs"两个乘积相减"路径一致；末层 7 模块数值秩 ≤ 8。
"""
from __future__ import annotations

import gzip
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_u12_ab import algebra as X  # noqa: E402
from src.e11.task2_u12_ab.config import (ROOT, SHARED_NORMAL_FOR_JOINT, lambda_grid,  # noqa: E402
                                         numerical_tolerances, resolve_path, sha256_file)
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402

SCOPE_STATEMENT = ("ALGEBRA-IMPLEMENTATION CHECK ON REAL HISTORICAL TENSORS. Two real uploads trained from the same G "
                   "stand in for U1/U2. This proves the mixing formula and the real FedAvg implementation; it is NOT "
                   "evidence about the behaviour of the new U1/U2 scheme.")


def _git_head() -> dict[str, str]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "branch", "--show-current")}


def _fmt(value: float | None) -> str:
    return "None" if value is None else f"{value:.2e}"


# ---------------------------------------------------------------- 同轮源读取
def load_source_round(spec: dict[str, Any]) -> dict[str, Any]:
    """读取一个同轮源：G 与 10 个真实上传，三方哈希 + 起点核验。"""
    traj = resolve_path(spec["dir"])
    r = int(spec["round"])
    rdir = traj / f"round_{r:03d}"
    man = read_json(rdir / "round_manifest.json")
    if man is None or int(man["round"]) != r:
        raise CheckpointError(f"round_manifest missing/inconsistent: {rdir}")
    g_path = Path(man["start"]["path"])
    if not g_path.exists():
        g_path = traj / ("init_adapter.safetensors" if r == 1 else f"global_{r - 1:03d}.safetensors")
    g_sha = sha256_file(g_path)
    if g_sha != man["start"]["sha256"]:
        raise CheckpointError(f"G sha256 != manifest start: {g_path}")
    g_flat = X.load_flat(g_path, g_sha)
    names = list(man["slots"])
    if len(names) != 10 or len(set(names)) != 10:
        raise CheckpointError(f"{spec['name']}: expected 10 distinct uploads")
    flats, metas = {}, {}
    for name in names:
        meta = read_json(rdir / "uploads" / f"{name}.meta.json")
        path = rdir / "uploads" / f"{name}.safetensors"
        digest = sha256_file(path)
        if meta is None or digest != meta["sha256"] or digest != man["uploads"][name]["sha256"]:
            raise CheckpointError(f"three-way hash check failed for {name} r{r}: {rdir}")
        if meta["start_sha256"] != g_sha:
            raise CheckpointError(f"upload {name} r{r} was trained from a different start: {rdir}")
        if meta.get("constructed"):
            raise CheckpointError(f"{spec['name']}: source uploads must be real trained uploads")
        flats[name] = X.load_flat(path, digest)
        metas[name] = {"sha256": digest, "client_index": meta["client_index"], "role": meta["role"],
                       "consumed_sample_ids": meta["consumed_sample_ids"]}
    for key in (spec["u1_upload"], spec["u2_upload"]):
        if key not in flats or spec["u1_upload"] == spec["u2_upload"]:
            raise CheckpointError(f"{spec['name']}: bad proxies {spec['u1_upload']}/{spec['u2_upload']}")
    for name in SHARED_NORMAL_FOR_JOINT:
        if name not in flats:
            raise CheckpointError(f"{spec['name']}: shared normal upload {name} missing")
    historical = X.load_flat(traj / f"global_{r:03d}.safetensors", man["aggregate"]["sha256"])
    return {"name": spec["name"], "series": spec["series"], "round": r, "G_flat": g_flat, "G_sha256": g_sha,
            "G_path": str(g_path), "flats": flats, "metas": metas, "slots": names,
            "historical_aggregate": historical, "historical_aggregate_sha256": man["aggregate"]["sha256"],
            "manifest": {"aggregator": man.get("aggregator"), "weights": man.get("weights")}}


def replay_check(src: dict[str, Any]) -> dict[str, Any]:
    """真实 FedAvg（按 manifest 槽位顺序 = 历史求和顺序）逐位复现历史聚合文件。"""
    agg = X.server_aggregate([src["flats"][n] for n in src["slots"]])
    same = sorted(agg) == sorted(src["historical_aggregate"]) and \
        all(torch.equal(agg[k], src["historical_aggregate"][k]) for k in agg)
    return {"bitwise_equal_historical_aggregate": bool(same),
            "historical_aggregate_sha256": src["historical_aggregate_sha256"],
            "aggregator": src["manifest"]["aggregator"], "weights": src["manifest"]["weights"]}


def u12_flats(src: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, torch.Tensor]]:
    """U12 代理分支的 10 个上传：U1 代理、U2 代理、N2…N9（全部同起点 G）。"""
    names = [spec["u1_upload"], spec["u2_upload"], *SHARED_NORMAL_FOR_JOINT]
    if len(set(names)) != 10:
        raise ConfigurationError(f"{spec['name']}: U12 proxy composition is not 10 distinct clients")
    return [src["flats"][n] for n in names]


# ---------------------------------------------------------------- 单源单 λ
def math_check_lambda(src: dict[str, Any], spec: dict[str, Any], lam: float, tmp_dir: Path,
                      tol: dict[str, float], *, per_module: bool = False,
                      explicit_check: bool = False) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """返回 (记录, 逐模块误差或 None)。tmp_dir 只存放临时序列化文件（返回前删除）。"""
    U1 = src["flats"][spec["u1_upload"]]
    U2 = src["flats"][spec["u2_upload"]]
    c = X.construct_fp32(U1, U2, lam)
    A = X.serialize_pairs(c["A32"], tmp_dir / "A.safetensors", {"constructed": "verify_math", "lambda": repr(lam)})
    B = X.serialize_pairs(c["B32"], tmp_dir / "B.safetensors", {"constructed": "verify_math", "lambda": repr(lam)})
    rec = X.verify_constructed_uploads(U1, U2, lam, A["flat"], B["flat"], tol, per_module=per_module)
    normals = [src["flats"][n] for n in SHARED_NORMAL_FOR_JOINT]
    agg_u12 = X.server_aggregate([U1, U2] + normals)
    agg_ab = X.server_aggregate([A["flat"], B["flat"]] + normals)
    G = alg.to_pairs(src["G_flat"])
    diff = X.aggregate_difference(alg.to_pairs(agg_ab), alg.to_pairs(agg_u12), G, per_module=per_module)
    per_module_out = None
    if per_module:
        agg_pm = diff.pop("per_module")
        per_module_out = {
            "factor_sum": rec.pop("per_module"),
            "aggregate_abs_max": {m: {"P": v["P_abs_max"], "Q": v["Q_abs_max"]} for m, v in agg_pm.items()},
            "aggregate_diff_sq": {m: {"P": v["P_diff_sq"], "Q": v["Q_diff_sq"], "W": v.get("W_diff_sq")}
                                  for m, v in agg_pm.items()}}
    record: dict[str, Any] = {
        "lambda": lam, "modules": rec["modules"],
        "fp64_factor_sum": rec["fp64_factor_sum"], "fp32_factor_sum": rec["fp32_factor_sum"],
        "fp32_cast": c["fp32_cast"], "direct_formula": rec["direct_formula"],
        "gates": rec["gates"], "endpoints": rec["endpoints"],
        "aggregate_AB_vs_U12": diff,
        "serialized_sha256": {"A": A["sha256"], "B": B["sha256"]},
    }
    record["aggregate_gate"] = X.aggregate_equivalence_gate(diff, tol)
    record["pass"] = bool(rec["gates"]["pass"] and record["aggregate_gate"]["pass"])
    if explicit_check:
        explicit = X.aggregate_difference_explicit(alg.to_pairs(agg_ab), alg.to_pairs(agg_u12))
        record["crosscheck_explicit_effective_weight_rel"] = explicit["effective_weight_rel"]
        record["crosscheck_dense_over_explicit"] = (
            diff["effective_weight_rel"] / explicit["effective_weight_rel"]
            if explicit["effective_weight_rel"] else None)
    for path in (tmp_dir / "A.safetensors", tmp_dir / "B.safetensors"):
        path.unlink(missing_ok=True)
    return record, per_module_out


# ---------------------------------------------------------------- 负对照
def _must_fail(fn, *args) -> dict[str, Any]:
    try:
        fn(*args)
    except CheckpointError as error:
        text = str(error)
        start = text.find("[")
        return {"rejected": True,
                "failed_gates": text[start:text.find("]", start) + 1] if start >= 0 else text[:120]}
    return {"rejected": False, "failed_gates": None}


def negative_controls(src: dict[str, Any], spec: dict[str, Any], tmp_dir: Path, tol: dict[str, float]) -> dict[str, Any]:
    """三个必须被门拒绝的错误构造（证明门有鉴别力）。"""
    U1 = src["flats"][spec["u1_upload"]]
    U2 = src["flats"][spec["u2_upload"]]
    u1, u2 = alg.to_pairs(U1), alg.to_pairs(U2)
    lam = 0.25
    A64, B64 = X.construct_ab(u1, u2, lam)
    out: dict[str, Any] = {}
    # ① λ 错配：按 λ=0.25 构造，却声称 λ=0.30
    A = X.serialize_pairs(alg.to_fp32(A64), tmp_dir / "n1_A.safetensors")
    B = X.serialize_pairs(alg.to_fp32(B64), tmp_dir / "n1_B.safetensors")
    out["lambda_mismatch"] = _must_fail(X.verify_constructed_uploads, U1, U2, 0.30, A["flat"], B["flat"], tol)
    # ② P/Q 角色颠倒：A'=(P_A, Q_B)、B'=(P_B, Q_A)。因子和仍然成立——只有直接公式门能发现
    swapped = {m: (A64[m][0], B64[m][1]) for m in A64}
    other = {m: (B64[m][0], A64[m][1]) for m in A64}
    A = X.serialize_pairs(alg.to_fp32(swapped), tmp_dir / "n2_A.safetensors")
    B = X.serialize_pairs(alg.to_fp32(other), tmp_dir / "n2_B.safetensors")
    out["P_Q_role_swap"] = _must_fail(X.verify_constructed_uploads, U1, U2, lam, A["flat"], B["flat"], tol)
    # ③ A、B 使用不同 λ（0.20 与 0.30）：因和为 1.1·P_U1 + 0.9·P_U2
    A20, _ = X.construct_ab(u1, u2, 0.20)
    B30, _ = X.construct_ab(u2, u1, 0.30)       # 以 (U2, U1) 为输入时 λ=0.30 的 A 即 λ=0.30 的 B
    A = X.serialize_pairs(alg.to_fp32(A20), tmp_dir / "n3_A.safetensors")
    B = X.serialize_pairs(alg.to_fp32(B30), tmp_dir / "n3_B.safetensors")
    out["A_B_different_lambda"] = _must_fail(X.verify_constructed_uploads, U1, U2, 0.20, A["flat"], B["flat"], tol)
    for path in tmp_dir.glob("n*_*.safetensors"):
        path.unlink()
    return out


def _last_layer_modules(pairs: X.Pairs) -> list[str]:
    layers: dict[int, list[str]] = {}
    for stem in pairs:
        if ".layers." in stem:
            layers.setdefault(int(stem.split(".layers.")[1].split(".")[0]), []).append(stem)
    return sorted(layers[max(layers)])


def numerical_rank(pairs: X.Pairs, stems: list[str]) -> dict[str, Any]:
    """有效矩阵 s·Q·P 的数值秩（SVD；σ_9/σ_1 ≪ 1 即秩 ≤ 8）。"""
    out = {}
    for stem in stems:
        w = pairs[stem][1].double() @ pairs[stem][0].double()
        singular = torch.linalg.svdvals(w)
        top = float(singular[0])
        out[stem] = {"sigma_1": top, "sigma_9_over_sigma_1": float(singular[8] / top) if top > 0 else 0.0,
                     "numerical_rank_le_8": bool(float(singular[8]) <= 1e-12 * max(top, 1e-300))}
    return out


def _median(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: sorted(r[k] for r in rows)[len(rows) // 2] for k in rows[0]}


# ---------------------------------------------------------------- 单源
def run_source(spec: dict[str, Any], cfg_all: dict[str, Any], *, tmp_root: Path) -> dict[str, Any]:
    src = load_source_round(spec)
    replay = replay_check(src)
    tol = numerical_tolerances(cfg_all["design"])
    grid = lambda_grid(cfg_all["design"])
    main_name = cfg_all["run"]["math_check_sources"][0]["name"]
    is_main = spec["name"] == main_name
    tmp = tmp_root / spec["name"]
    tmp.mkdir(parents=True, exist_ok=True)
    G = alg.to_pairs(src["G_flat"])
    scales = {"U1_proxy": X.update_scales(alg.to_pairs(src["flats"][spec["u1_upload"]]), G),
              "U2_proxy": X.update_scales(alg.to_pairs(src["flats"][spec["u2_upload"]]), G),
              "normal_median": _median([X.update_scales(alg.to_pairs(src["flats"][n]), G)
                                        for n in SHARED_NORMAL_FOR_JOINT])}
    per_lambda, modules_out = [], []
    for lam in grid:
        rec, pm = math_check_lambda(src, spec, lam, tmp, tol, per_module=is_main or lam in (0.0, 0.5),
                                    explicit_check=is_main and lam in (0.0, 0.5))
        per_lambda.append(rec)
        if pm is not None:
            modules_out.append({"source": spec["name"], "lambda": lam, **pm})
        if is_main:
            print(f"[verify_math] {spec['name']} λ={lam:.2f} fp64={rec['fp64_factor_sum']['P_rel']:.1e} "
                  f"fp32={rec['fp32_factor_sum']['max_rel']:.2e} "
                  f"agg={_fmt(rec['aggregate_AB_vs_U12']['server_aggregate_rel'])} pass={rec['pass']}", flush=True)
    rank, controls = {}, {}
    if is_main:
        A64, _ = X.construct_ab(alg.to_pairs(src["flats"][spec["u1_upload"]]),
                                alg.to_pairs(src["flats"][spec["u2_upload"]]), 0.5)
        rank = numerical_rank(A64, _last_layer_modules(A64))
        controls = negative_controls(src, spec, tmp, tol)
    for path in tmp.glob("*"):
        path.unlink()
    tmp.rmdir()
    return ({"source": {"name": spec["name"], "series": spec["series"], "round": spec["round"],
                        "G_sha256": src["G_sha256"], "U1_proxy": spec["u1_upload"], "U2_proxy": spec["u2_upload"],
                        "upload_sha256": {n: m["sha256"] for n, m in src["metas"].items()},
                        "consumed_records_per_upload": {n: len(m["consumed_sample_ids"]) for n, m in src["metas"].items()}},
             "replay_bitwise_equal_historical_aggregate": replay["bitwise_equal_historical_aggregate"],
             "historical_aggregate_sha256": replay["historical_aggregate_sha256"],
             "update_scales_of_inputs": scales, "per_lambda": per_lambda,
             "negative_controls": controls, "numerical_rank_last_layer_lambda_0.5": rank}, modules_out)


def _worker(job: tuple) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spec, cfg_all, tmp_root, threads = job
    torch.set_num_threads(int(threads))
    return run_source(spec, cfg_all, tmp_root=Path(tmp_root))


# ---------------------------------------------------------------- 总入口
def run_math_check(cfg_all: dict[str, Any], *, tmp_root: Path, out_path: Path | None = None,
                   workers: int = 1) -> dict[str, Any]:
    """完整真实张量验证 → 证据 JSON（+ 逐模块误差 JSONL.GZ）。"""
    t0 = time.time()
    grid = lambda_grid(cfg_all["design"])
    tol = numerical_tolerances(cfg_all["design"])
    specs = cfg_all["run"]["math_check_sources"]
    threads = max(1, int(cfg_all["run"]["runtime"]["cpu_threads"]) // max(1, workers))
    jobs = [(spec, cfg_all, str(tmp_root), threads) for spec in specs]
    results, modules = [], []
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res, mods in pool.map(_worker, jobs):
                results.append(res)
                modules.extend(mods)
    else:
        for job in jobs:
            res, mods = _worker(job)
            results.append(res)
            modules.extend(mods)
    rows = [dict(rec, source=r["source"]["name"]) for r in results for rec in r["per_lambda"]]

    def worst(values: list[Any]) -> float | None:
        vals = [v for v in values if v is not None]
        return max(vals) if vals else None

    at0 = [r for r in rows if r["lambda"] == 0.0]
    at5 = [r for r in rows if r["lambda"] == 0.5]
    cross = [r["crosscheck_dense_over_explicit"] for r in rows if "crosscheck_dense_over_explicit" in r]
    ranks = [v for r in results for v in r["numerical_rank_last_layer_lambda_0.5"].values()]
    gates = {
        "fp64_factor_sum_rel_max": tol["fp64_factor_sum_rel_max"],
        "fp64_worst": worst([max(r["fp64_factor_sum"]["P_rel"], r["fp64_factor_sum"]["Q_rel"]) for r in rows]),
        "fp32_factor_sum_rel_max": tol["fp32_factor_sum_rel_max"],
        "fp32_worst": worst([r["fp32_factor_sum"]["max_rel"] for r in rows]),
        "server_aggregate_rel_max": tol["server_aggregate_rel_max"],
        "aggregate_worst": worst([r["aggregate_AB_vs_U12"]["server_aggregate_rel"] for r in rows]),
        "effective_update_rel_max": tol["effective_update_rel_max"],
        "direct_formula_half_ulp": X.FP32_HALF_ULP,
        "direct_formula_worst": worst([max(v["max_rel_vs_formula"] for v in r["direct_formula"].values()) for r in rows]),
        "effective_weight_rel_worst": worst([r["aggregate_AB_vs_U12"]["effective_weight_rel"] for r in rows]),
        "effective_update_rel_worst": worst([r["aggregate_AB_vs_U12"]["effective_update_rel"] for r in rows]),
        "factor_update_rel_worst": worst([v for r in rows for v in r["aggregate_AB_vs_U12"]["update_rel"].values()]),
        "lambda0_bitwise_identical_all_sources": len(at0) == len(results) and
        all(r["aggregate_AB_vs_U12"]["bitwise_identical"] for r in at0),
        "lambda_0_5_A_equals_B_all_sources": len(at5) == len(results) and all(r["endpoints"]["A_equals_B"] for r in at5),
        "replay_bitwise_all_sources": all(r["replay_bitwise_equal_historical_aggregate"] for r in results),
        "negative_controls_all_rejected": bool(results[0]["negative_controls"]) and
        all(c["rejected"] for c in results[0]["negative_controls"].values()),
        "crosscheck_dense_vs_explicit_max_rel_dev": max(abs(v - 1.0) for v in cross if v is not None) if cross else None,
        "numerical_rank_le_8_last_layer": all(v["numerical_rank_le_8"] for v in ranks) if ranks else None,
        "per_module_report_rows": len(modules),
    }
    gates["pass"] = bool(
        gates["fp64_worst"] is not None and gates["fp64_worst"] <= tol["fp64_factor_sum_rel_max"] and
        gates["fp32_worst"] is not None and gates["fp32_worst"] <= tol["fp32_factor_sum_rel_max"] and
        gates["aggregate_worst"] is not None and gates["aggregate_worst"] <= tol["server_aggregate_rel_max"] and
        gates["effective_update_rel_worst"] is not None and
        gates["effective_update_rel_worst"] <= tol["effective_update_rel_max"] and
        gates["direct_formula_worst"] is not None and gates["direct_formula_worst"] <= X.FP32_HALF_ULP * (1 + 1e-9) + 1e-300 and
        gates["lambda0_bitwise_identical_all_sources"] and gates["lambda_0_5_A_equals_B_all_sources"] and
        gates["replay_bitwise_all_sources"] and gates["negative_controls_all_rejected"] and
        len(modules) > 0 and all(r["pass"] for r in rows))
    out = {
        "kind": "e11_task2_u12_ab_p1_real_tensor_math_check", "version": 1,
        "scope_statement": SCOPE_STATEMENT,
        "definitions_from_code": {
            "P": "peft lora_A.weight (r, d_in)", "Q": "peft lora_B.weight (d_out, r)",
            "W": "W0 + s*Q@P, s = alpha/r = 2",
            "construction": "P_A=(1-l)P_U1+lP_U2; P_B=lP_U1+(1-l)P_U2; Q likewise; fp64; "
                            "one lambda for all modules and factors",
            "fedavg": "src.fed.aggregate.fedavg: per tensor (P and Q separately) FP64 weighted sum -> cast back "
                      "to FP32; equal weights 0.1",
            "serialization": "safetensors save/load with exact roundtrip assert (src.io.atomic_tensors)",
            "server_aggregate_rel": "||agg_AB - agg_U12||_F / ||agg_U12||_F over all modules, P and Q separately "
                                    "(max of the two); GATED <= 1e-5 (Q3)",
            "effective_weight_rel": "||s(QxPx - QyPy)||_F / ||s QyPy||_F (dense exact path); reported",
            "effective_update_rel": "same numerator over ||s(QyPy - QgPg)||_F (FP64 dense path); GATED <= 1e-5 (Q6)"},
        "git": _git_head(), "config_hashes": cfg_all["hashes"],
        "lambda_grid": grid, "n_sources": len(results), "n_lambda": len(grid), "n_checks": len(rows),
        "sources": results, "gates": gates,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        gz_path = out_path.with_name(out_path.stem + "_per_module.jsonl.gz")
        module_order = sorted(modules[0]["factor_sum"]) if modules else []
        with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "module_order", "modules": module_order}, ensure_ascii=False) + "\n")
            for m in modules:
                handle.write(json.dumps(m, ensure_ascii=False) + "\n")
    return out
