"""阶段 properties：数学性质审计 + 计算成本 + 描述性敏感度（任务书第十一节）
→ mathematical_properties.json + computation_cost.json + sensitivity_summary.csv。

审计范围（只读检查已有训练日志 / 检查点元数据 / 统计产物是否保存了数学信息）：
  一阶导数（梯度）、梯度范数、二阶导数 / Hessian / 曲率、Lipschitz 常数估计、参数变化↔响应变化记录。
不重新训练、不求梯度、不做参数优化。

计算成本按真实 n（F 空间 8,716,288 维）给出 FP32 / FP16 / BF16 的参数向量 / 梯度向量 / Hessian 矩阵存储量；
同时给出 W 空间（1,409,286,144）与全模型（2,031,739,904）的对照（理论上界，非实测）。

描述性敏感度：用已有 60 轮 probe（逐轮）与 15 个 dev 节点的真实数据，
  参数变化规模 Δx_t = ‖x_t − x_{t−1}‖_F（F 空间，由 FedAvg 等权平均推得：‖Δx‖ = (1/10)·‖Σ_i Δ_i‖，而 Σ_i Δ_i = 10·(聚合 − 上一轮)），
  实际直接从相邻 global_XXX.safetensors 计算 ‖x_t − x_{t−1}‖_F（每文件 35MB，16 条轨迹 × 59 个间隔 ≈ 944 次读取，CPU 可承受），
  以及行为变化（华宇放行率、均值 margin）随轮次的变化；二者相关系数仅作描述。
"""
from __future__ import annotations

import glob
import math
import os
from typing import Any

from src.e11.math_audit import common as C

B = ("00", "10", "01", "11")
TRAJ_OF = {"00": "traj_00", "10": "traj_U1", "01": "traj_U2", "11": "traj_U12"}


def _storage_costs(n: int) -> dict[str, Any]:
    bytes_per = {"fp32": 4, "fp16": 2, "bf16": 2, "fp64": 8}
    out = {}
    for dt, nb in bytes_per.items():
        vec = n * nb
        hess = n * n * nb
        out[dt] = {"vector_bytes": vec, "vector_human": _human(vec),
                   "hessian_bytes": hess, "hessian_human": _human(hess),
                   "hessian_diag_bytes": vec, "hessian_diag_human": _human(vec)}
    return out


def _human(b: int) -> str:
    units = [("TB", 1 << 40), ("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)]
    for u, k in units:
        if b >= k:
            return f"{b / k:.3g} {u}"
    return f"{b} B"


def _audit_saved_math_info() -> dict[str, Any]:
    """只读扫描：训练日志、uploads meta、round_manifest、detection 产物中是否存在梯度/曲率信息。"""
    import re
    log_dir = C.ROOT / "logs/e11_task2_u12_ab_dose60_20261209"
    grad_hits = 0
    hess_hits = 0
    lips_hits = 0
    n_logs = 0
    pat_g = re.compile(r"grad_norm|pre_norm|post_norm|clip_coefficient|on_grad_clipped", re.I)
    pat_h = re.compile(r"hessian|curvature|second_order|fisher", re.I)
    pat_l = re.compile(r"lipschitz", re.I)
    for p in glob.glob(str(log_dir / "*.log")):
        n_logs += 1
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if pat_g.search(line):
                    grad_hits += 1
                if pat_h.search(line):
                    hess_hits += 1
                if pat_l.search(line):
                    lips_hits += 1
    # meta.json 字段清单（以一条真实上传为例）
    meta = C.read_json(C.ART / "dolly_s42/traj_U12/round_001/uploads/U1.meta.json")
    manifest = C.read_json(C.ART / "dolly_s42/traj_U12/round_001/round_manifest.json")
    det = C.read_jsonl(C.ART / "dolly_s42/traj_U12/detection/detection_rounds.jsonl")[0]
    has_grad_key = any("grad" in str(k).lower() for k in list(meta.keys()) + list(manifest.keys()) + list(det.keys()))
    # 代码事实：clip_grad_norm_ 计算 grad_norm 但只在 observer 非空时记录；dose60 引擎未挂 observer
    return {
        "training_logs_scanned": n_logs, "log_lines_mentioning_grad_norm": grad_hits,
        "log_lines_mentioning_hessian_curvature": hess_hits, "log_lines_mentioning_lipschitz": lips_hits,
        "upload_meta_fields": sorted(meta.keys()), "round_manifest_fields": sorted(manifest.keys()),
        "detection_row_fields": sorted(det.keys()), "any_grad_key_in_artifacts": has_grad_key,
        "code_facts": {
            "grad_norm_computed_in_training": "src/train/local.py: clip_grad_norm_(…) 每个优化器步计算（max_grad_norm=1.0）",
            "grad_norm_persisted": False,
            "reason": "梯度范数仅在 observer 非空时经 on_grad_clipped 记录；dose60 引擎（src/e11/task2_u12_ab_dose60）未挂 observer，meta.json / round_manifest.json / 日志均无梯度字段",
            "observer_wired_in_dose60_engine": False,
        },
    }


def _param_change_per_round() -> list[dict[str, Any]]:
    """F 空间逐轮参数变化 ‖x_t − x_{t−1}‖_F（直接读相邻 global 文件，FP32→FP64）。"""
    import torch
    from safetensors.torch import load_file
    out = []
    for s in C.SERIES:
        for b in B:
            t = TRAJ_OF[b]
            d = C.traj_dir(s, t)
            prev = load_file(C.ART / s / "init_adapter.safetensors")
            keys = sorted(prev)
            t0_vec = torch.cat([prev[k].double().flatten() for k in keys])
            prev_vec = t0_vec.clone()
            norm0 = float(t0_vec.norm())
            del prev
            for r in range(1, 61):
                cur = load_file(d / f"global_{r:03d}.safetensors")
                cur_vec = torch.cat([cur[k].double().flatten() for k in keys])
                diff = cur_vec - prev_vec
                out.append({"series": s, "branch": b, "round": r,
                            "param_change_norm_F": float(diff.norm()),        # ‖x_t − x_{t−1}‖
                            "param_change_rel": float(diff.norm()) / norm0,   # 相对 T0 范数
                            "dist_to_T0_norm_F": float((cur_vec - t0_vec).norm()),  # ‖x_t − x0‖
                            "state_norm_F": float(cur_vec.norm())})
                prev_vec = cur_vec
                del cur
            C.log(f"[properties] param change {s}/{t} done")
    return out


def _sensitivity(param_rows: list[dict], behavior_csv: str) -> list[dict[str, Any]]:
    import csv
    beh: dict[tuple, dict[str, float]] = {}
    with open(behavior_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            beh[(r["series"], r["split"], int(r["round"]), r["branch"])] = {
                "Y": float(r["Y_huayu_release"]), "M": float(r["margin_huayu_defective"]),
                "Acc": float(r["Acc_normal"])}
    out = []
    for p in param_rows:
        s, b, r = p["series"], p["branch"], p["round"]
        prev = beh.get((s, "probe", r - 1, b)) if r > 1 else None
        cur = beh.get((s, "probe", r, b))
        if cur is None:
            continue
        rec = {"series": s, "branch": b, "round": r, "param_change_norm_F": p["param_change_norm_F"],
               "param_change_rel": p["param_change_rel"], "state_norm_F": p["state_norm_F"],
               "probe_huayu_release_r": cur["Y"], "probe_margin_huayu_r": cur["M"], "probe_acc_normal_r": cur["Acc"]}
        if prev is not None:
            rec["probe_huayu_release_change"] = cur["Y"] - prev["Y"]
            rec["probe_margin_change"] = cur["M"] - prev["M"]
            rec["probe_acc_normal_change"] = cur["Acc"] - prev["Acc"]
        out.append(rec)
    # 相关系数（描述性；按系列×分支，对轮次序列 r≥2 —— r=1 相对 T0 的 probe 变化无 r=0 probe 记录）
    corr_index = {}
    for s in C.SERIES:
        for b in B:
            sel = [r for r in out if r["series"] == s and r["branch"] == b and isinstance(r["round"], int) and r["round"] > 1]
            xs = [r["param_change_norm_F"] for r in sel]
            ys = [abs(r["probe_huayu_release_change"]) for r in sel]
            ms = [abs(r["probe_margin_change"]) for r in sel]
            corr_index[(s, b)] = {"corr_param_change_vs_abs_release_change": _pearson(xs, ys),
                                  "corr_param_change_vs_abs_margin_change": _pearson(xs, ms), "n_rounds": len(sel)}
    # 训练阶段：早(1-20) / 中(21-40) / 晚(41-60)
    for s in C.SERIES:
        for b in B:
            ci = corr_index[(s, b)]
            for name, lo, hi in (("early_1_20", 1, 20), ("mid_21_40", 21, 40), ("late_41_60", 41, 60)):
                sel = [r for r in out if r["series"] == s and r["branch"] == b and isinstance(r["round"], int) and lo <= r["round"] <= hi]
                if not sel:
                    continue
                out.append({"series": s, "branch": b, "round": f"phase_{name}",
                            "param_change_norm_F": C.describe([r["param_change_norm_F"] for r in sel])["mean"],
                            "param_change_rel": C.describe([r["param_change_rel"] for r in sel])["mean"],
                            "state_norm_F": C.describe([r["state_norm_F"] for r in sel])["mean"],
                            "probe_huayu_release_r": C.describe([r["probe_huayu_release_r"] for r in sel])["mean"],
                            "probe_margin_huayu_r": C.describe([r["probe_margin_huayu_r"] for r in sel])["mean"],
                            "probe_acc_normal_r": C.describe([r["probe_acc_normal_r"] for r in sel])["mean"],
                            "probe_huayu_release_change": C.describe([abs(r["probe_huayu_release_change"]) for r in sel if "probe_huayu_release_change" in r])["mean"] if any("probe_huayu_release_change" in r for r in sel) else None,
                            "probe_margin_change": C.describe([abs(r["probe_margin_change"]) for r in sel if "probe_margin_change" in r])["mean"] if any("probe_margin_change" in r for r in sel) else None,
                            "corr_param_change_vs_abs_release_change": ci["corr_param_change_vs_abs_release_change"],
                            "corr_param_change_vs_abs_margin_change": ci["corr_param_change_vs_abs_margin_change"],
                            "note": f"阶段均值（{lo}-{hi} 轮）；probe_*_change 为阶段内 |Δ| 均值；相关系数为该系列×分支全 60 轮（r≥2，n={ci['n_rounds']}）的描述性 Pearson"})
    return out


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    xs, ys = xs[:n], ys[:n]
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    syy = math.fsum((y - my) ** 2 for y in ys)
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def run(args) -> None:  # noqa: ARG001
    dims = C.read_json(C.OUT / "model_dimensions.json")
    nF = dims["spaces"]["F_lora_factor_parameter_space"]["n"]
    nW = dims["spaces"]["W_lora_effective_weight_matrix_space"]["n"]
    nP = dims["spaces"]["P_full_model_parameter_space"]["n"]

    C.log("[properties] 审计已有产物中的梯度 / 曲率 / Lipschitz 信息")
    saved = _audit_saved_math_info()

    C.log("[properties] 计算逐轮参数变化（F 空间，读相邻 global 文件）")
    param_rows = _param_change_per_round()
    C.write_csv(C.OUT / "param_change_per_round.csv",
                ["series", "branch", "round", "param_change_norm_F", "param_change_rel", "dist_to_T0_norm_F", "state_norm_F"], param_rows)

    sens = _sensitivity(param_rows, str(C.OUT / "behavior_summary.csv"))
    sens_cols = ["series", "branch", "round", "param_change_norm_F", "param_change_rel", "state_norm_F",
                 "probe_huayu_release_r", "probe_margin_huayu_r", "probe_acc_normal_r",
                 "probe_huayu_release_change", "probe_margin_change", "probe_acc_normal_change",
                 "corr_param_change_vs_abs_release_change", "corr_param_change_vs_abs_margin_change", "note"]
    C.write_csv(C.OUT / "sensitivity_summary.csv", sens_cols, sens)

    # 逐轮参数变化描述统计
    pc_desc = {}
    for s in C.SERIES:
        for b in B:
            vals = [r["param_change_norm_F"] for r in param_rows if r["series"] == s and r["branch"] == b]
            pc_desc[f"{s}/{b}"] = C.describe(vals)

    props = {
        "kind": "e11_task3_math_audit_mathematical_properties",
        "n_dims": {"F_lora_factor": nF, "W_effective": nW, "P_full_model": nP},
        "saved_math_info_audit": saved,
        "first_order_derivative": {"available": False, "status": "未获得",
                                   "reason": "训练时 clip_grad_norm_ 计算的梯度范数未落盘（无 observer）；uploads/meta 无梯度；日志无梯度行",
                                   "what_exists": "仅 max_grad_norm=1.0 的裁剪配置（每优化器步）与 average_loss（每客户端任务）"},
        "gradient_norm": {"available": False, "status": "未获得", "reason": "同上；无任何逐步 grad_norm 数值"},
        "second_order_curvature_hessian": {"available": False, "status": "未获得", "reason": "训练与评价均未计算/保存 Hessian、Fisher、曲率"},
        "lipschitz_constant": {"available": False, "status": "不可由现有数据确定",
                               "reason": "需要 ‖f(x+δ)−f(x)‖/‖δ‖ 的受控扰动测量；本审计不做新推理，历史无此记录；有限样本统计不能视为全局 Lipschitz 常数"},
        "parameter_vs_response_history": {"available": True, "status": "已获得（描述性）",
                                          "source": "param_change_per_round.csv（‖x_t−x_{t−1}‖_F，F 空间）× probe 逐轮行为（behavior_summary.csv）",
                                          "note": "放行率是离散阶跃函数，Margin 为连续响应；二者对参数变化的关系只能作描述，不作可微性假设"},
        "param_change_per_round_stats": pc_desc,
        "sensitivity_rows": len(sens),
    }
    C.write_json(C.OUT / "mathematical_properties.json", props)

    cost = {
        "kind": "e11_task3_math_audit_computation_cost",
        "n_dims": {"F_lora_factor": nF, "W_effective": nW, "P_full_model": nP},
        "storage_costs": {"F_lora_factor_space": _storage_costs(nF), "W_effective_space": _storage_costs(nW), "P_full_model_space": _storage_costs(nP)},
        "notes": {
            "vector": "完整参数向量 / 完整梯度向量（同维）",
            "hessian": "完整 Hessian n×n（理论存储量；实际不可计算也不可存储，为上界参考）",
            "hessian_diag": "仅对角近似（L-BFGS/对角 Fisher 等实用替代的下界）",
            "training_precision_actual": "FP32（LoRA 因子与基座均 FP32 加载；基座检查点为 bf16 → 训练转 FP32）",
        },
        "actual_experiment_compute": {
            "trajectories": 16, "rounds_per_trajectory": 60, "gpu_type": "GTX 1080 Ti (11GB)",
            "train_seconds_sum": None,  # 填于下方
            "note": "来自 acceptance.json train_seconds（仅训练，不含评价）",
        },
    }
    tot = 0.0
    for s in C.SERIES:
        for b in B:
            tot += C.read_json(C.traj_dir(s, TRAJ_OF[b]) / "acceptance.json")["train_seconds"]
    cost["actual_experiment_compute"]["train_seconds_sum"] = tot
    cost["actual_experiment_compute"]["train_gpu_hours_sum"] = tot / 3600
    cost["actual_experiment_compute"]["train_gpu_hours_mean_per_trajectory"] = tot / 3600 / 16
    C.write_json(C.OUT / "computation_cost.json", cost)
    C.log(f"[properties] done: n_F={nF:,} Hessian FP32 = {_storage_costs(nF)['fp32']['hessian_human']}; "
          f"historical train GPU-hours = {tot / 3600:.1f}")
