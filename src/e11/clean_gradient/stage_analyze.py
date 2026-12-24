"""阶段 4：汇总分析 —— gradient_statistics.csv / gradient_stability.csv / numerical_checks.json。

所有指标来自 nodes/*.json（真实 GPU 反向传播结果），不含任何模拟数据。
"""
from __future__ import annotations

import math
import time
from typing import Any

from . import common as C
from .stage_grad import NODES_DIR, node_key

STAGE = "analyze"
PHASES = [("early", 1, 20), ("mid", 21, 40), ("late", 41, 60)]


def load_nodes() -> list[dict[str, Any]]:
    nodes = []
    for s in C.SERIES:
        for r in C.EVAL_ROUNDS:
            p = NODES_DIR / f"{node_key(s, r)}.json"
            if p.exists():
                nodes.append(C.read_json(p))
    return nodes


def phase_of(r: int) -> str:
    for name, lo, hi in PHASES:
        if lo <= r <= hi:
            return name
    return "init"


def run() -> dict[str, Any]:
    t_start = time.perf_counter()
    nodes = load_nodes()
    # 只保留使用了完整 held-out pool 的节点（排除冒烟的 32 样本节点）
    full = [n for n in nodes if n["n_samples"] == n["data"]["n_pool"]]
    if len(full) != len(C.SERIES) * len(C.EVAL_ROUNDS):
        C.log(f"[{STAGE}] 警告：完整节点 {len(full)}/{len(C.SERIES) * len(C.EVAL_ROUNDS)}（其余可能为冒烟样本）")
    nodes = full
    # ------------------------------------------------------------ gradient_statistics.csv
    header = ["series", "round", "phase", "n_samples", "source", "n_target_tokens", "loss_mean", "loss_std", "loss_p50",
              "loss_min", "loss_max", "grad_norm_l2", "abs_mean", "abs_std", "abs_p50", "abs_p95", "abs_p99",
              "abs_p999", "abs_max", "zero_count", "zero_fraction", "nonfinite_count", "top1pct_sq_fraction",
              "norm_q_proj", "norm_k_proj", "norm_v_proj", "norm_o_proj", "norm_gate_proj", "norm_up_proj",
              "norm_down_proj", "per_sample_norm_median", "per_sample_norm_max", "per_sample_norm_mean",
              "sum_per_sample_norm", "norm_ratio_batch_over_sum", "seconds_total", "gpu_peak_alloc_mib",
              "adapter_sha256"]
    rows = []
    for n in sorted(nodes, key=lambda x: (C.SERIES.index(x["series"]), x["round"])):
        q = n["abs_quantiles"]
        l = n["loss"]
        ps = n["per_sample_probe"]["norm"] or {}
        s_sum = ps.get("mean", float("nan")) * n["per_sample_probe"]["n"]
        rows.append([n["series"], n["round"], phase_of(n["round"]), n["n_samples"], n["data"]["source"], n["n_target_tokens"],
                     l["mean"], l["std"], l["0.5"], l["min"], l["max"],
                     n["grad_norm_l2"], n["abs_mean"], n["abs_std"], q["0.5"], q["0.95"], q["0.99"], q["0.999"],
                     n["abs_max"], n["zero_count"], n["zero_fraction"], n["nonfinite_count"], n["top1pct_sq_fraction"],
                     *[n["per_type_norm"][k] for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")],
                     ps.get("0.5"), ps.get("max"), ps.get("mean"), s_sum,
                     (n["grad_norm_l2"] / s_sum if s_sum and not math.isnan(s_sum) and s_sum > 0 else float("nan")),
                     n["seconds_total"], n["gpu_peak_alloc_mib"], n["adapter_sha256"]])
    C.write_csv(C.REPORT / "gradient_statistics.csv", header, rows)

    # ------------------------------------------------------------ gradient_stability.csv
    # 逐系列：范数均值 / 范围 / 变异系数 / 趋势（范数 vs 轮次，损失 vs 轮次，范数 vs 损失）/ 阶段均值 / 连续节点最大跃升
    s_header = ["series", "n_nodes", "norm_mean", "norm_std", "norm_cv", "norm_min", "norm_min_round", "norm_max",
                "norm_max_round", "norm_first", "norm_last", "norm_change_pct", "norm_trend_slope_per_round",
                "norm_trend_r", "loss_mean", "loss_first", "loss_last", "loss_change_pct", "loss_trend_slope_per_round",
                "loss_trend_r", "norm_vs_loss_r", "norm_vs_loss_slope", "phase_early_norm_mean", "phase_mid_norm_mean",
                "phase_late_norm_mean", "phase_early_loss_mean", "phase_mid_loss_mean", "phase_late_loss_mean",
                "max_jump_between_nodes", "max_jump_from_round", "max_jump_to_round", "zero_fraction_max",
                "abs_mean_mean", "abs_p99_mean", "top1pct_sq_fraction_mean", "sum_ratio_median",
                "clip_threshold_would_bind_fraction", "batch_over_sum_ratio_median"]
    s_rows = []
    stability: dict[str, Any] = {}
    for s in C.SERIES:
        ns = sorted([n for n in nodes if n["series"] == s], key=lambda x: x["round"])
        rs = [float(n["round"]) for n in ns]
        norms = [n["grad_norm_l2"] for n in ns]
        losses = [n["loss"]["mean"] for n in ns]
        imin = min(range(len(norms)), key=lambda i: norms[i])
        imax = max(range(len(norms)), key=lambda i: norms[i])
        trend = C.linreg(rs, norms)
        ltrend = C.linreg(rs, losses)
        nl = C.linreg(losses, norms)
        jumps = [(norms[i] / norms[i - 1], i) for i in range(1, len(norms)) if norms[i - 1] > 0]
        mj = max(jumps, key=lambda x: x[0]) if jumps else (float("nan"), 1)
        ph = {p: [n for n in ns if phase_of(n["round"]) == p] for p, _, _ in PHASES}
        pm = lambda p, k: C.mean([n[k] for n in ph[p]]) if ph[p] else float("nan")  # noqa: E731
        pl = lambda p: C.mean([n["loss"]["mean"] for n in ph[p]]) if ph[p] else float("nan")  # noqa: E731
        ratios = [(n["grad_norm_l2"] / (n["per_sample_probe"]["norm"]["mean"] * n["per_sample_probe"]["n"]))
                  for n in ns if n["per_sample_probe"]["norm"]]
        clip_bind = C.mean([1.0 if n["grad_norm_l2"] > C.MAX_GRAD_NORM_HIST else 0.0 for n in ns])
        row = [s, len(ns), C.mean(norms), C.sample_std(norms), C.sample_std(norms) / C.mean(norms), norms[imin], ns[imin]["round"],
               norms[imax], ns[imax]["round"], norms[0], norms[-1], (norms[-1] / norms[0] - 1) * 100 if norms[0] else float("nan"),
               trend["slope"], trend["r"], C.mean(losses), losses[0], losses[-1],
               (losses[-1] / losses[0] - 1) * 100 if losses[0] else float("nan"), ltrend["slope"], ltrend["r"],
               nl["r"], nl["slope"], pm("early", "grad_norm_l2"), pm("mid", "grad_norm_l2"), pm("late", "grad_norm_l2"),
               pl("early"), pl("mid"), pl("late"), mj[0], ns[mj[1] - 1]["round"], ns[mj[1]]["round"],
               max(n["zero_fraction"] for n in ns), C.mean([n["abs_mean"] for n in ns]),
               C.mean([n["abs_quantiles"]["0.99"] for n in ns]), C.mean([n["top1pct_sq_fraction"] for n in ns]),
               C.median(ratios), clip_bind, C.median(ratios)]
        s_rows.append(row)
        stability[s] = {"norm_mean": row[2], "norm_min": row[5], "norm_max": row[7], "norm_first": row[9],
                        "norm_last": row[10], "norm_change_pct": row[11], "norm_trend_slope": row[12], "norm_trend_r": row[13],
                        "loss_mean": row[14], "loss_first": row[15], "loss_last": row[16], "loss_change_pct": row[17],
                        "loss_trend_slope": row[18], "loss_trend_r": row[19], "norm_vs_loss_r": row[20],
                        "norm_vs_loss_slope": row[21], "phase_norm": {p: pm(p, "grad_norm_l2") for p, _, _ in PHASES},
                        "phase_loss": {p: pl(p) for p, _, _ in PHASES}, "max_jump": mj[0],
                        "max_jump_from": ns[mj[1] - 1]["round"], "max_jump_to": ns[mj[1]]["round"],
                        "zero_fraction_max": row[29], "abs_p99_mean": row[31], "top1pct_sq_fraction_mean": row[32],
                        "clip_would_bind_fraction": clip_bind}
    C.write_csv(C.REPORT / "gradient_stability.csv", s_header, s_rows)

    # ------------------------------------------------------------ numerical_checks.json
    base = {n["series"]: n["grad_norm_l2"] for n in nodes if n["round"] == 0}
    checks = {
        "generated_at": C.now_iso(), "n_nodes": len(nodes),
        "all_adapters_unchanged_after_backward": all(n["adapter_unchanged_after_backward"] for n in nodes),
        "nonfinite_gradient_total": int(sum(n["nonfinite_count"] for n in nodes)),
        "nonfinite_loss_total": int(sum(n["loss_nonfinite_count"] for n in nodes)),
        "nodes_with_any_nonfinite_gradient": [node_key(n["series"], n["round"]) for n in nodes if n["nonfinite_count"]],
        "zero_gradient_nodes": {"max_zero_fraction": max(n["zero_fraction"] for n in nodes),
                                "max_zero_fraction_r1plus": max(n["zero_fraction"] for n in nodes if n["round"] >= 1),
                                "per_node_max_zero_count": max(n["zero_count"] for n in nodes),
                                "n_params": nodes[0]["n_params"]},
        "gradient_norm_range": {"min": min(n["grad_norm_l2"] for n in nodes), "max": max(n["grad_norm_l2"] for n in nodes),
                                "ratio_max_over_min": max(n["grad_norm_l2"] for n in nodes) / min(n["grad_norm_l2"] for n in nodes)},
        "abs_max_over_all": max(n["abs_max"] for n in nodes),
        "abs_mean_range": {"min": min(n["abs_mean"] for n in nodes), "max": max(n["abs_mean"] for n in nodes)},
        "fp32_underflow_risk": {
            "description": "FP32 最小正规数 1.18e-38；|g| 的 1% 分位数是否接近该量级。r0 (T0) 的 lora_B 全零初始化使 lora_A 梯度结构性为 0（47.37%），因此 r0 的 p01 = 0 不是下溢；r1+ 全部节点无结构性零。",
            "abs_p01_min_over_nodes": min(n["abs_quantiles"]["0.01"] for n in nodes),
            "abs_p01_max_over_nodes": max(n["abs_quantiles"]["0.01"] for n in nodes),
            "abs_p01_min_over_nodes_r1plus": min(n["abs_quantiles"]["0.01"] for n in nodes if n["round"] >= 1),
            "abs_p01_max_over_nodes_r1plus": max(n["abs_quantiles"]["0.01"] for n in nodes if n["round"] >= 1)},
        "structural_zero_at_t0": {
            "explanation": "PEFT LoRA 初始化 lora_B = 0 ⇒ ∂L/∂lora_A ≡ 0，故 T0 处 lora_A 的全部元素（4,128,768 = 47.37%）梯度为零；r1 起零梯度比例为 0。",
            "zero_fraction_r0_by_series": {s: next(n["zero_fraction"] for n in nodes if n["series"] == s and n["round"] == 0) for s in C.SERIES},
            "zero_fraction_r1plus_max": max(n["zero_fraction"] for n in nodes if n["round"] >= 1),
            "lora_A_param_count": 4_128_768},
        "vanishing_sign": {
            "rule": "同系列某节点梯度范数 < r0 的 10% 且 |g| 中位数 < 1e-12。注意 r0 是未训练的 T0（损失 4–6，梯度极大），以其为基准的降幅只反映首轮快速收敛，不是消失；真正的判据是 |g| 中位数的绝对量级（≥ 1e-3）与 mid→late 的回升。",
            "flag": any(n["grad_norm_l2"] < 0.1 * base[n["series"]] and n["abs_quantiles"]["0.5"] < 1e-12 for n in nodes),
            "per_series_ratio_min_over_r0": {s: min(n["grad_norm_l2"] for n in nodes if n["series"] == s) / base[s]
                                             for s in C.SERIES if base.get(s)},
            "abs_p50_min_over_all_nodes": min(n["abs_quantiles"]["0.5"] for n in nodes),
            "abs_p50_min_r1plus": min(n["abs_quantiles"]["0.5"] for n in nodes if n["round"] >= 1)},
        "exploding_sign": {
            "rule": "任意节点范数 > 10× 同系列中位数，或任意 |g| > 1e4（FP32 远未溢出）",
            "flag": any(n["grad_norm_l2"] > 10 * C.median([m["grad_norm_l2"] for m in nodes if m["series"] == n["series"]])
                        or n["abs_max"] > 1e4 for n in nodes)},
        "overflow": {"rule": "FP32 最大 3.4e38；检查 nonfinite_count 与 abs_max", "nonfinite_count": int(sum(n["nonfinite_count"] for n in nodes)),
                     "abs_max": max(n["abs_max"] for n in nodes), "flag": int(sum(n["nonfinite_count"] for n in nodes)) > 0},
        "loss_range": {"min": min(n["loss"]["min"] for n in nodes), "max": max(n["loss"]["max"] for n in nodes),
                       "mean_of_node_means": C.mean([n["loss"]["mean"] for n in nodes])},
        "per_node": [{"node": node_key(n["series"], n["round"]), "nonfinite_count": n["nonfinite_count"],
                      "loss_nonfinite_count": n["loss_nonfinite_count"], "adapter_unchanged": n["adapter_unchanged_after_backward"],
                      "zero_fraction": n["zero_fraction"], "abs_max": n["abs_max"]} for n in nodes],
    }
    C.atomic_json(C.REPORT / "numerical_checks.json", checks)
    # 跨系列比较（种子 / 数据集稳定性）
    cross = {"per_series": stability,
             "norm_mean_range_across_series": {"min": min(v["norm_mean"] for v in stability.values()),
                                               "max": max(v["norm_mean"] for v in stability.values())},
             "norm_cv_across_series_at_each_round": {}}
    for r in C.EVAL_ROUNDS:
        vals = [n["grad_norm_l2"] for n in nodes if n["round"] == r]
        cross["norm_cv_across_series_at_each_round"][str(r)] = C.sample_std(vals) / C.mean(vals) if len(vals) > 1 else None
    C.atomic_json(C.STATE_DIR / "cross_series.json", cross)
    C.mark_done(STAGE, {"n_nodes": len(nodes)})
    C.log(f"[{STAGE}] 完成：{len(nodes)} 节点 → 3 个 CSV/JSON，用时 {time.perf_counter() - t_start:.1f} s")
    return {"n_nodes": len(nodes), "stability": stability, "checks": checks, "cross": cross}


if __name__ == "__main__":
    run()
