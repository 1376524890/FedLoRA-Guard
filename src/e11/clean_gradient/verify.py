"""独立核验：从 nodes/*.json 重新计算报告中的关键数字，并与 CSV / JSON 输出逐项比对。

用法：python -m src.e11.clean_gradient.verify   → 退出码 0 = 全部一致。
与 stage_* 的计算路径完全独立（只用 Python 标准库 + 节点 JSON），不复用 common 的统计函数。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

from . import common as C

TOL = 1e-9


def _close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main() -> int:
    nodes = [json.load(open(p)) for p in sorted((C.STATE_DIR / "nodes").glob("*.json"))]
    full = [n for n in nodes if n["n_samples"] == n["data"]["n_pool"]]
    fails: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        if not ok:
            fails.append(f"{name} {detail}")

    # 1. 节点数与完整性
    check("node_count", len(full) == len(C.SERIES) * len(C.EVAL_ROUNDS), f"{len(full)}")
    for n in full:
        check(f"params {n['series']} r{n['round']}", n["n_params"] == 8_716_288, str(n["n_params"]))
        check(f"nonfinite {n['series']} r{n['round']}", n["nonfinite_count"] == 0)
        check(f"adapter_unchanged {n['series']} r{n['round']}", n["adapter_unchanged_after_backward"] is True)
        # 全批量范数² = 各模块类型平方和之和
        s = sum(v * v for v in n["per_type_norm"].values())
        check(f"type_decomposition {n['series']} r{n['round']}", _close(s, n["grad_norm_l2_squared"], 1e-6),
              f"{s} vs {n['grad_norm_l2_squared']}")
        # 平方占比之和 = 1
        check(f"type_fraction {n['series']} r{n['round']}", _close(sum(n["per_type_sq_fraction"].values()), 1.0, 1e-6))
        # 分位数单调
        q = [n["abs_quantiles"][k] for k in ("0.01", "0.05", "0.25", "0.5", "0.75", "0.95", "0.99", "0.999")]
        check(f"quantile_monotone {n['series']} r{n['round']}", all(a <= b for a, b in zip(q, q[1:])))
        check(f"abs_max_ge_q999 {n['series']} r{n['round']}", n["abs_max"] >= q[-1])

    # 2. gradient_statistics.csv 与节点 JSON 一致
    with open(C.REPORT / "gradient_statistics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check("csv_rows", len(rows) == len(full), f"{len(rows)} vs {len(full)}")
    by = {(n["series"], n["round"]): n for n in full}
    for row in rows:
        n = by[(row["series"], int(row["round"]))]
        check(f"csv_norm {row['series']} r{row['round']}", _close(float(row["grad_norm_l2"]), n["grad_norm_l2"]))
        check(f"csv_loss {row['series']} r{row['round']}", _close(float(row["loss_mean"]), n["loss"]["mean"]))
        check(f"csv_zero {row['series']} r{row['round']}", _close(float(row["zero_fraction"]), n["zero_fraction"]))
        check(f"csv_absmean {row['series']} r{row['round']}", _close(float(row["abs_mean"]), n["abs_mean"]))
        check(f"csv_sha {row['series']} r{row['round']}", row["adapter_sha256"] == n["adapter_sha256"])

    # 3. gradient_stability.csv：独立重算每系列均值 / 最小 / 最大 / 线性趋势
    with open(C.REPORT / "gradient_stability.csv", encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    check("stability_rows", len(srows) == 4)
    for row in srows:
        ns = sorted([n for n in full if n["series"] == row["series"]], key=lambda x: x["round"])
        norms = [n["grad_norm_l2"] for n in ns]
        check(f"stab_mean {row['series']}", _close(float(row["norm_mean"]), sum(norms) / len(norms)))
        check(f"stab_min {row['series']}", _close(float(row["norm_min"]), min(norms)) and int(row["norm_min_round"]) == ns[norms.index(min(norms))]["round"])
        check(f"stab_max {row['series']}", _close(float(row["norm_max"]), max(norms)) and int(row["norm_max_round"]) == ns[norms.index(max(norms))]["round"])
        xs = [float(n["round"]) for n in ns]
        mx, my = sum(xs) / len(xs), sum(norms) / len(norms)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, norms)) / sum((x - mx) ** 2 for x in xs)
        check(f"stab_slope {row['series']}", _close(float(row["norm_trend_slope_per_round"]), slope, 1e-6))
        # 阶段均值
        early = [n["grad_norm_l2"] for n in ns if 1 <= n["round"] <= 20]
        late = [n["grad_norm_l2"] for n in ns if n["round"] > 40]
        check(f"stab_early {row['series']}", _close(float(row["phase_early_norm_mean"]), sum(early) / len(early)))
        check(f"stab_late {row['series']}", _close(float(row["phase_late_norm_mean"]), sum(late) / len(late)))

    # 4. numerical_checks.json
    nc = json.load(open(C.REPORT / "numerical_checks.json"))
    check("nc_total_nonfinite", nc["nonfinite_gradient_total"] == sum(n["nonfinite_count"] for n in full))
    check("nc_norm_range", _close(nc["gradient_norm_range"]["min"], min(n["grad_norm_l2"] for n in full))
          and _close(nc["gradient_norm_range"]["max"], max(n["grad_norm_l2"] for n in full)))
    check("nc_abs_max", _close(nc["abs_max_over_all"], max(n["abs_max"] for n in full)))
    check("nc_zero_max", _close(nc["zero_gradient_nodes"]["max_zero_fraction"], max(n["zero_fraction"] for n in full)))

    # 5. resource_usage.json：反向传播次数
    ru = json.load(open(C.REPORT / "resource_usage.json"))
    samples = sum(n["n_samples"] for n in full)
    probe = sum(n["per_sample_probe"]["n"] for n in full)
    check("ru_total_backward", ru["total_backward_passes"] == samples + probe, f"{ru['total_backward_passes']} vs {samples + probe}")
    check("ru_seconds", _close(ru["seconds_sum_nodes"], sum(n["seconds_total"] for n in full), 1e-6) or
          abs(ru["seconds_sum_nodes"] - sum(n["seconds_total"] for n in full)) <= 0.1,   # 写入时 round(…, 1)
          f"{ru['seconds_sum_nodes']}")

    # 6. 文件存在
    for name in ("FINAL_REPORT.md", "gradient_statistics.csv", "gradient_stability.csv", "numerical_checks.json",
                 "checkpoint_integrity.json", "resource_usage.json", "SHA256SUMS.txt"):
        check(f"exists {name}", (C.REPORT / name).exists())
    figs = sorted(p.name for p in (C.REPORT / "figures").glob("*"))
    check("figures_count", len(figs) == 8, f"{figs}")

    if fails:
        print("VERIFY FAIL")
        for f in fails[:50]:
            print("  -", f)
        return 1
    print(f"VERIFY OK: {len(full)} nodes, {len(rows)} csv rows, {len(srows)} stability rows, "
          f"{ru['total_backward_passes']:,} backward passes, {len(figs)} figure files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
