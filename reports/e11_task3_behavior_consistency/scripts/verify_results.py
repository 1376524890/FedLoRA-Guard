#!/usr/bin/env python3
"""从导出的 CSV 独立复算主要结论并核验数学恒等式、样本数量与文件完整性。"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
OUT = ROOT / "reports/e11_task3_behavior_consistency"
sys.path.insert(0, str(OUT / "scripts"))
import common as C
import numpy as np
from scipy.stats import rankdata


def fnum(v):
    if v is None or v == "" or v == "NA":
        return float("nan")
    try:
        return float(v)
    except Exception:
        return float("nan")


def load_csv(path: Path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    report = {"checks": {}, "passed": True}

    def check(name, cond, detail=""):
        report["checks"][name] = {"pass": bool(cond), "detail": detail}
        if not cond:
            report["passed"] = False
        print(f"[verify] {name}: {'PASS' if cond else 'FAIL'} {detail}", flush=True)

    # 1. required files
    required = ["README.md", "FINAL_REPORT.md", "data_audit.md", "mathematical_definition.md",
                "checkpoint_inventory.csv", "summary.json", "provenance.json", "SHA256SUMS",
                "experiment_1/pairwise_metrics.csv", "experiment_1/correlation_results.csv",
                "experiment_1/quantile_analysis.csv", "experiment_1/results.md",
                "experiment_2/reference_baseline.csv", "experiment_2/reference_item_scores.csv",
                "experiment_2/temporal_statistics.csv", "experiment_2/results.md",
                "experiment_3/historical_decomposition_audit.csv", "experiment_3/item_agreement.csv",
                "experiment_3/aggregation_consistency.csv", "experiment_3/results.md",
                "experiment_4/longitudinal_metrics.csv", "experiment_4/stability_statistics.csv",
                "experiment_4/cross_series_comparison.csv", "experiment_4/results.md"]
    missing = [p for p in required if not (OUT / p).is_file() or (OUT / p).stat().st_size == 0]
    check("required_files_exist", not missing, f"missing={missing}")

    # 2. figures >= 12 groups each PNG+SVG
    pngs = sorted((OUT / "figures").glob("fig*.png"))
    svgs = sorted((OUT / "figures").glob("fig*.svg"))
    check("figures_at_least_12_groups", len(pngs) >= 12 and len(pngs) == len(svgs),
          f"png={len(pngs)} svg={len(svgs)}")

    pw = load_csv(OUT / "experiment_1/pairwise_metrics.csv")
    check("pairwise_metrics_rows", len(pw) >= 8000, f"rows={len(pw)}")
    # 3. identities on pairwise metrics
    max_id_err = 0.0
    n_id = 0
    for sp in ("F", "W"):
        for r in pw:
            c, e, rr = fnum(r.get(f"C_{sp}")), fnum(r.get(f"E_{sp}")), fnum(r.get(f"R_{sp}"))
            if math.isfinite(c) and math.isfinite(e) and math.isfinite(rr):
                err = abs(e * e - (1 + rr * rr - 2 * rr * c))
                max_id_err = max(max_id_err, err)
                n_id += 1
    check("identity_E2_1_R2_2RC_from_csv", max_id_err < 1e-9, f"n_checked={n_id} max_abs_err={max_id_err:.3e}")
    # 4. D_f <= D_h
    violations = 0
    checked = 0
    for r in pw:
        if r.get("behavior_available") == "True":
            df, dh = fnum(r.get("D_f")), fnum(r.get("D_h"))
            if math.isfinite(df) and math.isfinite(dh):
                checked += 1
                if df > dh + 1e-12:
                    violations += 1
    check("Df_le_Dh_all_rows", violations == 0, f"checked={checked} violations={violations}")
    # 5. recompute correlations from CSV
    corr = load_csv(OUT / "experiment_1/correlation_results.csv")
    max_diff_r = 0.0
    n_corr = 0
    valid = [r for r in pw if r.get("behavior_available") == "True" and r.get("zero_vector") != "True"
             and r.get("duplicate_state") != "True"]
    for row in corr:
        if row["series_scope"] != "ALL" or row["item_group"] != "all":
            continue
        if row["pair_type"] not in ("A", "B"):
            continue
        xk = f"{row['x_metric']}_{row['space']}" if row["x_metric"] in ("C", "E", "R", "D") else row["x_metric"]
        yk = row["y_metric"]
        sub = [r for r in valid if r["pair_type"] == row["pair_type"] and r["item_group"] == "all"]
        x = np.array([fnum(r.get(xk)) for r in sub], float)
        y = np.array([fnum(r.get(yk)) for r in sub], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            continue
        rr = float(np.corrcoef(x[ok], y[ok])[0, 1])
        rho = float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1])
        max_diff_r = max(max_diff_r, abs(rr - fnum(row["pearson_r"])), abs(rho - fnum(row["spearman_rho"])))
        n_corr += 1
    check("correlation_recompute_from_csv", max_diff_r < 1e-6 and n_corr >= 30,
          f"n_checked={n_corr} max_abs_diff={max_diff_r:.3e}")

    # 6. exp2 counts
    base = load_csv(OUT / "experiment_2/reference_baseline.csv")
    items = load_csv(OUT / "experiment_2/reference_item_scores.csv")
    temp = load_csv(OUT / "experiment_2/temporal_statistics.csv")
    check("exp2_baseline_rows", len(base) == 60, f"rows={len(base)}")
    check("exp2_item_score_rows", len(items) == 60 * 1152, f"rows={len(items)}")
    check("exp2_temporal_rows", len(temp) == 4 * 14 * 4, f"rows={len(temp)}")

    # 7. exp3 counts + exact reconstruction behavior
    audit = load_csv(OUT / "experiment_3/historical_decomposition_audit.csv")
    agree = load_csv(OUT / "experiment_3/item_agreement.csv")
    agg = load_csv(OUT / "experiment_3/aggregation_consistency.csv")
    check("exp3_audit_rows", len(audit) == 576, f"rows={len(audit)}")
    check("exp3_item_agreement_rows", len(agree) == 576 * 4, f"rows={len(agree)}")
    exact = [r for r in audit if ((r["method"] == "symmetric" and r["model"].startswith("AB@") and r["reference"] == "U12")
                                  or (r["method"] == "RGS" and r["model"] == "AB" and r["reference"] == "U12"))]
    avail = [r for r in exact if r.get("behavior_available") == "True"]
    check("exp3_exact_reconstruction_behavior_evaluated", len(exact) == 48 and len(avail) == 48,
          f"exact_pairs={len(exact)} behavior_available={len(avail)}")
    if avail:
        min_s = min(fnum(r.get("behavior_S_all")) for r in avail)
        max_mae = max(fnum(r.get("behavior_MAE_all")) for r in avail)
        check("exp3_exact_reconstruction_behavior_consistent", min_s >= 0.999 and max_mae < 0.05,
              f"min_S={min_s:.6f} max_MAE={max_mae:.6g}")
    fed = [fnum(r.get("recomputed_vs_stored_rel_F")) for r in agg if r.get("recomputed_vs_stored_rel_F") not in (None, "", "NA")]
    max_fed = max(fed) if fed else float("nan")
    check("exp3_fedavg_recomputed_matches_stored", max_fed < 1e-12, f"n={len(fed)} max_rel={max_fed:.3e}")

    # 8. exp4 counts
    longr = load_csv(OUT / "experiment_4/longitudinal_metrics.csv")
    n_eval = sum(1 for r in longr if r["row_type"] == "eval_interval")
    n_train = sum(1 for r in longr if r["row_type"] == "training_round")
    check("exp4_eval_interval_rows", n_eval == 4 * 4 * 14 * 4, f"rows={n_eval}")
    check("exp4_training_round_rows", n_train == 4 * 4 * 60, f"rows={n_train}")
    # 不插值：training_round 无行为评价，必须全为不可用/NA
    interp_bad = sum(1 for r in longr if r["row_type"] == "training_round"
                     and r.get("behavior_available") == "True")
    check("exp4_no_interpolated_behavior", interp_bad == 0, f"bad={interp_bad}")

    # 9. inventory completeness vs missing eval
    inv = load_csv(OUT / "checkpoint_inventory.csv")
    missing_inf = [r["model_id"] for r in inv if r.get("needs_supplementary_inference") == "yes"]
    check("inventory_no_pending_inference", len(missing_inf) == 0, f"pending={len(missing_inf)}")
    check("inventory_has_sha_all", all(len(r.get("checkpoint_sha256", "")) == 64 for r in inv),
          f"rows={len(inv)}")

    # 10. provisional 4-branch index
    idxp = OUT / "experiment_3/four_branch_original_eval_index.csv"
    if idxp.is_file():
        idx = load_csv(idxp)
        check("four_branch_original_eval_index_rows", len(idx) == 240, f"rows={len(idx)}")

    C.write_json(OUT / "logs/verification_report.json", report)
    print("[verify] ALL PASS" if report["passed"] else "[verify] SOME CHECKS FAILED", flush=True)


if __name__ == "__main__":
    main()
