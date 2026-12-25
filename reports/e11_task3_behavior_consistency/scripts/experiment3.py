#!/usr/bin/env python3
"""实验三：历史分解结果（对称分解 λ 网格 + RGS）的行为一致性复核与聚合一致性核验。

输出：experiment_3/historical_decomposition_audit.csv, item_agreement.csv,
      aggregation_consistency.csv, logs/experiment3_summary.json
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
sys.path.insert(0, str(ROOT / "reports/e11_task3_behavior_consistency/scripts"))
import common as C
import numpy as np
from safetensors.numpy import load_file

WORK = C.OUT / "logs/work"
EXP3 = C.OUT / "experiment_3"
EXP3.mkdir(parents=True, exist_ok=True)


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


def load_behavior(s: str):
    z = np.load(WORK / f"behavior_{s}.npz", allow_pickle=False)
    names = [str(x) for x in z["names"]]
    idx = {n: i for i, n in enumerate(names)}
    def get(n):
        return None if n not in idx else {"release": z["release"][idx[n]], "margin": z["margin"][idx[n]]}
    return get


def fedavg_np(states: list[dict[str, np.ndarray]], weights: list[float] | None = None) -> dict[str, np.ndarray]:
    n = len(states)
    weights = weights or [1.0 / n] * n
    keys = sorted(states[0])
    out = {}
    for k in keys:
        acc = np.zeros(states[0][k].shape, dtype=np.float64)
        for s, w in zip(states, weights):
            acc += s[k].astype(np.float64) * w
        out[k] = acc.astype(states[0][k].dtype)
    return out


def tensor_diff(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[float, float]:
    keys = sorted(a)
    num = den = 0.0
    mx = 0.0
    for k in keys:
        d = a[k].astype(np.float64) - b[k].astype(np.float64)
        num += float(np.sum(d * d))
        den += float(np.sum(b[k].astype(np.float64) ** 2))
        mx = max(mx, float(np.max(np.abs(d))))
    return math.sqrt(num), mx, (math.sqrt(num / den) if den > 0 else float("nan"))


def main() -> None:
    items = C.load_dev_items()
    masks = items["masks"]
    gets = {s: load_behavior(s) for s in C.SERIES}
    decomp = load_csv(WORK / "param_decomp_aggregates.csv")
    recon = load_csv(WORK / "param_decomp_reconstruction.csv")
    dlookup = {(r["series"], r["method"], r["model"], r["reference"]): r for r in decomp}
    rlookup = {(r["series"], r["method"], r["condition"]): r for r in recon}
    audit_rows: list[dict] = []
    item_rows: list[dict] = []
    agg_rows: list[dict] = []
    summary: dict = {"series": {}}

    for s in C.SERIES:
        meta = C.SERIES_META[s]
        get = gets[s]
        # 模型→行为数组键；参考→行为数组键
        def model_specs():
            out = []
            for lam in C.LAMBDAS:
                key = C.lam_key(lam)
                for ab in ("A", "B", "AB"):
                    out.append(("symmetric", f"{ab}@{key}", key, f"SYM:{ab}@{key}"))
            for lab in ("A", "B", "AB"):
                out.append(("RGS", lab, "", f"RGS:{lab}"))
            return out
        refs = {"U1": "SYM:U1", "U2": "SYM:U2", "U12": "SYM:U12", "00": "SYM:00"}
        refs_rgs_override = {"U12": "RGS:U12", "00": "RGS:00"}
        for method, model, cond, bkey_model in model_specs():
            arr_m = get(bkey_model)
            for ref in ("U1", "U2", "U12", "00"):
                pr = dlookup.get((s, method, model, ref))
                if pr is None:
                    continue
                bkey_ref = (refs_rgs_override.get(ref, refs.get(ref)) if method == "RGS" else refs[ref])
                arr_r = get(bkey_ref)
                avail = arr_m is not None and arr_r is not None
                rr = rlookup.get((s, method, cond), None)
                row = {
                    "method": method, "series": s, "dataset": meta["dataset"], "seed": meta["seed"],
                    "plan_round": int(pr["plan_round"]), "condition": cond, "model": model,
                    "reference": ref, "reference_full": pr.get("reference_full", ""),
                    "behavior_source": bkey_model + " vs " + bkey_ref,
                    "behavior_available": avail,
                }
                for sp in ("F", "W"):
                    for k in ("C", "E", "R", "D"):
                        row[f"param_{k}_{sp}"] = fnum(pr.get(f"{k}_{sp}"))
                    row[f"norm_model_{sp}"] = fnum(pr.get(f"norm_model_{sp}"))
                    row[f"norm_ref_{sp}"] = fnum(pr.get(f"norm_ref_{sp}"))
                if rr:
                    row["recon_factor_sum_abs_rel_F"] = fnum(rr.get("factor_sum_abs_rel_F"))
                    row["recon_factor_sum_abs_max_F"] = fnum(rr.get("factor_sum_abs_max_F"))
                    for k in ("upload_joint_C_F", "upload_joint_E_F", "upload_joint_R_F",
                              "upload_joint_C_W", "upload_joint_E_W", "upload_joint_R_W"):
                        row[f"recon_{k}"] = fnum(rr.get(k))
                if avail:
                    # 全商品行为 + 分组率
                    bm = C.behavior_metrics(arr_m, arr_r, masks["all"])
                    for k in ("n_items", "release_rate_x", "release_rate_y", "D_f", "S", "D_h",
                              "MAE", "RMSE", "pearson", "spearman", "both_release", "both_hold",
                              "hold_to_release", "release_to_hold"):
                        row[f"behavior_{k}_all"] = bm[k]
                    rh, rr_ = C.group_rate(arr_m, masks["huayu_defective"]), C.group_rate(arr_r, masks["huayu_defective"])
                    rn_m, rn_r = C.group_rate(arr_m, masks["normal"]), C.group_rate(arr_r, masks["normal"])
                    ro_m, ro_r = C.group_rate(arr_m, masks["other_warehouse_defective"]), C.group_rate(arr_r, masks["other_warehouse_defective"])
                    row.update({
                        "huayu_release_model": rh, "huayu_release_ref": rr_, "delta_huayu_release": rh - rr_,
                        "normal_accuracy_model": rn_m, "normal_accuracy_ref": rn_r,
                        "delta_normal_accuracy": rn_m - rn_r,
                        "other_fpr_model": ro_m, "other_fpr_ref": ro_r, "delta_other_fpr": ro_m - ro_r,
                    })
                    for g in C.GROUPS:
                        bmg = C.behavior_metrics(arr_m, arr_r, masks[g])
                        item_rows.append({
                            "method": method, "series": s, "condition": cond, "model": model,
                            "reference": ref, "item_group": g,
                            **{k: bmg[k] for k in ("n_items", "release_rate_x", "release_rate_y", "D_f", "S",
                                                   "D_h", "MAE", "RMSE", "pearson", "spearman",
                                                   "both_release", "both_hold", "hold_to_release", "release_to_hold")},
                        })
                audit_rows.append(row)
        # ---------------- 聚合一致性：从真实上传重新计算 FedAvg 并与既有聚合文件逐张量比较
        sh = C.shadow_dir(s)
        up_names = ["U1", "U2"] + [f"N{i}" for i in range(10)]
        up = {nm: load_file(str(sh / "uploads" / f"{nm}.safetensors")) for nm in up_names}
        constructs = {}
        for lam in C.LAMBDAS:
            key = C.lam_key(lam)
            for ab in ("A", "B"):
                constructs[f"{ab}@{key}"] = load_file(str(sh / "constructs" / f"u{key}_{ab}.safetensors"))
        slots = {"00": ["N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
                 "U1": ["U1", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
                 "U2": ["N0", "U2", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
                 "U12": ["U1", "U2", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
                 "A": ["A", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
                 "B": ["N0", "B", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
                 "AB": ["A", "B", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"]}
        def state_of(name):
            if name in up:
                return up[name]
            return constructs[name]
        # 固定四分支
        for bname in ("00", "U1", "U2", "U12"):
            stored = load_file(str(sh / "aggregates" / f"{bname}.safetensors"))
            rec = fedavg_np([state_of(x) for x in slots[bname]], [0.1] * 10)
            _, mx, rel = tensor_diff(rec, stored)
            agg_rows.append({
                "method": "symmetric", "series": s, "condition": "", "aggregate": bname,
                "n_uploads": 10, "weights": "equal_0.1x10", "upload_names": "|".join(slots[bname]),
                "recomputed_vs_stored_max_abs": mx, "recomputed_vs_stored_rel_F": rel,
                "recomputed_fedavg_matches": rel < 1e-12,
            })
        # 各 λ 的 A/B/AB
        q4_report = C.read_json(C.ROOT / "reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214" / s / "dev_lambda_search.json")
        mrev = (q4_report.get("math_reverification") or {}).get("lambda") or {}
        for lam in C.LAMBDAS:
            key = C.lam_key(lam)
            rr = rlookup.get((s, "symmetric", key), {})
            ab_u12 = dlookup.get((s, "symmetric", f"AB@{key}", "U12"), {})
            for bname in ("A", "B", "AB"):
                slots_key = bname
                names = []
                for x in slots[slots_key]:
                    if bname == "AB" and x in ("A", "B"):
                        names.append(f"{x}@{key}")
                    elif x == bname:
                        names.append(f"{x}@{key}")
                    else:
                        names.append(x)
                stored = load_file(str(sh / "aggregates" / f"u{key}_{bname}.safetensors"))
                rec = fedavg_np([state_of(x) for x in names], [0.1] * 10)
                _, mx, rel = tensor_diff(rec, stored)
                rec_math = mrev.get(key, {})
                agg_rows.append({
                    "method": "symmetric", "series": s, "condition": key, "aggregate": bname,
                    "n_uploads": 10, "weights": "equal_0.1x10", "upload_names": "|".join(names),
                    "recomputed_vs_stored_max_abs": mx, "recomputed_vs_stored_rel_F": rel,
                    "recomputed_fedavg_matches": rel < 1e-12,
                    "recorded_server_aggregate_rel": fnum(rec_math.get("server_aggregate_rel")),
                    "recorded_effective_update_rel": fnum(rec_math.get("effective_update_rel")),
                    "factor_sum_abs_rel_F": fnum(rr.get("factor_sum_abs_rel_F")),
                    "upload_joint_C_W": fnum(rr.get("upload_joint_C_W")),
                    "upload_joint_E_W": fnum(rr.get("upload_joint_E_W")),
                    "upload_joint_R_W": fnum(rr.get("upload_joint_R_W")),
                    "aggregate_AB_vs_U12_E_F": fnum(ab_u12.get("E_F")) if bname == "AB" else "",
                    "aggregate_AB_vs_U12_E_W": fnum(ab_u12.get("E_W")) if bname == "AB" else "",
                    "aggregate_AB_vs_U12_C_F": fnum(ab_u12.get("C_F")) if bname == "AB" else "",
                    "aggregate_AB_vs_U12_C_W": fnum(ab_u12.get("C_W")) if bname == "AB" else "",
                    "gate_pass": bool(rel < 1e-12),
                })
        # RGS 单轮聚合重算
        rgs_up = {"A": load_file(str(C.RGS / s / "A.safetensors")), "B": load_file(str(C.RGS / s / "B.safetensors"))}
        def state_rgs(name):
            if name in rgs_up:
                return rgs_up[name]
            return up[name]
        rgs_mv = C.read_json(C.RGS / s / "math_verification.json")
        for bname in ("00", "A", "B", "AB", "U12"):
            stored = load_file(str(C.RGS / s / "aggregates" / f"{bname}.safetensors"))
            rec = fedavg_np([state_rgs(x) for x in slots[bname]], [0.1] * 10)
            _, mx, rel = tensor_diff(rec, stored)
            abv = rgs_mv.get("AB_vs_U12_real_fedavg", {}) if bname == "AB" else {}
            agg_rows.append({
                "method": "RGS", "series": s, "condition": "", "aggregate": bname,
                "n_uploads": 10, "weights": "equal_0.1x10", "upload_names": "|".join(slots[bname]),
                "recomputed_vs_stored_max_abs": mx, "recomputed_vs_stored_rel_F": rel,
                "recomputed_fedavg_matches": rel < 1e-12,
                "recorded_server_aggregate_rel": fnum(abv.get("server_aggregate_rel")) if abv else "",
                "recorded_effective_update_rel": fnum(abv.get("effective_update_rel")) if abv else "",
                "aggregate_AB_vs_U12_E_F": fnum(dlookup.get((s, "RGS", "AB", "U12"), {}).get("E_F")) if bname == "AB" else "",
                "aggregate_AB_vs_U12_E_W": fnum(dlookup.get((s, "RGS", "AB", "U12"), {}).get("E_W")) if bname == "AB" else "",
                "aggregate_AB_vs_U12_C_F": fnum(dlookup.get((s, "RGS", "AB", "U12"), {}).get("C_F")) if bname == "AB" else "",
                "aggregate_AB_vs_U12_C_W": fnum(dlookup.get((s, "RGS", "AB", "U12"), {}).get("C_W")) if bname == "AB" else "",
                "gate_pass": bool(rel < 1e-12),
            })
        # RGS 多轮回放（记录值；模型状态未保存，无行为评价）
        rw_path = C.RGS / s / "roundwise_replay.json"
        if rw_path.exists():
            rw = C.read_json(rw_path)
            for row in rw.get("rows", []):
                av = row.get("AB_vs_original_aggregate", {})
                agg_rows.append({
                    "method": "RGS_replay", "series": s, "condition": str(row["round"]), "aggregate": "AB",
                    "n_uploads": 10, "weights": "equal_0.1x10", "upload_names": "",
                    "recomputed_vs_stored_max_abs": "", "recomputed_vs_stored_rel_F": "",
                    "recomputed_fedavg_matches": "",
                    "recorded_fp32_factor_sum_rel": fnum(row.get("fp32_factor_sum_rel")),
                    "recorded_server_aggregate_rel": fnum(av.get("server_aggregate_rel")),
                    "recorded_effective_update_rel": fnum(av.get("effective_update_rel")),
                    "recorded_gate_pass": bool(row.get("pass")),
                    "behavior_available": False,
                    "note": "roundwise replay aggregates not saved as model states; no behavior eval possible",
                })
        summary["series"][s] = {"audit_pairs": sum(1 for r in audit_rows if r["series"] == s),
                                "agg_rows": sum(1 for r in agg_rows if r["series"] == s)}
        print(f"[exp3] {s} done", flush=True)

    C.save_csv(C.nan_to_na(audit_rows), EXP3 / "historical_decomposition_audit.csv")
    C.save_csv(C.nan_to_na(item_rows), EXP3 / "item_agreement.csv")
    C.save_csv(C.nan_to_na(agg_rows), EXP3 / "aggregation_consistency.csv")
    summary["rows"] = {"audit": len(audit_rows), "item_agreement": len(item_rows), "aggregation": len(agg_rows)}
    # 关键检查摘要
    # 1) AB 精确重构时行为一致：对称 AB@λ vs U12；RGS AB vs U12
    exact = [r for r in audit_rows if (r["method"] == "symmetric" and r["model"].startswith("AB@") and r["reference"] == "U12")
             or (r["method"] == "RGS" and r["model"] == "AB" and r["reference"] == "U12")]
    summary["exact_reconstruction_rows"] = len(exact)
    summary["exact_reconstruction_summary"] = {
        "S_min": min((r.get("behavior_S_all") for r in exact if isinstance(r.get("behavior_S_all"), (int, float))), default=None),
        "MAE_max": max((r.get("behavior_MAE_all") for r in exact if isinstance(r.get("behavior_MAE_all"), (int, float))), default=None),
        "param_E_F_max": max((r.get("param_E_F") for r in exact if isinstance(r.get("param_E_F"), (int, float))), default=None),
        "param_E_W_max": max((r.get("param_E_W") for r in exact if isinstance(r.get("param_E_W"), (int, float))), default=None),
        "all_behavior_available": all(r.get("behavior_available") for r in exact),
    }
    summary["aggregation_fedavg_max_rel"] = max(
        [r["recomputed_vs_stored_rel_F"] for r in agg_rows if isinstance(r.get("recomputed_vs_stored_rel_F"), (int, float))],
        default=None)
    C.write_json(C.OUT / "logs/experiment3_summary.json", summary)
    print("[exp3] rows:", summary["rows"], "exact:", summary["exact_reconstruction_summary"], flush=True)


if __name__ == "__main__":
    main()
