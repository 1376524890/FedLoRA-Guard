"""E11 Task3 几何可行性：从真实实验产物提取逐轮几何量（只读）。

数据源（全部为 dose60 四分支真实训练产物，未训练、未推理、未构造新客户端）：
  (a) artifacts/e11_task2_u12_ab_dose60_20261209/<series>/traj_U12/detection/detection_rounds.jsonl
      —— 60 轮 × 10 客户端的 Norm（‖ΔW_i‖_F，W 空间，s = α/r = 2）与 pairwise_cosine，
      由训练引擎在聚合前用同一 FP64 低秩 Gram 计算（src/detect/lowrank.py）。
  (b) 同目录 traj_00/detection/detection_rounds.jsonl —— 干净基线全部 10 个正常客户端（不同轨迹、不同起点）。
  (c) reports/e11_mathematical_data_audit/param_change_per_round.csv —— 聚合后全局更新 ‖x_t − x_{t−1}‖_F（F 空间）。
  (d) artifacts/e11_task2_reciprocal_gauge_split_20261217/<series>/norm_check.json —— RGS 单轮真实张量几何。

参考向量定义（用户 2026-12-24 明确）：
  u = u1 + u2，u1、u2 = 同一轨迹同一轮的真实 U1、U2 上传增量（同一起点 G）。
  仅在 traj_U12 中 U1 与 U2 共享同一起点 G；traj_U1 / traj_U2 是不同轨迹，跨轨迹同轮不共享起点。
**不得把 u 单独归一化为单位向量**；所有范数为原始 Frobenius 范数。

输出：reports/e11_task3_geometry_feasibility/per_round_geometry.csv + summary.json + provenance.json
运行：在 cyber1080 上 `python scripts/extract_geometry.py`（仓库根目录），只在 .work/ 下写中间文件。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

SERIES = ("dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026")
ROUNDS = list(range(1, 61))
DEFAULT_ART = "/home/marktom/FedLoRA-Guard/artifacts/e11_task2_u12_ab_dose60_20261209"
DEFAULT_RGS = "/home/marktom/FedLoRA-Guard/artifacts/e11_task2_reciprocal_gauge_split_20261217"
DEFAULT_OUT = "reports/e11_task3_geometry_feasibility"
ROOT = Path(__file__).resolve().parents[3]  # repo 根


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pctl(values: list[float], q: float) -> float:
    """线性插值分位数（与 numpy.percentile 默认一致），避免引入 numpy 依赖。"""
    s = sorted(values)
    if not s:
        return float("nan")
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def describe(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
        "q05": pctl(values, 0.05),
        "q10": pctl(values, 0.10),
        "q25": pctl(values, 0.25),
        "q75": pctl(values, 0.75),
        "q90": pctl(values, 0.90),
        "q95": pctl(values, 0.95),
    }


def load_rows(art: Path, series: str, traj: str) -> list[dict[str, Any]]:
    path = art / series / traj / "detection/detection_rounds.jsonl"
    rows = read_jsonl(path)
    if len(rows) != 60:
        raise SystemExit(f"{series}/{traj}: expected 60 rows, got {len(rows)}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=DEFAULT_ART)
    ap.add_argument("--rgs", default=DEFAULT_RGS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    art = Path(args.artifacts)
    rgs = Path(args.rgs)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    # 客观参数（来自 model_dimensions.json / 配置，非本轮计算）
    dims_path = ROOT / "reports/e11_mathematical_data_audit/model_dimensions.json"
    dims = json.loads(dims_path.read_text(encoding="utf-8")) if dims_path.exists() else {}

    rows_out: list[dict[str, Any]] = []
    samples_out: list[dict[str, Any]] = []   # 逐客户端长度样本（画分布用）
    per_series: dict[str, Any] = {}
    provenance: dict[str, Any] = {"artifacts_root": str(art), "files": {}}

    # 聚合后全局更新（F 空间）：branch 11 = U1+U2+N2..N9
    pc_path = ROOT / "reports/e11_mathematical_data_audit/param_change_per_round.csv"
    pc: dict[tuple[str, int], float] = {}
    if pc_path.exists():
        import csv
        for r in csv.DictReader(open(pc_path, encoding="utf-8")):
            if r["branch"] == "11":
                pc[(r["series"], int(r["round"]))] = float(r["param_change_norm_F"])

    for series in SERIES:
        rows12 = load_rows(art, series, "traj_U12")
        rows00 = load_rows(art, series, "traj_00")
        u1_list, u2_list, joint_list, cos_list = [], [], [], []
        normals_same: list[float] = []
        normals_clean: list[float] = []
        max_err_joint = 0.0
        max_err_e = 0.0
        max_err_q2 = 0.0
        for r in ROUNDS:
            row = rows12[r - 1]
            assert int(row["round"]) == r
            names, roles, norms = row["names"], row["roles"], row["Norm"]
            n1, n2 = float(norms["U1"]), float(norms["U2"])
            c = float(row["pairwise_cosine"]["U1|U2"])
            joint = math.sqrt(max(n1 * n1 + n2 * n2 + 2 * n1 * n2 * c, 0.0))
            # 恒等式 ‖u1+u2‖² = ‖u1‖² + ‖u2‖² + 2‖u1‖‖u2‖cos
            rhs = n1 * n1 + n2 * n2 + 2 * n1 * n2 * c
            err_joint = abs(joint * joint - rhs) / max(rhs, 1e-300)
            # 以 u = u1+u2 为参考，v = u1（真实同轮向量，Gram 决定内积）：E² = 1 + R² − 2RC
            C_u1 = (n1 + n2 * c) / joint       # cos(u1, u)
            C_u2 = (n2 + n1 * c) / joint       # cos(u2, u)
            R_u1, E_u1 = n1 / joint, n2 / joint  # ‖u1−u‖ = ‖u2‖
            R_u2, E_u2 = n2 / joint, n1 / joint
            rhs_e = 1 + R_u1 * R_u1 - 2 * R_u1 * C_u1
            err_e = abs(E_u1 * E_u1 - rhs_e) / max(abs(rhs_e), 1e-300)
            # 问题二恒等式：‖a‖c_a + ‖b‖c_b = ‖s‖（a=u1,b=u2,s=u）
            q2 = n1 * C_u1 + n2 * C_u2
            err_q2 = abs(q2 - joint) / joint
            # 问题三恒等式：‖a‖²+‖b‖² = ‖s‖²/2 + 2‖d‖²，d=(a−b)/2
            d2 = (n1 * n1 + n2 * n2) / 2 - joint * joint / 4
            d2_alt = (n1 * n1 + n2 * n2 - 2 * n1 * n2 * c) / 4  # ‖u1−u2‖²/4
            err_d = abs(d2 - d2_alt) / max(abs(d2_alt), 1e-300)

            same = [float(norms[n]) for n, role in zip(names, roles) if role == "N"]
            clean_row = rows00[r - 1]
            clean = [float(v) for v in clean_row["Norm"].values()]  # traj_00 全部为正常客户端
            for n, role in zip(names, roles):
                samples_out.append({"series": series, "round": r, "client": n, "role": role,
                                    "space": "W", "norm": float(norms[n]), "source": "traj_U12"})
            for n, v in clean_row["Norm"].items():
                samples_out.append({"series": series, "round": r, "client": n, "role": "N",
                                    "space": "W", "norm": float(v), "source": "traj_00"})
            normals_same.extend(same)
            normals_clean.extend(clean)
            M_max = max(same)                       # 候选参照上界（同轮同起点正常客户端最大值）
            M_min = min(same)                       # 候选参照下界
            med = statistics.median(same)
            U = joint
            eps_min_exact = max(0.0, 1.0 - 2.0 * M_max / U)     # 独立推导的正确式
            eps_min_task = max(0.0, 1.0 - U / (2.0 * M_max))    # 任务书给出的式子（复核用）
            # 精确重构（ε=0, R=1）的可行判据：U ≤ 2M_max
            feasible_exact = (2.0 * M_max >= U)
            rows_out.append({
                "series": series, "round": r,
                "u1_norm_W": n1, "u2_norm_W": n2, "cos_u1_u2": c, "joint_norm_W": joint,
                "joint_sq_identity_rel_err": err_joint, "E2_identity_rel_err": err_e,
                "Q2_identity_rel_err": err_q2, "Q3_identity_rel_err": err_d,
                "C_u1_vs_joint": C_u1, "C_u2_vs_joint": C_u2,
                "R_u1_vs_joint": R_u1, "E_u1_vs_joint": E_u1,
                "R_u2_vs_joint": R_u2, "E_u2_vs_joint": E_u2,
                "d_norm": math.sqrt(max(d2, 0.0)), "a_minus_b_norm": 2 * math.sqrt(max(d2, 0.0)),
                "normal_same_round_n": len(same),
                "normal_same_round_min": M_min, "normal_same_round_max": M_max,
                "normal_same_round_median": med,
                "normal_clean_round_n": len(clean), "normal_clean_round_min": min(clean),
                "normal_clean_round_max": max(clean), "normal_clean_round_median": statistics.median(clean),
                "ratio_joint_to_normal_median": joint / med,
                "ratio_u1_to_normal_median": n1 / med, "ratio_u2_to_normal_median": n2 / med,
                "eps_min_exact_correct": eps_min_exact, "eps_min_task_formula": eps_min_task,
                "feasible_exact_with_same_round_max": feasible_exact,
                "u1_in_same_round_band": M_min <= n1 <= M_max,
                "u2_in_same_round_band": M_min <= n2 <= M_max,
                "aggregate_global_update_norm_F": pc.get((series, r)),
            })
            max_err_joint = max(max_err_joint, err_joint)
            max_err_e = max(max_err_e, err_e)
            max_err_q2 = max(max_err_q2, err_q2)
            u1_list.append(n1); u2_list.append(n2); joint_list.append(joint); cos_list.append(c)

        # 同轮同起点正常客户端池（8×60）与干净基线池（10×60）的分布
        same_desc = describe(normals_same)
        clean_desc = describe(normals_clean)
        per_series[series] = {
            "u1_norm_W": describe(u1_list), "u2_norm_W": describe(u2_list),
            "joint_norm_W": describe(joint_list), "cos_u1_u2": describe(cos_list),
            "normal_same_round_pooled": same_desc, "normal_clean_pooled": clean_desc,
            "joint_over_normal_median_same_round": describe(
                [j / statistics.median(
                    [float(rows12[r - 1]["Norm"][n]) for n, role in
                     zip(rows12[r - 1]["names"], rows12[r - 1]["roles"]) if role == "N"])
                 for r, j in zip(ROUNDS, joint_list)]),
            "count_rounds_joint_ge_1_9": sum(1 for j in joint_list if j >= 1.9),
            "count_rounds_cos_ge_0_1": sum(1 for c in cos_list if c >= 0.1),
            "count_rounds_exact_feasible_same_round_max": sum(
                1 for x in rows_out if x["series"] == series and x["feasible_exact_with_same_round_max"]),
            "count_rounds_u1_in_same_round_band": sum(1 for x in rows_out if x["series"] == series and x["u1_in_same_round_band"]),
            "count_rounds_u2_in_same_round_band": sum(1 for x in rows_out if x["series"] == series and x["u2_in_same_round_band"]),
            "identity_max_rel_err_joint_sq": max_err_joint,
            "identity_max_rel_err_E2": max_err_e,
            "identity_max_rel_err_Q2": max_err_q2,
            "sum_of_round_means_u1_plus_u2": (statistics.fmean(u1_list) + statistics.fmean(u2_list)),
            "mean_of_same_round_joint": statistics.fmean(joint_list),
            "aggregate_global_update_F": describe(
                [pc[(series, r)] for r in ROUNDS if (series, r) in pc]),
            "source_sha256_detection_U12": sha256_file(
                art / series / "traj_U12/detection/detection_rounds.jsonl"),
            "source_sha256_detection_00": sha256_file(
                art / series / "traj_00/detection/detection_rounds.jsonl"),
        }
        provenance["files"][f"{series}/traj_U12/detection_rounds.jsonl"] = per_series[series]["source_sha256_detection_U12"]
        provenance["files"][f"{series}/traj_00/detection_rounds.jsonl"] = per_series[series]["source_sha256_detection_00"]

    # RGS 单轮真实张量几何（A+B 精确重构的真实证据）
    rgs_out = {}
    for series in SERIES:
        p = rgs / series / "norm_check.json"
        if not p.exists():
            rgs_out[series] = {"available": False}
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rgs_out[series] = {
            "available": True, "plan_round": d.get("plan_round"),
            "norms": {k: d["norms"][k] for k in ("U1", "U2", "A", "B") if k in d["norms"]},
            "norm_U_sum": d.get("norm_U_sum"),
            "cos_A_B": d["cos_pairwise"].get("A|B"),
            "cos_A_Usum": d["cos_to_U_sum"].get("A"),
            "cos_B_Usum": d["cos_to_U_sum"].get("B"),
            "reconstruction_rel_err": d["identity"]["sum_A_plus_B_vs_U1_plus_U2"]["rel_err_dense"],
            "fedavg_deltaW_U12_norm": d["fedavg"]["deltaW_U12_norm"],
            "normal_range_dW": [d["position_vs_normal"]["normal_min"], d["position_vs_normal"]["normal_max"]],
            "A_in_band": d["position_vs_normal"]["per_client"]["A"]["within_normal_range"],
            "B_in_band": d["position_vs_normal"]["per_client"]["B"]["within_normal_range"],
            "source_sha256": sha256_file(p),
        }

    # CSV
    cols = list(rows_out[0].keys())
    import csv
    with open(out / "per_round_geometry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)

    summary = {
        "kind": "e11_task3_geometry_feasibility_summary",
        "generated_on": "cyber1080 (CPU only)",
        "reference_definition": {
            "u": "u1 + u2（不做单位化；长度由真实 W 空间 Gram 计算）",
            "u1_u2": "traj_U12 同一轮的真实 U1、U2 上传增量（共享同一起点 global_{r-1}）",
            "why_traj_U12": "只有 traj_U12 中 U1 与 U2 共享同一起点；traj_U1/traj_U2 是不同轨迹，跨轨迹同轮不共享起点",
            "space": "W：ΔW_X = s·(Q_XP_X − Q_GP_G)，s = α/r = 2，196 模块全拼接 Frobenius",
        },
        "dimensions": {
            "n_F_factor_space": 8716288, "n_W_effective_space": 1409286144,
            "n_P_full_model": 2031739904, "rank_per_module": 8, "modules": 196,
            "note": "W 空间向量秩 ≤ 16（两个 rank-8 因子之和），F 空间为 2×8,716,288 维但经双线性映射到 W",
        },
        "experiment_weights": {"n_uploads": 10, "client_weight": 0.1, "aggregation": "equal-weight FedAvg"},
        "per_series": per_series,
        "rgs_real_tensor": rgs_out,
        "thresholds_undefined": [
            "ε（允许重构误差）", "C_min（联合方向余弦下限）", "R_min / R_max（联合长度比例带）",
            "M_min / M_max（个体长度带）",
        ],
        "candidate_reference_bands_note": "本文件的 normal_same_round_min/max 只是同轮同起点 8 个正常客户端的观测值，是候选参照，不是实验设定的 M_min/M_max；不得当作已定义阈值。",
        "spaces_warning": "F 空间（因子参数、聚合后全局增量）与 W 空间（有效更新）统计不得混用；本文件 norm 列除 aggregate_global_update_norm_F 外均为 W 空间。",
    }
    with open(out / "per_client_samples.csv", "w", newline="", encoding="utf-8") as f:
        sw = csv.DictWriter(f, fieldnames=["series", "round", "client", "role", "space", "norm", "source"])
        sw.writeheader()
        sw.writerows(samples_out)

    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(rows_out)} rows, {len(per_series)} series")


if __name__ == "__main__":
    main()
