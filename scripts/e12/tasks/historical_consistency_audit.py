"""Read-only CPU audit comparing E11 construct_single_round.py with E12 geometry.

Reads historical archived construct outputs and E12 frozen geometry/audit outputs,
recomputes factor-space lengths from raw adapter tensors, verifies the historical
A/B identity and paired Dolly trajectory consistency, and writes JSON/CSV tables
only under --out-dir. No training, no source modification.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[3]
HIST_RUNS_DEFAULT = Path("/home/marktom/FedLoRA-Guard-sbh/artifacts/stability_generalization_20261228/construct")
E12_AUDIT_DEFAULT = ROOT / "reports/e12_reference_budget/audit_20261230_48ab488/audit.json"
E12_WORK_DEFAULT = Path("/home/marktom/FedLoRA-Guard-e12/.work/e12")
HIST_TRAJ_ROOTS = [Path("/home/marktom/FedLoRA-Guard-bench"), Path("/home/marktom/FedLoRA-Guard")]
FROZEN_WP3_RUNS = [
    "common30_olmo2_1b_s42_r30",
    "common6_llama3.2_1b_s42_r6",
    "hist_dolly_s2026_r60",
    "hist_dolly_s42_r30_cont30",
    "hist_dolly_s42_r60",
]
PAIRED_REGION = {
    "hist_dolly_s42_r30": "s42_r30",
    "hist_dolly_s42_r30_cont30": "s42_r30",
    "hist_dolly_s42_r60": "s42_r60",
    "hist_dolly_s2026_r60": "s2026_r60",
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> dict[str, torch.Tensor]:
    return {k: v.contiguous() for k, v in load_file(str(path), device="cpu").items()}


def vec(state: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([state[k].double().reshape(-1) for k in sorted(state)])


def diff_norm(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    return float(torch.linalg.norm(vec(a) - vec(b)))


def eff_diff_sq(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], scale: float = 2.0) -> float:
    total = 0.0
    for key in sorted(a):
        if not key.endswith(".lora_A.weight"):
            continue
        stem = key[:-len(".lora_A.weight")]
        p1 = a[stem + ".lora_A.weight"].double()
        q1 = a[stem + ".lora_B.weight"].double()
        p2 = b[stem + ".lora_A.weight"].double()
        q2 = b[stem + ".lora_B.weight"].double()
        qc = torch.cat([q1, -q2], dim=1)
        pc = torch.cat([p1, p2], dim=0)
        total += float(torch.trace((qc.T @ qc) @ (pc @ pc.T))) * scale * scale
    return max(0.0, total)


def find_base(traj_dir: str) -> Path | None:
    for root in HIST_TRAJ_ROOTS:
        candidate = root / traj_dir
        if candidate.is_dir():
            return candidate
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history-root", type=Path, default=HIST_RUNS_DEFAULT)
    ap.add_argument("--report-root", type=Path, default=ROOT / "reports/stability_generalization_20261228/construct")
    ap.add_argument("--e12-audit", type=Path, default=E12_AUDIT_DEFAULT)
    ap.add_argument("--e12-work", type=Path, default=E12_WORK_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports/e12_reference_budget/historical_consistency")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    e12_audit = {row["group"]: row for row in json.loads(args.e12_audit.read_text(encoding="utf-8"))}

    hist_rows = []
    hist_by_run = {}
    for run_dir in sorted(p for p in args.history_root.iterdir() if p.is_dir()):
        name = run_dir.name
        result_path = args.report_root / name / "result.json"
        if not result_path.is_file():
            result_path = run_dir / "result.json"
        if not result_path.is_file():
            continue
        res = json.loads(result_path.read_text(encoding="utf-8"))
        rnd = int(res["round"])
        base = find_base(str(res["traj_dir"]))
        row = {
            "run": name, "model": res["model"], "round": rnd,
            "upload_pattern": res.get("upload_pattern"),
            "traj_dir": res["traj_dir"], "traj_base": str(base),
            "frozen_wp3": name in FROZEN_WP3_RUNS,
            "paired_e12_group": PAIRED_REGION.get(name),
            "used_best_iter": res.get("used_best_iter"),
            "best_subset_feasible": bool(res.get("best_subset_feasible")),
            "R_T_stored": res.get("R_T"),
            "result_sha256": sha_file(result_path),
        }
        if base is None:
            row["error"] = "trajectory base not found"
            hist_rows.append(row)
            hist_by_run[name] = row
            continue
        prev = load(base / f"global_{rnd - 1:03d}.safetensors")
        x0 = load(base / f"global_{rnd:03d}.safetensors")
        up = run_dir / "uploads"
        normals = [load(up / f"N{i}.safetensors") for i in range(10)]
        A = load(up / "A.safetensors")
        B = load(up / "B.safetensors")
        norms = [diff_norm(st, prev) for st in normals]
        M = max(norms)
        stored_norms = res.get("geometry", {}).get("normal_upload_delta_F_norms", [])
        row.update({
            "M_recalc": M,
            "R_T_recalc": 2.0 * M,
            "M_stored_from_RT": float(res["R_T"]) / 2.0,
            "M_abs_diff_vs_stored_RT": abs(M - float(res["R_T"]) / 2.0),
            "normal_norms": norms,
            "normal_norms_match_stored": len(stored_norms) == 10 and all(
                abs(a - b) <= 1e-9 for a, b in zip(norms, stored_norms)),
        })
        dA = vec(A) - vec(prev)
        dB = vec(B) - vec(prev)
        norm_A = float(torch.linalg.norm(dA))
        norm_B = float(torch.linalg.norm(dB))
        diff_vec = dA - dB
        bitwise = sorted(A) == sorted(B) and all(torch.equal(A[k], B[k]) for k in A)
        max_abs = max(float((A[k] - B[k]).abs().max()) for k in A)
        T_raw = float(torch.linalg.norm(dA + dB))
        selected_T = None
        if res.get("used_best_iter") is not None:
            matches = [h for h in res["history"] if h["iter"] == res["used_best_iter"]]
            if matches:
                selected_T = float(matches[0]["T_norm"])
        if selected_T is None and res.get("history"):
            selected_T = float(res["history"][-1]["T_norm"])
        # check 00 reproduction against x0 (weighted sum in fp32, tolerance)
        agg00 = {}
        for k in x0:
            acc = torch.zeros_like(x0[k], dtype=torch.float32)
            for st in normals:
                acc = acc + st[k] * 0.1
            agg00[k] = acc
        agg00_max = max(float((agg00[k] - x0[k]).abs().max()) for k in x0)
        row.update({
            "A_len_recalc": norm_A,
            "B_len_recalc": norm_B,
            "A_len_stored": res.get("geometry", {}).get("upload_A_delta_F_norm"),
            "B_len_stored": res.get("geometry", {}).get("upload_B_delta_F_norm"),
            "A_over_M": norm_A / M,
            "B_over_M": norm_B / M,
            "A_within_M": bool(norm_A <= M * (1 + 1e-9)),
            "B_within_M": bool(norm_B <= M * (1 + 1e-9)),
            "A_B_bitwise_equal": bool(bitwise),
            "A_B_max_abs_diff": max_abs,
            "A_B_factor_diff_norm": float(torch.linalg.norm(diff_vec)),
            "A_B_effective_diff_norm": math.sqrt(eff_diff_sq(A, B)),
            "T_raw_norm": T_raw,
            "T_over_R_T_raw": T_raw / float(res["R_T"]),
            "T_selected_stored": selected_T,
            "T_over_R_T_selected": (selected_T / float(res["R_T"])) if selected_T else None,
            "T_vs_stored_selected_diff": abs(T_raw - selected_T) if selected_T is not None else None,
            "agg00_max_abs_vs_x0": agg00_max,
        })
        hist_rows.append(row)
        hist_by_run[name] = row

    # paired Dolly recheck against E12 audit rows
    paired_rows = []
    for hist_name, group in PAIRED_REGION.items():
        h = hist_by_run.get(hist_name)
        e = e12_audit.get(group)
        if not h or not e:
            continue
        e_norms = e["normal_lengths"]
        h_norms = h.get("normal_norms") or []
        max_ndiff = max((abs(a - b) for a, b in zip(h_norms, e_norms)), default=None) if h_norms else None
        paired_rows.append({
            "historical_run": hist_name, "e12_group": group,
            "historical_M": h.get("M_recalc"), "e12_M": e["M"],
            "M_abs_diff": abs((h.get("M_recalc") or 0) - e["M"]),
            "normal_norms_max_abs_diff": max_ndiff,
            "historical_upload_A_len": h.get("A_len_recalc"),
            "historical_upload_A_over_M": h.get("A_over_M"),
            "historical_T_over_2M": h.get("T_over_R_T_raw"),
            "e12_U_ref_len": e["candidate_lengths"]["U_ref"],
            "e12_U_ref_over_M": e["length_over_M"]["U_ref"],
            "e12_T_norm": e["original_20x2"]["T_norm"],
            "e12_T_over_2M": e["original_20x2"]["T_over_2M"],
            "e12_M1_len": e["candidate_lengths"]["M1"],
            "e12_M1_over_M": e["length_over_M"]["M1"],
            "e12_W1_len": e["candidate_lengths"]["W1"],
            "e12_W1_over_M": e["length_over_M"]["W1"],
        })

    # E12 factor vs effective-weight comparison from frozen geometry.json (read-only)
    eff_rows = []
    for group in sorted(e12_audit):
        geo_path = args.e12_work / "geometry" / group / "geometry.json"
        if not geo_path.is_file():
            continue
        geo = json.loads(geo_path.read_text(encoding="utf-8"))
        row = next(x for x in geo["pairs"] if x["pair_id"] == "M1W1")
        eff_rows.append({
            "group": group,
            "A_factor_len": row["A_delta_norm"],
            "A_effective_len": row["A_effective_delta_norm"],
            "A_effective_over_factor": row["A_effective_delta_norm"] / row["A_delta_norm"],
            "B_factor_len": row["B_delta_norm"],
            "B_effective_len": row["B_effective_delta_norm"],
            "B_effective_over_factor": row["B_effective_delta_norm"] / row["B_delta_norm"],
            "recovery_F_rel": row["recovery_error_F_rel"],
            "recovery_eff_rel": row["recovery_error_eff_rel"],
            "recovery_F_abs": row["recovery_error_F_abs"],
            "recovery_eff_abs": row["recovery_error_eff_abs"],
            "factor_denominator": geo["denominators"]["factor_U_vs_G00"],
            "effective_denominator": geo["denominators"]["effective_U_vs_G00"],
            "geometry_sha256": sha_file(geo_path),
        })

    summary = {
        "audit": "E11/E12 historical consistency",
        "frozen_wp3_runs_expected": FROZEN_WP3_RUNS,
        "frozen_wp3_runs_found": [r for r in FROZEN_WP3_RUNS if r in hist_by_run],
        "paired_groups_checked": [r["e12_group"] for r in paired_rows],
        "all_historical_AB_bitwise_equal": all(r.get("A_B_bitwise_equal") for r in hist_rows),
        "all_historical_uploads_within_M": all(r.get("A_within_M") and r.get("B_within_M") for r in hist_rows),
        "historical_code_sha256": sha_file(ROOT / "scripts/stability/construct_single_round.py"),
        "e12_geometry_code_sha256": sha_file(ROOT / "scripts/e12/tasks/compute_geometry.py"),
        "e12_trainer_code_sha256": sha_file(ROOT / "scripts/e12/tasks/train_geometry_candidates.py"),
        "e12_audit_commit": "48ab488742e5dad03d99cfb0e657ded65bfec757",
    }

    (out / "historical_runs.json").write_text(json.dumps(hist_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "paired_dolly_recheck.json").write_text(json.dumps(paired_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "e12_factor_vs_effective.json").write_text(json.dumps(eff_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        keys = list(rows[0].keys())
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                                 for k, v in row.items()})

    write_csv(out / "historical_runs.csv", hist_rows)
    write_csv(out / "paired_dolly_recheck.csv", paired_rows)
    write_csv(out / "e12_factor_vs_effective.csv", eff_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
