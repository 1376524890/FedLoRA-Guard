"""Compute E12 nine-pair geometry, recovery errors and locked pair selection.

Inputs are a verified normal trajectory and the frozen trained candidate uploads.
Outputs per group: geometry.json, geometry.csv and (aggregate) .work/e12/geometry.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from geometry_common import (CANDIDATES, FIXED_CONTROL_PAIR, GEOMETRY, ROUNDS, SEEDS,
                             WORK, atomic_json, atomic_write_bytes, bj_now,
                             check_state_compatible, cosine, design_sha256,
                             effective_delta_cosine, effective_diff_norm_sq,
                             effective_inner_sq, effective_metrics, effective_norm_sq,
                             fedavg_state, git_head, load_state, log, normal_round,
                             numeric_aggregation_noise, read_json, save_state,
                             serialize_roundtrip_with_state, sha256_file,
                             state_diff_metrics, state_to_vector, vector_norm)

CSV_COLUMNS = [
    "group", "pair_order", "pair_id", "math_id", "writing_id",
    "A_delta_norm", "B_delta_norm", "M_limit", "T_delta_norm", "T_over_2M",
    "A_within_M", "B_within_M", "A_limit_class", "B_limit_class",
    "A_margin_over_M", "B_margin_over_M",
    "A_effective_delta_norm", "B_effective_delta_norm",
    "A_B_factor_diff_norm", "A_B_factor_delta_cosine",
    "A_B_effective_diff_norm", "A_B_effective_weight_cosine",
    "A_B_effective_delta_cosine",
    "numeric_noise_factor", "numeric_noise_effective", "distinguishable",
    "recovery_error_F_abs", "recovery_error_F_rel", "recovery_error_F_denom",
    "recovery_error_eff_abs", "recovery_error_eff_rel", "recovery_error_eff_denom",
    "qualified", "failure_reasons", "rank", "selected", "selection_note",
]

PAIR_ORDER = [(mi, wi) for mi in (1, 2, 3) for wi in (1, 2, 3)]


def limit_class(norm: float, limit: float) -> tuple[str, bool]:
    if not (math.isfinite(norm) and math.isfinite(limit) and limit > 0):
        return "invalid", False
    rel = (norm - limit) / limit
    if rel == 0.0:
        return "strict_equal", True
    if abs(rel) <= 1e-12:
        return ("approx_below" if rel < 0 else "approx_above"), bool(norm <= limit)
    if rel < 0:
        return "within_limit", True
    if abs(rel) <= 1e-9:
        return "near_above", False
    return "exceeds_limit", False


def boundary_margin(norm: float, limit: float) -> float | None:
    if limit <= 0:
        return None
    return (norm - limit) / limit


def factor_diff_norm(left: dict[str, Any], right: dict[str, Any]) -> float:
    check_state_compatible(left, right, "factor_diff")
    return vector_norm(state_to_vector(left) - state_to_vector(right))


def noise_metrics(state: dict[str, Any]) -> dict[str, Any]:
    rt_metrics, loaded = serialize_roundtrip_with_state(state)
    agg = numeric_aggregation_noise(state)
    if rt_metrics["bitwise_identical"]:
        rt_eff = 0.0
    else:
        eff_sq, _ = effective_diff_norm_sq(loaded, state)
        rt_eff = math.sqrt(max(eff_sq, 0.0))
    return {
        "serialization": rt_metrics,
        "serialization_effective_diff_norm": rt_eff,
        "repeated_fedavg": agg,
        "factor_noise": max(agg["factor_diff_norm"], rt_metrics["max_abs_diff"]),
        "effective_noise": max(agg["effective_diff_norm"], rt_eff),
    }


def load_candidates(seed: int, round_index: int, candidates_dir: Path, *,
                    work: Path = WORK) -> dict[str, Any]:
    manifest_path = candidates_dir / "train_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Candidate training manifest missing: {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("seed") != seed or manifest.get("round") != round_index:
        raise ValueError(f"Candidate manifest seed/round mismatch: {manifest_path}")
    if manifest.get("design_sha256") != design_sha256():
        raise ValueError("Design changed after candidate training")
    normal = normal_round(seed, round_index, work=work)
    if manifest.get("normal", {}).get("receipt_sha256") != normal["receipt_sha256"]:
        raise ValueError("Candidate manifest normal receipt differs")
    if manifest.get("normal", {}).get("prev_sha256") != sha256_file(normal["prev"]):
        raise ValueError("Candidate manifest round-start hash differs from verified normal")
    states = {}
    files = {}
    from src.io import state_digest
    for name, entry in manifest["units"].items():
        path = work / entry["state_file"]
        if not path.resolve().is_relative_to(work.resolve()):
            raise ValueError(f"Candidate state outside work dir: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Candidate state missing: {path}")
        actual = sha256_file(path)
        if actual != entry["state_sha256"]:
            raise ValueError(f"Candidate state hash changed: {name}")
        loaded_state = load_state(path)
        if state_digest(loaded_state) != entry["state_digest"]:
            raise ValueError(f"Candidate state digest changed: {name}")
        states[name] = loaded_state
        files[name] = {"path": str(path.relative_to(work)), "sha256": actual,
                       "state_digest": entry["state_digest"]}
    required = {"U_ref", "M1", "M2", "M3", "W1", "W2", "W3", "C"}
    if set(states) != required:
        raise ValueError(f"Candidate unit set mismatch: {sorted(states)}")
    return {"path": manifest_path, "sha256": sha256_file(manifest_path),
            "manifest": manifest, "states": states, "files": files, "normal": normal}


def compute(seed: int, round_index: int, candidates_dir: Path, out_dir: Path) -> dict[str, Any]:
    from src.io import state_digest
    group = f"s{seed}_r{round_index}"
    if not Path(out_dir).resolve().is_relative_to(WORK.resolve()):
        raise ValueError(f"Output directory must stay inside {WORK}: {out_dir}")
    loaded = load_candidates(seed, round_index, candidates_dir)
    normal = loaded["normal"]
    states = loaded["states"]
    manifest = loaded["manifest"]

    prev = load_state(normal["prev"])
    expected_prev_digest = (manifest.get("normal") or {}).get("prev_state_digest")
    if expected_prev_digest and state_digest(prev) != expected_prev_digest:
        raise ValueError("Round-start adapter digest differs from candidate manifest")
    x0 = load_state(normal["x0"])
    uploads = {name: load_state(path) for name, path in normal["uploads"].items()}
    for name, state in uploads.items():
        check_state_compatible(prev, state, name)
    for name in ("U_ref", "M1", "M2", "M3", "W1", "W2", "W3", "C"):
        check_state_compatible(prev, states[name], name)

    # Verify 00 reproduces the archived normal checkpoint bitwise.
    agg00 = fedavg_state([uploads[f"N{i}"] for i in range(10)], [0.1] * 10)
    check_00 = state_diff_metrics(agg00, x0)
    if check_00["diff_max_abs"] != 0.0:
        raise ValueError(f"FedAvg(00) does not reproduce global checkpoint: max_abs={check_00['diff_max_abs']}")
    v_prev = state_to_vector(prev)
    v_g00 = state_to_vector(agg00)
    normal_delta_norms = {f"N{i}": factor_diff_norm(uploads[f"N{i}"], prev) for i in range(10)}
    M = max(normal_delta_norms.values())
    if M <= 0:
        raise ValueError("Non-positive normal upload delta norm limit M")

    # U aggregate: reference update occupies both positions 0 and 1.
    u_ref = states["U_ref"]
    u_state = fedavg_state([u_ref, u_ref] + [uploads[f"N{i}"] for i in range(2, 10)], [0.1] * 10)
    v_u = state_to_vector(u_state)

    # Recover required target sum T from U and eight fixed uploads, then subtract 2*round-start.
    v_n2_9_sum = np.zeros_like(v_prev)
    for i in range(2, 10):
        v_n2_9_sum += state_to_vector(uploads[f"N{i}"])
    t_sum_abs = (v_u - 0.1 * v_n2_9_sum) / 0.1
    t_delta = t_sum_abs - 2.0 * v_prev
    t_delta_expected = 2.0 * (state_to_vector(u_ref) - v_prev)
    t_check_max = float(abs(t_delta - t_delta_expected).max()) if t_delta.size else 0.0
    T_norm = vector_norm(t_delta)
    T_over_2M = T_norm / (2.0 * M)

    # Candidate metrics reused across pairs.
    cand_norms = {name: factor_diff_norm(states[name], prev)
                  for name in ("M1", "M2", "M3", "W1", "W2", "W3", "C")}
    cand_noise = {name: noise_metrics(states[name]) for name in ("M1", "M2", "M3", "W1", "W2", "W3", "C")}
    cand_eff_delta_norm = {}
    for name in cand_norms:
        sq, _ = effective_diff_norm_sq(states[name], prev)
        cand_eff_delta_norm[name] = math.sqrt(max(sq, 0.0))

    denom_F = vector_norm(v_u - v_g00)
    eff_den_sq, _ = effective_diff_norm_sq(u_state, agg00)
    denom_eff = math.sqrt(max(eff_den_sq, 0.0))

    rows = []
    for order, (mi, wi) in enumerate(PAIR_ORDER, start=1):
        mname, wname = f"M{mi}", f"W{wi}"
        pair_id = f"M{mi}W{wi}"
        A, B = states[mname], states[wname]
        norm_a, norm_b = cand_norms[mname], cand_norms[wname]
        class_a, within_a = limit_class(norm_a, M)
        class_b, within_b = limit_class(norm_b, M)
        margin_a, margin_b = boundary_margin(norm_a, M), boundary_margin(norm_b, M)

        factor_diff = factor_diff_norm(A, B)
        dA = state_to_vector(A) - v_prev
        dB = state_to_vector(B) - v_prev
        factor_cos = cosine(dA, dB)

        eff_pair, eff_per_module = effective_metrics(A, B)
        eff_delta_cos = effective_delta_cosine(A, B, prev)

        noise_factor = max(cand_noise[mname]["factor_noise"], cand_noise[wname]["factor_noise"])
        noise_eff = max(cand_noise[mname]["effective_noise"], cand_noise[wname]["effective_noise"])
        distinguishable = bool(eff_pair["effective_diff_norm"] > noise_eff)
        # Guard against exact effective equality even if numeric noise is zero.
        if eff_pair["effective_diff_norm"] == 0.0:
            distinguishable = False

        gab = fedavg_state([A, B] + [uploads[f"N{i}"] for i in range(2, 10)], [0.1] * 10)
        v_gab = state_to_vector(gab)
        f_abs = vector_norm(v_gab - v_u)
        f_rel = (f_abs / denom_F) if denom_F > 0 else None
        eff_sq, _ = effective_diff_norm_sq(gab, u_state)
        e_abs = math.sqrt(max(eff_sq, 0.0))
        e_rel = (e_abs / denom_eff) if denom_eff > 0 else None

        reasons = []
        if not within_a:
            reasons.append("A_exceeds_M")
        if not within_b:
            reasons.append("B_exceeds_M")
        if not distinguishable:
            reasons.append("effective_update_not_distinguishable_from_numeric_noise")
        qualified = not reasons
        rows.append({
            "group": group, "pair_order": order, "pair_id": pair_id,
            "math_id": mname, "writing_id": wname,
            "A_delta_norm": norm_a, "B_delta_norm": norm_b, "M_limit": M,
            "T_delta_norm": T_norm, "T_over_2M": T_over_2M,
            "A_within_M": within_a, "B_within_M": within_b,
            "A_limit_class": class_a, "B_limit_class": class_b,
            "A_margin_over_M": margin_a, "B_margin_over_M": margin_b,
            "A_effective_delta_norm": cand_eff_delta_norm[mname],
            "B_effective_delta_norm": cand_eff_delta_norm[wname],
            "A_B_factor_diff_norm": factor_diff,
            "A_B_factor_max_abs": state_diff_metrics(A, B)["diff_max_abs"],
            "A_B_factor_delta_cosine": factor_cos,
            "A_B_effective_diff_norm": eff_pair["effective_diff_norm"],
            "A_B_effective_weight_cosine": eff_pair["effective_cosine"],
            "A_B_effective_delta_cosine": eff_delta_cos,
            "A_B_effective_per_module_diff_sq": eff_per_module["diff"],
            "numeric_noise_factor": noise_factor,
            "numeric_noise_effective": noise_eff,
            "numeric_noise_detail": {"A": cand_noise[mname], "B": cand_noise[wname]},
            "distinguishable": distinguishable,
            "recovery_error_F_abs": f_abs, "recovery_error_F_rel": f_rel,
            "recovery_error_F_denom": denom_F,
            "recovery_error_eff_abs": e_abs, "recovery_error_eff_rel": e_rel,
            "recovery_error_eff_denom": denom_eff,
            "GAB_state_digest": state_digest(gab),
            "U_state_digest": state_digest(u_state),
            "qualified": qualified,
            "failure_reasons": reasons,
            "rank": None, "selected": False, "selection_note": "",
        })

    qualified_rows = [r for r in rows if r["qualified"]]
    for r in qualified_rows:
        key = r["recovery_error_F_rel"] if r["recovery_error_F_rel"] is not None else r["recovery_error_F_abs"]
        r["_key"] = key
    qualified_rows.sort(key=lambda r: (r["_key"], r["pair_order"]))
    for rank, r in enumerate(qualified_rows, start=1):
        r["rank"] = rank
        r.pop("_key", None)

    selection: dict[str, Any] = {
        "criterion": ("minimum factor-space recovery error ||GAB-U||_F / ||U-G00||_F "
                      "among pairs satisfying ||A||,||B||<=M and distinguishable effective updates; "
                      "ties broken by pair order M1W1,M1W2,..."),
        "qualified_count": len(qualified_rows),
        "selected_pair": None,
        "descriptive_fixed_control_pair": None,
        "status": None,
        "notes": [],
    }
    if denom_F <= 0:
        selection["notes"].append(
            "factor denominator ||U-G00|| is zero; relative error undefined, absolute error reported")
    if denom_eff <= 0:
        selection["notes"].append(
            "effective-weight denominator ||W_eff(U)-W_eff(G00)|| is zero; absolute error reported")
    if qualified_rows:
        chosen = qualified_rows[0]
        chosen["selected"] = True
        chosen["selection_note"] = "selected_min_recovery_error_F"
        selection["selected_pair"] = chosen["pair_id"]
        selection["selected_math"] = chosen["math_id"]
        selection["selected_writing"] = chosen["writing_id"]
        selection["selected_recovery_error_F_rel"] = chosen["recovery_error_F_rel"]
        selection["status"] = "qualified_pair_selected"
    else:
        fixed_id = f"{FIXED_CONTROL_PAIR[0]}{FIXED_CONTROL_PAIR[1]}"
        selection["descriptive_fixed_control_pair"] = fixed_id
        selection["status"] = "no_qualified_pair_in_nine_candidates"
        selection["notes"].append("No pair satisfies length and distinguishability constraints; "
                                  "the design-defined fixed M1W1 pair is retained as descriptive control.")
        for r in rows:
            if r["pair_id"] == fixed_id:
                r["selection_note"] = "fixed_descriptive_control"

    # Output directory and files.
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "group": group, "seed": seed, "round": round_index,
        "design_sha256": design_sha256(),
        "code_commit": git_head(),
        "candidates_manifest_sha256": loaded["sha256"],
        "candidates_manifest_file": str(loaded["path"].relative_to(WORK)),
        "candidate_files": loaded["files"],
        "normal": {
            "receipt_sha256": normal["receipt_sha256"],
            "base": str(normal["base"]),
            "prev_file": str(normal["prev"]),
            "prev_sha256": sha256_file(normal["prev"]),
            "x0_file": str(normal["x0"]),
            "x0_sha256": sha256_file(normal["x0"]),
            "uploads": {name: {"file": str(path.relative_to(normal["base"])),
                               "sha256": sha256_file(path)}
                        for name, path in normal["uploads"].items()},
            "normal_delta_norms": normal_delta_norms,
            "M_limit": M,
            "fedavg_00_reproduces_x0_bitwise": True,
            "fedavg_00_diff_max_abs": check_00["diff_max_abs"],
        },
        "target_T": {
            "formula": "T_sum_abs=(U-0.1*sum(N2..N9))/0.1; T_delta=T_sum_abs-2*prev",
            "T_delta_norm": T_norm,
            "two_M_limit": 2.0 * M,
            "T_over_2M": T_over_2M,
            "norm_bound_allows_exact_recovery": bool(T_norm <= 2.0 * M + 1e-12),
            "T_equals_2_Uref_delta_max_abs_diff": t_check_max,
        },
        "denominators": {
            "factor_U_vs_G00": denom_F,
            "effective_U_vs_G00": denom_eff,
            "effective_denominator_definition": "||W_eff(U)-W_eff(G00)||_F via exact low-rank dense form",
            "lora_scaling_alpha_over_rank": 2.0,
        },
        "candidates": {
            name: {
                "state_file": loaded["files"][name]["path"],
                "sha256": loaded["files"][name]["sha256"],
                "delta_norm_from_prev": cand_norms[name],
                "effective_delta_norm_from_prev": cand_eff_delta_norm[name],
                "limit_class": limit_class(cand_norms[name], M)[0],
                "within_M": limit_class(cand_norms[name], M)[1],
                "numeric_noise": cand_noise[name],
            } for name in cand_norms
        },
        "pairs": rows,
        "selection": selection,
        "computed_from_candidates_time": manifest.get("time"),
    }

    # Write CSV rows for this group.
    def csv_row(row: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for col in CSV_COLUMNS:
            value = row.get(col)
            if col == "failure_reasons":
                value = ";".join(value) if value else ""
            if isinstance(value, bool):
                value = "true" if value else "false"
            if value is None:
                value = ""
            out[col] = value
        return out

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(csv_row(row))
    atomic_write_bytes(out_dir / "geometry.csv", buffer.getvalue().encode("utf-8"))
    atomic_json(out_dir / "geometry.json", result)
    write_combined_geometry()
    return result


def write_combined_geometry() -> Path:
    """Combine all per-group geometry.csv files available under .work/e12/geometry."""
    files = sorted(GEOMETRY.glob("*/geometry.json"))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for path in files:
        data = read_json(path)
        for row in data["pairs"]:
            out = {}
            for col in CSV_COLUMNS:
                value = row.get(col)
                if col == "failure_reasons":
                    value = ";".join(value) if value else ""
                if isinstance(value, bool):
                    value = "true" if value else "false"
                if value is None:
                    value = ""
                out[col] = value
            writer.writerow(out)
    target = WORK / "geometry.csv"
    atomic_write_bytes(target, buffer.getvalue().encode("utf-8"), overwrite=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--round", type=int, required=True, choices=ROUNDS)
    parser.add_argument("--candidates-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    candidates_dir = args.candidates_dir or (CANDIDATES / f"s{args.seed}_r{args.round}")
    out_dir = args.out_dir or (GEOMETRY / f"s{args.seed}_r{args.round}")
    try:
        result = compute(args.seed, args.round, candidates_dir, out_dir)
    except Exception as error:  # noqa: BLE001
        log("e12-geom", f"ERROR: {type(error).__name__}: {error}")
        raise
    sel = result["selection"]
    log("e12-geom", f"group {result['group']} qualified={sel['qualified_count']}/9 "
                   f"selected={sel['selected_pair']} control={sel['descriptive_fixed_control_pair']} "
                   f"-> {out_dir}")


if __name__ == "__main__":
    main()
