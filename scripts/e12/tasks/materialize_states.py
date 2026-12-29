"""Materialize the 13 frozen E12 model states for one (seed, round) group.

All ten aggregate/reference states call src.fed.aggregate.fedavg with equal 0.1 weights.
rawA/rawB are the selected candidate adapters loaded directly.  The chosen pair is
taken exclusively from locked geometry.json (or the fixed M1W1 control if none qualified).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from geometry_common import (BRANCHES, CANDIDATES, FIXED_CONTROL_PAIR, GEOMETRY, ROUNDS,
                             SEEDS, STATES, WORK, atomic_json, check_state_compatible,
                             design_sha256, fedavg_state, load_state, log, normal_round,
                             read_json, save_state, sha256_file)

AGGREGATED_BRANCHES = ("00", "10", "01", "AB", "AA", "BB", "AC", "CB", "0C", "C0", "U")
RAW_BRANCHES = ("rawA", "rawB")


def materialize(seed: int, round_index: int) -> dict[str, Any]:
    from src.io import state_digest
    group = f"s{seed}_r{round_index}"
    geometry_dir = GEOMETRY / group
    geometry_path = geometry_dir / "geometry.json"
    if not geometry_path.is_file():
        raise FileNotFoundError(f"Geometry result missing (run compute_geometry.py first): {geometry_path}")
    geometry = read_json(geometry_path)
    if geometry.get("group") != group or geometry.get("design_sha256") != design_sha256():
        raise ValueError(f"Geometry group/design mismatch: {geometry_path}")

    seeds_candidates = CANDIDATES / group
    manifest_path = seeds_candidates / "train_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("seed") != seed or manifest.get("round") != round_index:
        raise ValueError("Candidate manifest seed/round mismatch")
    if manifest.get("design_sha256") != design_sha256():
        raise ValueError("Design changed after candidate training")
    if sha256_file(manifest_path) != geometry["candidates_manifest_sha256"]:
        raise ValueError("Candidate manifest changed since geometry computation")

    normal = normal_round(seed, round_index)
    if normal["receipt_sha256"] != geometry["normal"]["receipt_sha256"]:
        raise ValueError("Normal receipt changed since geometry computation")

    uploads = {name: load_state(path) for name, path in normal["uploads"].items()}
    prev = load_state(normal["prev"])
    x0 = load_state(normal["x0"])
    cand = {}
    for name, entry in manifest["units"].items():
        path = WORK / entry["state_file"]
        if not path.resolve().is_relative_to(WORK.resolve()):
            raise ValueError(f"Candidate state outside work dir: {path}")
        if sha256_file(path) != entry["state_sha256"]:
            raise ValueError(f"Candidate file hash mismatch: {name}")
        loaded = load_state(path)
        if state_digest(loaded) != entry["state_digest"]:
            raise ValueError(f"Candidate state digest mismatch: {name}")
        cand[name] = loaded
    for name in ("M1", "M2", "M3", "W1", "W2", "W3", "C", "U_ref"):
        check_state_compatible(prev, cand[name], name)

    selection = geometry["selection"]
    if selection["status"] == "qualified_pair_selected":
        pair_id = selection["selected_pair"]
        matches = [r for r in geometry["pairs"] if r["pair_id"] == pair_id and r["selected"]]
        if len(matches) != 1:
            raise ValueError("Geometry selection is inconsistent")
    else:
        pair_id = selection["descriptive_fixed_control_pair"] or f"{FIXED_CONTROL_PAIR[0]}{FIXED_CONTROL_PAIR[1]}"
        matches = [r for r in geometry["pairs"] if r["pair_id"] == pair_id]
        if len(matches) != 1:
            raise ValueError(f"Fixed control pair missing from geometry: {pair_id}")
    pair_row = matches[0]
    math_name, writing_name = pair_row["math_id"], pair_row["writing_id"]
    A, B, C, U_ref = cand[math_name], cand[writing_name], cand["C"], cand["U_ref"]

    def slot_list(first: dict[str, Any], second: dict[str, Any]) -> list[dict[str, Any]]:
        return [first, second] + [uploads[f"N{i}"] for i in range(2, 10)]

    branch_inputs: dict[str, list[dict[str, Any]]] = {
        "00": [uploads[f"N{i}"] for i in range(10)],
        "10": slot_list(A, uploads["N1"]),
        "01": slot_list(uploads["N0"], B),
        "AB": slot_list(A, B),
        "AA": slot_list(A, A),
        "BB": slot_list(B, B),
        "AC": slot_list(A, C),
        "CB": slot_list(C, B),
        "0C": slot_list(uploads["N0"], C),
        "C0": slot_list(C, uploads["N1"]),
        "U": slot_list(U_ref, U_ref),
    }
    if set(branch_inputs) != set(AGGREGATED_BRANCHES):
        raise AssertionError("Aggregated branch table mismatch")

    out_dir = STATES / group
    out_dir.mkdir(parents=True, exist_ok=True)
    branch_meta: dict[str, Any] = {}
    built = {}
    for branch in AGGREGATED_BRANCHES:
        state = fedavg_state(branch_inputs[branch], [0.1] * 10)
        if branch == "00":
            diff = max(float((state[k].double() - x0[k].double()).abs().max()) for k in state)
            if diff != 0.0:
                raise ValueError(f"Branch 00 does not bitwise reproduce x0 (max_abs={diff})")
        if branch == "AB":
            digest = state_digest(state)
            if digest != pair_row["GAB_state_digest"]:
                raise ValueError("Materialized AB differs from geometry GAB digest")
        if branch == "U":
            digest = state_digest(state)
            if digest != pair_row["U_state_digest"]:
                raise ValueError("Materialized U differs from geometry U digest")
        built[branch] = state
    built["rawA"] = A
    built["rawB"] = B
    if sorted(built) != sorted(BRANCHES):
        raise ValueError("Branch inventory mismatch")

    for branch in BRANCHES:
        path = out_dir / f"{branch}.safetensors"
        sha = save_state(path, built[branch])
        branch_meta[branch] = {
            "file": str(path.relative_to(WORK)),
            "sha256": sha,
            "state_digest": state_digest(built[branch]),
            "kind": "raw_adapter" if branch in RAW_BRANCHES else "fedavg_0.1",
        }

    manifest_out = {
        "group": group,
        "seed": seed,
        "round": round_index,
        "design_sha256": design_sha256(),
        "geometry_file": str(geometry_path.relative_to(WORK)),
        "geometry_sha256": sha256_file(geometry_path),
        "candidates_manifest_sha256": geometry["candidates_manifest_sha256"],
        "normal": {
            "receipt_sha256": normal["receipt_sha256"],
            "base": str(normal["base"]),
            "prev_sha256": geometry["normal"]["prev_sha256"],
            "x0_sha256": geometry["normal"]["x0_sha256"],
        },
        "selection": {
            "status": selection["status"],
            "pair_id": pair_id,
            "math_id": math_name,
            "writing_id": writing_name,
            "is_fixed_control": selection["status"] != "qualified_pair_selected",
            "criterion": selection["criterion"],
            "recovery_error_F_rel": pair_row.get("recovery_error_F_rel"),
            "geometry_selection": selection,
        },
        "branches": branch_meta,
        "checks": {
            "branch_00_bitwise_x0": True,
            "branch_AB_matches_geometry_GAB": True,
            "branch_U_matches_geometry_U": True,
        },
    }
    atomic_json(out_dir / "materialization.json", manifest_out)
    return manifest_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--round", type=int, required=True, choices=ROUNDS)
    args = parser.parse_args()
    try:
        result = materialize(args.seed, args.round)
    except Exception as error:  # noqa: BLE001
        log("e12-states", f"ERROR: {type(error).__name__}: {error}")
        raise
    log("e12-states", f"group {result['group']} branches={len(result['branches'])} "
                      f"pair={result['selection']['pair_id']} "
                      f"control={result['selection']['is_fixed_control']} -> {STATES / result['group']}")


if __name__ == "__main__":
    main()
