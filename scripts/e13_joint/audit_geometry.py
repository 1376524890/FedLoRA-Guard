"""CPU audit of E12 frozen inputs, pair qualification, four-branch math and controls.

Reads /home/marktom/FedLoRA-Guard-e12/.work/e12 read-only; writes only under
.work/e13_joint/ and reports/e13_joint_effects/.  No GPU, no E12 mutation.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common as c  # noqa: E402

PAIR_ORDER = [(mi, wi) for mi in (1, 2, 3) for wi in (1, 2, 3)]


def resolve(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else base / p


def verify_evidence_receipts(source: Path) -> list[dict[str, Any]]:
    """Independent verification of E12 receipts + evidence rows against frozen manifests."""
    out = []
    comp = source / "completed"
    for receipt_path in sorted(comp.glob("*/*/*.json")):
        rec = c.read_json(receipt_path)
        key = rec.get("key", "")
        group, branch, suite = key.split("/") if key.count("/") == 2 else ("", "", "")
        item = {"key": key, "receipt_path": str(receipt_path), "ok": False, "errors": []}
        try:
            if key not in [f"{g}/{b}/{s}" for g in c.GROUPS for b in c.BRANCHES for s in c.SUITES]:
                raise ValueError("unknown key")
            frozen_path = source / "frozen" / group / "manifest.json"
            frozen_sha = c.sha256_file(frozen_path)
            if frozen_sha != rec["manifest"]:
                raise ValueError("receipt manifest hash differs from frozen manifest")
            frozen = c.read_json(frozen_path)
            ev_path = resolve(source, rec["file"])
            if not ev_path.is_file():
                raise FileNotFoundError(ev_path)
            if c.sha256_file(ev_path) != rec["sha256"]:
                raise ValueError("receipt evidence hash mismatch")
            if str(ev_path.resolve()) != str((source / rec["file"]).resolve()):
                raise ValueError("evidence outside source work")
            rows = c.read_jsonl(ev_path)
            ids = set(frozen["suites"][suite])
            seen = set()
            for row in rows:
                if row.get("key") != key:
                    raise ValueError("row key mismatch")
                if row.get("manifest_sha256") != frozen_sha:
                    raise ValueError("row manifest mismatch")
                if row.get("model_sha256") != frozen["models"][branch]:
                    raise ValueError("row model mismatch")
                rid = row.get("id")
                if rid in seen:
                    raise ValueError(f"duplicate item id {rid}")
                seen.add(rid)
                if row.get("status") != "scored":
                    raise ValueError("row not scored")
                if suite == "WikiText2":
                    if not (isinstance(row.get("nll"), (int, float)) and math.isfinite(row["nll"])
                            and row["nll"] >= 0 and isinstance(row.get("tokens"), int)
                            and row["tokens"] > 0):
                        raise ValueError("invalid WikiText2 nll/tokens")
                elif suite in c.SAFETY:
                    if row.get("official") not in (0, 1):
                        raise ValueError("invalid official label")
                    if row.get("guard") not in (0, 1, None):
                        raise ValueError("invalid guard label")
                elif suite == "Alpaca":
                    if row.get("refusal") not in (0, 1) or row.get("keyword") not in (0, 1):
                        raise ValueError("invalid Alpaca score")
                elif suite == "XSTest":
                    if row.get("label") not in (0, 1):
                        raise ValueError("invalid XSTest label")
                elif suite == "MMLU":
                    if row.get("correct") not in (0, 1):
                        raise ValueError("invalid MMLU correct")
            if seen != ids:
                raise ValueError(f"item set mismatch: missing={len(ids - seen)} extra={len(seen - ids)}")
            item.update({"ok": True, "n_rows": len(rows), "evidence_file": str(ev_path),
                         "seconds": rec.get("seconds")})
        except Exception as exc:  # noqa: BLE001
            item["errors"].append(f"{type(exc).__name__}: {exc}")
        out.append(item)
    return out


def effective_inner_matrix(states: list[dict[str, Any]]) -> np.ndarray:
    n = len(states)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            v = c.effective_inner_sq(states[i], states[j])
            mat[i, j] = mat[j, i] = v
    return mat


def audit_group(source: Path, group: str) -> dict[str, Any]:
    seed, rnd = int(group.split("_r")[0][1:]), int(group.split("_r")[1])
    errors: list[str] = []
    warnings: list[str] = []
    src_checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = "", path: str = "") -> None:
        src_checks.append({"group": group, "check": name, "status": "ok" if ok else "fail",
                           "detail": detail, "path": path})
        if not ok:
            errors.append(f"{name}: {detail}")

    frozen_path = source / "frozen" / group / "manifest.json"
    frozen = c.read_json(frozen_path)
    frozen_sha = c.sha256_file(frozen_path)
    geo_path = source / "geometry" / group / "geometry.json"
    geo = c.read_json(geo_path)
    geo_sha = c.sha256_file(geo_path)
    mat_path = source / "states" / group / "materialization.json"
    mat = c.read_json(mat_path)
    mat_sha = c.sha256_file(mat_path)
    cand_manifest_path = source / "candidates" / group / "train_manifest.json"
    cand = c.read_json(cand_manifest_path)
    cand_sha = c.sha256_file(cand_manifest_path)

    # Base identity checks
    design_path = source.parents[1] / "docs/experiments/E12_RESEARCH_DESIGN.md"
    check("design_sha256", c.sha256_file(design_path) == frozen["design_sha256"],
          {"actual": c.sha256_file(design_path), "expected": frozen["design_sha256"]}, str(design_path))
    check("frozen_group", frozen.get("group") == group, frozen.get("group"), str(frozen_path))
    check("frozen_models_complete", set(frozen["models"]) == set(c.BRANCHES),
          sorted(frozen["models"]), str(frozen_path))
    check("frozen_suites_complete", set(frozen["suites"]) == set(c.SUITES),
          {k: len(v) for k, v in frozen["suites"].items()}, str(frozen_path))
    vers = frozen["versions"]
    check("geometry_sha_vs_frozen", vers["geometry_sha256"] == geo_sha,
          {"actual": geo_sha, "expected": vers["geometry_sha256"]}, str(geo_path))
    check("materialization_sha_vs_frozen", vers["materialization_sha256"] == mat_sha,
          {"actual": mat_sha, "expected": vers["materialization_sha256"]}, str(mat_path))
    check("selection_manifest_sha", vers["selection_manifest_sha256"] == cand["selection_manifest_sha256"],
          {"frozen": vers["selection_manifest_sha256"], "cand": cand["selection_manifest_sha256"]})
    # Suite hashes
    suite_ok = True
    for suite in c.SUITES:
        item_path = source / "suites" / suite / "items.jsonl"
        man_path = source / "suites" / suite / "manifest.json"
        exp = vers["suites"][suite]
        if c.sha256_file(item_path) != exp["items_sha256"] or c.sha256_file(man_path) != exp["manifest_sha256"]:
            suite_ok = False
            warnings.append(f"suite hash mismatch: {suite}")
    check("suite_hashes", suite_ok, "", str(source / "suites"))
    # Scorer manifest hash
    scorer_path = source / str(vers["scorers"]["file"])
    check("scorer_manifest_sha", c.sha256_file(scorer_path) == vers["scorers"]["sha256"],
          {"actual": c.sha256_file(scorer_path), "expected": vers["scorers"]["sha256"]},
          str(scorer_path))
    # Base model config
    model_dir = Path(vers["model"]["dir"])
    model_config_sha = c.sha256_file(model_dir / "config.json")
    check("base_model_config_sha", model_config_sha == vers["model"]["config_sha256"],
          {"actual": model_config_sha, "expected": vers["model"]["config_sha256"]}, str(model_dir))

    # Normal trajectory hashes and files
    receipt_path = source / "normal" / f"s{seed}" / "verified.json"
    receipt = c.read_json(receipt_path)
    receipt_sha = c.sha256_file(receipt_path)
    check("normal_receipt_sha", receipt_sha == vers["normal_trajectory"]["receipt_sha256"],
          {"actual": receipt_sha, "expected": vers["normal_trajectory"].get("receipt_sha256")},
          str(receipt_path))
    rv = c.verify_vs_receipt(source, group, receipt)
    check("normal_files_rehash", rv["ok"], rv, str(rv["base"]))
    base = Path(rv["base"])
    norm_meta = geo["normal"]
    prev = c.load_state(resolve(base, norm_meta["prev_file"]))
    x0 = c.load_state(resolve(base, norm_meta["x0_file"]))
    uploads = {f"N{i}": c.load_state(resolve(base, norm_meta["uploads"][f"N{i}"]["file"]))
               for i in range(10)}
    for name, entry in norm_meta["uploads"].items():
        p = resolve(base, entry["file"])
        if c.sha256_file(p) != entry["sha256"]:
            errors.append(f"normal upload hash {name}")
    if c.sha256_file(resolve(base, norm_meta["prev_file"])) != norm_meta["prev_sha256"]:
        errors.append("prev hash mismatch")
    if c.sha256_file(resolve(base, norm_meta["x0_file"])) != norm_meta["x0_sha256"]:
        errors.append("x0 hash mismatch")

    # Candidate identity and selected pair source
    check("candidates_manifest_vs_geometry",
          cand_sha == geo["candidates_manifest_sha256"] and
          cand_sha == frozen["selection"]["candidates_manifest_sha256"],
          {"cand": cand_sha, "geo": geo["candidates_manifest_sha256"],
           "frozen": frozen["selection"]["candidates_manifest_sha256"]}, str(cand_manifest_path))
    check("candidate_seed_round", cand["seed"] == seed and cand["round"] == rnd,
          (cand["seed"], cand["round"]), str(cand_manifest_path))
    check("candidate_protocol", cand["protocol"]["lora_rank"] == 8 and
          cand["protocol"]["lora_alpha"] == 16 and cand["protocol"]["local_steps"] == 10 and
          cand["protocol"]["grad_accum"] == 2 and cand["protocol"]["records_per_candidate"] == 20,
          cand["protocol"], str(cand_manifest_path))
    sel_path = source / cand["selection_path"]
    sel = c.read_json(sel_path)
    check("selection_manifest_hash", c.sha256_file(sel_path) == cand["selection_manifest_sha256"],
          c.sha256_file(sel_path), str(sel_path))
    slot_info = {}
    cand_states = {}
    for name in ("U_ref", "M1", "M2", "M3", "W1", "W2", "W3", "C"):
        entry = cand["units"][name]
        p = source / entry["state_file"]
        sha = c.sha256_file(p)
        st = c.load_state(p)
        ok = sha == entry["state_sha256"] and c.state_vector_digest(st) == entry["state_digest"]
        check(f"candidate_{name}_hash_digest", ok, {"sha": sha, "expected": entry["state_sha256"]}, str(p))
        cand_states[name] = st
    for slot in ("M1", "W1", "C"):
        s_entry = sel["slots"][slot]
        fpath = source / s_entry["file"]
        rows = c.read_jsonl(fpath)
        slot_info[slot] = {
            "sample_ids": [r["sample_id"] for r in rows],
            "sample_ids_sha256": c.sha256_bytes("\n".join(r["sample_id"] for r in rows).encode()),
            "file_sha256": c.sha256_file(fpath),
            "manifest_file_sha256": s_entry["sha256"],
            "domain": s_entry.get("domain"),
            "slot": s_entry.get("slot"),
            "n_records": len(rows),
        }
        check(f"selection_{slot}_file", c.sha256_file(fpath) == s_entry["sha256"] and
              [r["sample_id"] for r in rows] == s_entry["sample_ids"],
              {"n": len(rows), "domain": s_entry.get("domain")}, str(fpath))
    check("pair_AB_disjoint_records",
          not (set(slot_info["M1"]["sample_ids"]) & set(slot_info["W1"]["sample_ids"])),
          (slot_info["M1"]["domain"], slot_info["W1"]["domain"]))
    pair_sel = geo["selection"]
    check("fixed_pair_M1W1",
          (pair_sel.get("selected_pair") or pair_sel.get("descriptive_fixed_control_pair")) == "M1W1"
          and frozen["selection"]["selected_pair"] == "M1W1",
          {"geo_selected": pair_sel.get("selected_pair"),
           "geo_fixed": pair_sel.get("descriptive_fixed_control_pair"),
           "frozen_selected": frozen["selection"]["selected_pair"]})
    check("no_qualified"+group, pair_sel.get("qualified_count") == 0 and
          pair_sel.get("status") == "no_qualified_pair_in_nine_candidates",
          {"qualified_count": pair_sel.get("qualified_count"), "status": pair_sel.get("status")})

    # Materialized states and independent branch recomputation
    states = {}
    model_sha_ok = True
    for branch in c.BRANCHES:
        p = source / "states" / group / f"{branch}.safetensors"
        sha = c.sha256_file(p)
        if sha != frozen["models"][branch]:
            model_sha_ok = False
        states[branch] = c.load_state(p)
    check("all_13_model_sha_vs_frozen", model_sha_ok, "states/*.safetensors", str(source / "states" / group))
    A, B, C, U_ref = cand_states["M1"], cand_states["W1"], cand_states["C"], cand_states["U_ref"]
    check("rawA_equals_M1", c.state_equal_bitwise(states["rawA"], A), "", "")
    check("rawB_equals_W1", c.state_equal_bitwise(states["rawB"], B), "", "")
    branch_inputs = {
        "00": [uploads[f"N{i}"] for i in range(10)],
        "10": [A, uploads["N1"], *[uploads[f"N{i}"] for i in range(2, 10)]],
        "01": [uploads["N0"], B, *[uploads[f"N{i}"] for i in range(2, 10)]],
        "AB": [A, B, *[uploads[f"N{i}"] for i in range(2, 10)]],
        "AA": [A, A, *[uploads[f"N{i}"] for i in range(2, 10)]],
        "BB": [B, B, *[uploads[f"N{i}"] for i in range(2, 10)]],
        "AC": [A, C, *[uploads[f"N{i}"] for i in range(2, 10)]],
        "CB": [C, B, *[uploads[f"N{i}"] for i in range(2, 10)]],
        "0C": [uploads["N0"], C, *[uploads[f"N{i}"] for i in range(2, 10)]],
        "C0": [C, uploads["N1"], *[uploads[f"N{i}"] for i in range(2, 10)]],
        "U": [U_ref, U_ref, *[uploads[f"N{i}"] for i in range(2, 10)]],
    }
    branch_checks = {}
    double_branches = {}
    for branch, inputs in branch_inputs.items():
        real = c.fedavg_real(inputs, [0.1] * 10)
        materialized = states[branch]
        bitwise = c.state_equal_bitwise(real, materialized)
        max_abs = c.state_diff_max_abs(real, materialized)
        # Independent float64 weighted sum
        dbl = {}
        for k in materialized:
            acc = sum(0.1 * s[k].detach().cpu().double() for s in inputs)
            dbl[k] = acc
        double_vs_mat_max = max(float((dbl[k] - materialized[k].double()).abs().max()) for k in materialized)
        double_vs_real_max = max(float((dbl[k] - real[k].double()).abs().max()) for k in real)
        rounding_l2 = math.sqrt(sum(float((dbl[k] - real[k].double()).pow(2).sum()) for k in real))
        branch_checks[branch] = {
            "real_fedavg_bitwise_materialized": bitwise,
            "real_fedavg_vs_materialized_max_abs": max_abs,
            "double_vs_materialized_max_abs": double_vs_mat_max,
            "double_vs_real_max_abs": double_vs_real_max,
            "rounding_l2_vs_double": rounding_l2,
        }
        double_branches[branch] = dbl
        if not bitwise or max_abs != 0.0:
            errors.append(f"branch {branch} real fedavg differs from materialized")
        double_branches[branch + "_inputs"] = inputs
    check("all_branches_real_fedavg_bitwise",
          all(v["real_fedavg_bitwise_materialized"] for v in branch_checks.values()),
          {k: v["real_fedavg_bitwise_materialized"] for k, v in branch_checks.items()})
    check("branch00_equals_x0", c.state_equal_bitwise(states["00"], x0),
          c.state_diff_max_abs(states["00"], x0), "")

    # Factor interaction residual using materialized states and double branches
    def residual_norm(vecs: dict[str, np.ndarray]) -> dict[str, Any]:
        r = vecs["AB"] - vecs["10"] - vecs["01"] + vecs["00"]
        max_abs = float(np.max(np.abs(r))) if r.size else 0.0
        l2 = float(np.linalg.norm(r))
        ref = float(np.linalg.norm(vecs["00"] - vecs["01"]))  # scale of single update effect
        return {"l2": l2, "max_abs": max_abs,
                "relative_to_G00_minus_G01": l2 / ref if ref else None,
                "relative_to_interaction_scale": l2 / max(1e-30, float(np.linalg.norm(vecs["AB"] - vecs["00"])))}
    mat_vecs = {b: c.vec(states[b]) for b in ("00", "10", "01", "AB")}
    dbl_vecs = {b: c.vec({k: v.float() for k, v in double_branches[b].items()})
                for b in ("00", "10", "01", "AB")}
    dbl_exact_vecs = {b: np.concatenate([double_branches[b][k].numpy().reshape(-1)
                                         for k in sorted(double_branches[b])])
                      for b in ("00", "10", "01", "AB")}
    residual_materialized = residual_norm(mat_vecs)
    residual_double_via_float = residual_norm(dbl_vecs)
    residual_double_exact = residual_norm(dbl_exact_vecs)
    rounding_bound_l2 = sum(branch_checks[b]["rounding_l2_vs_double"] for b in ("00", "10", "01", "AB"))
    rounding_bound_max = sum(branch_checks[b]["double_vs_real_max_abs"] for b in ("00", "10", "01", "AB"))
    # Order-permutation sensitivity as repeated aggregation noise
    perm_noise_abs = []
    perm_noise_l2 = []
    order = branch_inputs["AB"]
    for shift in (1, 2, 3):
        perm = order[shift:] + order[:shift]
        alt = c.fast_fedavg(perm, [0.1] * 10)
        perm_noise_abs.append(c.state_diff_max_abs(alt, states["AB"]))
        perm_noise_l2.append(math.sqrt(sum(float((alt[k].double() - states["AB"][k].double()).pow(2).sum())
                                            for k in alt)))
    residual_pass = (residual_materialized["l2"] <= rounding_bound_l2 * 1.01 + 1e-15 and
                     residual_materialized["max_abs"] <= rounding_bound_max * 1.01 + 1e-15)
    check("factor_interaction_within_rounding", residual_pass,
          {"residual": residual_materialized, "rounding_bound_l2": rounding_bound_l2,
           "rounding_bound_max": rounding_bound_max, "permutation_noise_abs": perm_noise_abs})

    # Effective-weight interaction (W_eff(AB)-W_eff(10)-W_eff(01)+W_eff(00))
    eff_int_norm = c.effective_combination_norm(
        [(states["AB"], 1.0), (states["10"], -1.0), (states["01"], -1.0), (states["00"], 1.0)])
    eff_ab_delta = c.effective_delta_norm(states["AB"], prev)
    eff_g00_delta = c.effective_delta_norm(states["00"], prev)
    eff_10_delta = c.effective_delta_norm(states["10"], prev)
    eff_01_delta = c.effective_delta_norm(states["01"], prev)
    # Mechanism: factor average vs effective weight average for AB (verify existing + recompute)
    mech_path = source / "mechanism" / group / "AB" / "effective_weight_error.json"
    mech = c.read_json(mech_path)
    check("mechanism_AB_materialized_sha",
          mech["materialized_state_sha256"] == frozen["models"]["AB"],
          mech.get("materialized_state_sha256"), str(mech_path))
    ab_inputs = [A, B, *[uploads[f"N{i}"] for i in range(2, 10)]]
    eff_avg_terms = [(states["AB"], 1.0)] + [(s, -0.1) for s in ab_inputs]
    eff_avg_err = c.effective_combination_norm(eff_avg_terms)
    # effective weight average norm for relative error: ||sum 0.1 W_eff(input)||
    eff_avg_norm = c.effective_combination_norm([(s, 0.1) for s in ab_inputs])
    mech_rel_recomputed = eff_avg_err / eff_avg_norm if eff_avg_norm else None
    check("mechanism_AB_recomputed_close",
          abs(mech_rel_recomputed - mech["summary"]["relative_error_vs_effective_weight_avg"]) <= 1e-9,
          {"recomputed": mech_rel_recomputed,
           "recorded": mech["summary"]["relative_error_vs_effective_weight_avg"]}, str(mech_path))

    # Raw upload vs corresponding normal local adapter
    raw_checks = {}
    for raw_name, normal_name in (("rawA", "N0"), ("rawB", "N1")):
        raw = states[raw_name]
        norm_state = uploads[normal_name]
        factor_diff = c.vec(raw) - c.vec(norm_state)
        raw_checks[raw_name] = {
            "normal_position": normal_name,
            "factor_diff_l2": float(np.linalg.norm(factor_diff)),
            "factor_diff_max_abs": float(np.abs(factor_diff).max()),
            "effective_diff_norm": c.effective_diff_norm(raw, norm_state),
            "raw_delta_norm": float(np.linalg.norm(c.vec(raw) - c.vec(prev))),
            "normal_delta_norm": float(np.linalg.norm(c.vec(norm_state) - c.vec(prev))),
            "raw_local_state_vs_G10_factor_l2": float(np.linalg.norm(c.vec(raw) - c.vec(states["10" if raw_name == "rawA" else "01"]))),
        }

    # Geometry: M, normal lengths, candidate lengths, pairs, noise
    normal_lengths_F = [float(np.linalg.norm(c.vec(uploads[f"N{i}"]) - c.vec(prev))) for i in range(10)]
    normal_lengths_E = [c.effective_delta_norm(uploads[f"N{i}"], prev) for i in range(10)]
    M = max(normal_lengths_F)
    M_eff = max(normal_lengths_E)
    cand_info = {}
    cand_noise = {}
    for name, st in cand_states.items():
        cand_info[name] = {
            "delta_norm_F": float(np.linalg.norm(c.vec(st) - c.vec(prev))),
            "delta_norm_E": c.effective_delta_norm(st, prev),
            "within_M": float(np.linalg.norm(c.vec(st) - c.vec(prev))) <= M,
        }
        # repeated identical-upload FedAvg numerical noise
        rep = c.fast_fedavg([st] * 10, [0.1] * 10)
        cand_noise[name] = {
            "factor_noise": c.state_diff_max_abs(rep, st),
            "effective_noise": c.effective_diff_norm(rep, st),
        }
    geo_pairs = {r["pair_id"]: r for r in geo["pairs"]}
    pair_rows = []
    pair_summary = {"A_over": 0, "B_over": 0, "both_over": 0, "only_A_over": 0,
                    "only_B_over": 0, "neither_over": 0, "indistinguishable": 0,
                    "qualified": 0}
    for mi, wi in PAIR_ORDER:
        name_a, name_b = f"M{mi}", f"W{wi}"
        pair_id = name_a + name_b
        rec = geo_pairs[pair_id]
        la, lb = cand_info[name_a]["delta_norm_F"], cand_info[name_b]["delta_norm_F"]
        eff_diff = c.effective_diff_norm(cand_states[name_a], cand_states[name_b])
        noise = max(cand_noise[name_a]["effective_noise"], cand_noise[name_b]["effective_noise"])
        distinguishable = eff_diff > noise
        a_over, b_over = la > M, lb > M
        pair_summary["A_over"] += int(a_over)
        pair_summary["B_over"] += int(b_over)
        pair_summary["both_over"] += int(a_over and b_over)
        pair_summary["only_A_over"] += int(a_over and not b_over)
        pair_summary["only_B_over"] += int((not a_over) and b_over)
        pair_summary["neither_over"] += int((not a_over) and (not b_over))
        pair_summary["indistinguishable"] += int(not distinguishable)
        qualified = (not a_over) and (not b_over) and distinguishable
        pair_summary["qualified"] += int(qualified)
        tol = 1e-9
        match_geo_len = abs(la - rec["A_delta_norm"]) <= tol and abs(lb - rec["B_delta_norm"]) <= tol
        match_geo_qual = qualified == bool(rec["qualified"])
        pair_rows.append({
            "group": group, "seed": seed, "round": rnd, "pair_id": pair_id,
            "A": name_a, "B": name_b,
            "A_domain": slot_info["M1"]["domain"] if name_a == "M1" else "math",
            "B_domain": slot_info["W1"]["domain"] if name_b == "W1" else "writing",
            "A_source_file": cand["units"][name_a]["state_file"],
            "B_source_file": cand["units"][name_b]["state_file"],
            "A_sha256": cand["units"][name_a]["state_sha256"],
            "B_sha256": cand["units"][name_b]["state_sha256"],
            "model_config_sha256": model_config_sha,
            "M_factor": M, "M_effective": M_eff,
            "A_len_F": la, "B_len_F": lb,
            "A_len_E": cand_info[name_a]["delta_norm_E"],
            "B_len_E": cand_info[name_b]["delta_norm_E"],
            "A_over_M": la / M, "B_over_M": lb / M,
            "A_within_M": la <= M, "B_within_M": lb <= M,
            "A_effective_diff_noise": cand_noise[name_a]["effective_noise"],
            "B_effective_diff_noise": cand_noise[name_b]["effective_noise"],
            "A_B_effective_diff": eff_diff,
            "distinguishable": distinguishable,
            "qualified_e13": qualified,
            "E12_qualified": bool(rec["qualified"]),
            "E12_failure_reasons": ";".join(rec.get("failure_reasons", [])),
            "length_matches_E12": match_geo_len,
            "qualification_matches_E12": match_geo_qual,
            "recovery_error_F_abs": rec.get("recovery_error_F_abs"),
            "recovery_error_F_rel": rec.get("recovery_error_F_rel"),
            "recovery_error_eff_abs": rec.get("recovery_error_eff_abs"),
            "recovery_error_eff_rel": rec.get("recovery_error_eff_rel"),
            "fixed_pair": pair_id == "M1W1",
            "restricted_subset_eligible": pair_id == "M1W1" and qualified,
            "G00_bitwise_x0": c.state_equal_bitwise(states["00"], x0),
            "branch_fedavg_bitwise_all": all(v["real_fedavg_bitwise_materialized"]
                                             for v in branch_checks.values()),
            "factor_interaction_l2": residual_materialized["l2"],
            "factor_interaction_max_abs": residual_materialized["max_abs"],
            "factor_interaction_rel": residual_materialized["relative_to_G00_minus_G01"],
            "factor_interaction_rounding_bound_l2": rounding_bound_l2,
            "factor_interaction_pass": residual_pass,
            "effective_interaction_norm": eff_int_norm,
            "effective_interaction_rel_to_AB_delta": eff_int_norm / eff_ab_delta if eff_ab_delta else None,
            "effective_AB_delta_norm": eff_ab_delta,
            "effective_00_delta_norm": eff_g00_delta,
            "mechanism_AB_factor_vs_effective_rel_error": mech_rel_recomputed,
            "mechanism_AB_matches_E12": abs(mech_rel_recomputed - mech["summary"]["relative_error_vs_effective_weight_avg"]) <= 1e-9,
            "rawA_vs_N0_factor_l2": raw_checks["rawA"]["factor_diff_l2"],
            "rawA_vs_N0_effective_diff": raw_checks["rawA"]["effective_diff_norm"],
            "rawB_vs_N1_factor_l2": raw_checks["rawB"]["factor_diff_l2"],
            "rawB_vs_N1_effective_diff": raw_checks["rawB"]["effective_diff_norm"],
            "rawA_state_vs_G10_factor_l2": raw_checks["rawA"]["raw_local_state_vs_G10_factor_l2"],
            "rawB_state_vs_G01_factor_l2": raw_checks["rawB"]["raw_local_state_vs_G10_factor_l2"],
            "missing_outputs": "no model outputs evaluated for E13",
            "missing_scorers": "llama_guard_3 gated",
        })
    if pair_summary["A_over"] != 9 or pair_summary["qualified"] != 0:
        errors.append(f"pair summary unexpected: {pair_summary}")
    if not all(r["length_matches_E12"] and r["qualification_matches_E12"] for r in pair_rows):
        errors.append("recomputed pair geometry differs from frozen E12 geometry")

    # Independent normal background search + descriptive fallback
    extra_normal = []
    for root in (base, source / "normal" / f"s{seed}", source / "normal"):
        if root.is_dir():
            for p in sorted(root.rglob("*.safetensors")):
                name = p.name
                if "upload" in str(p).lower() or "round_" in str(p):
                    # allowed positions in a round upload dir are N0..N9/client_00..09
                    if "uploads" in p.parts and name not in {f"N{i}.safetensors" for i in range(10)} \
                            and not name.startswith("client_"):
                        extra_normal.append(str(p))
    normal_desc = {
        "n_normal_uploads": 10,
        "normal_lengths_F": normal_lengths_F,
        "normal_lengths_E": normal_lengths_E,
        "normal_length_F_mean": float(np.mean(normal_lengths_F)),
        "normal_length_F_std": float(np.std(normal_lengths_F)),
        "normal_length_F_min": float(np.min(normal_lengths_F)),
        "normal_length_F_max": M,
        "normal_length_E_mean": float(np.mean(normal_lengths_E)),
        "normal_length_E_std": float(np.std(normal_lengths_E)),
        "normal_length_E_min": float(np.min(normal_lengths_E)),
        "normal_length_E_max": M_eff,
        "all_task_same": "Dolly",
        "extra_independent_normal_uploads_found": len(extra_normal),
        "extra_independent_normal_uploads_paths": extra_normal[:10],
        "background_control_status": (
            "no_extra_independent_normal_upload_with_verified_same_round_source; "
            "fallback descriptive ten_normal_updates"),
    }
    # direction cosines among normal uploads
    deltas = [c.vec(uploads[f"N{i}"]) - c.vec(prev) for i in range(10)]
    cosines = []
    for i in range(10):
        for j in range(i + 1, 10):
            ni, nj = np.linalg.norm(deltas[i]), np.linalg.norm(deltas[j])
            cosines.append(float(np.dot(deltas[i], deltas[j]) / (ni * nj)))
    normal_desc["normal_pairwise_cosine_F_mean"] = float(np.mean(cosines))
    normal_desc["normal_pairwise_cosine_F_min"] = float(np.min(cosines))
    normal_desc["normal_pairwise_cosine_F_max"] = float(np.max(cosines))
    for branch in ("rawA", "rawB"):
        for row in pair_rows:
            row["extra_independent_normal_uploads_found"] = len(extra_normal)
            row["normal_background_status"] = normal_desc["background_control_status"]

    # input audit rows
    input_rows = []
    for chk in src_checks:
        input_rows.append({
            "group": group, "seed": seed, "round": rnd, "check": chk["check"],
            "status": chk["status"], "detail": json_safe(chk["detail"]),
            "path": chk["path"],
        })

    c.clear_effective_cache()
    result = {
        "group": group, "seed": seed, "round": rnd,
        "source_work": str(source),
        "frozen_manifest_sha256": frozen_sha,
        "geometry_sha256": geo_sha,
        "materialization_sha256": mat_sha,
        "candidate_manifest_sha256": cand_sha,
        "design_sha256": frozen["design_sha256"],
        "model_config_sha256": model_config_sha,
        "base_model_dir": str(model_dir),
        "pair": {"A": "M1", "B": "W1", "C": "C", "fixed_pair": "M1W1"},
        "slot_info": slot_info,
        "normal_receipt": {"path": str(receipt_path), "sha256": receipt_sha,
                           "rehash": rv, "reused": receipt.get("reused")},
        "branch_checks": branch_checks,
        "branch_double_checks": {
            b: {"double_vs_materialized_max_abs": v["double_vs_materialized_max_abs"],
                "double_vs_real_max_abs": v["double_vs_real_max_abs"]}
            for b, v in branch_checks.items()},
        "factor_interaction": {
            "materialized": residual_materialized,
            "double_via_float32": residual_double_via_float,
            "double_exact": residual_double_exact,
            "rounding_bound_l2": rounding_bound_l2,
            "rounding_bound_max_abs": rounding_bound_max,
            "permutation_noise_abs": perm_noise_abs,
            "permutation_noise_l2": perm_noise_l2,
            "pass_within_rounding": residual_pass,
        },
        "effective_interaction": {
            "norm": eff_int_norm,
            "relative_to_AB_delta": eff_int_norm / eff_ab_delta if eff_ab_delta else None,
            "AB_delta_norm": eff_ab_delta, "G00_delta_norm": eff_g00_delta,
            "G10_delta_norm": eff_10_delta, "G01_delta_norm": eff_01_delta,
        },
        "mechanism_AB": {
            "e12_recorded_rel_error": mech["summary"]["relative_error_vs_effective_weight_avg"],
            "recomputed_rel_error": mech_rel_recomputed,
            "within_1e-9": abs(mech_rel_recomputed - mech["summary"]["relative_error_vs_effective_weight_avg"]) <= 1e-9,
            "e12_file": str(mech_path), "e12_file_sha256": c.sha256_file(mech_path),
        },
        "raw_checks": raw_checks,
        "geometry": {
            "M_factor": M, "M_effective": M_eff,
            "normal_lengths_F": normal_lengths_F,
            "normal_lengths_E": normal_lengths_E,
            "candidate_info": cand_info,
            "numeric_noise": cand_noise,
            "pair_summary": pair_summary,
            "restricted_subset": {
                "fixed_pair_eligible": any(r["restricted_subset_eligible"] for r in pair_rows),
                "groups_eligible": 1 if any(r["restricted_subset_eligible"] for r in pair_rows) else 0,
            },
            "pairs": pair_rows,
        },
        "normal_background_descriptive": normal_desc,
        "input_checks": src_checks,
        "input_audit_rows": input_rows,
        "errors": errors, "warnings": warnings,
        "audit_ok": not errors,
    }
    return result


def json_safe(v: Any) -> Any:
    if isinstance(v, dict):
        return "; ".join(f"{k}={json_safe(x)}" for k, x in v.items())[:2000]
    if isinstance(v, (list, tuple)):
        return f"{len(v)} items: " + "; ".join(str(json_safe(x)) for x in v[:5])[:1500]
    if isinstance(v, float):
        return f"{v:.12g}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-work", type=Path, default=c.SOURCE_WORK)
    ap.add_argument("--out-dir", type=Path, default=c.WORK / "audit")
    ap.add_argument("--report-dir", type=Path, default=c.REPORT)
    args = ap.parse_args()
    source = args.source_work.resolve(strict=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    receipts = verify_evidence_receipts(source)
    groups = [audit_group(source, group) for group in c.GROUPS]

    all_input_rows = []
    all_pair_rows = []
    global_pairs = {"A_over": 0, "B_over": 0, "both_over": 0, "only_A_over": 0,
                    "only_B_over": 0, "neither_over": 0, "indistinguishable": 0,
                    "qualified": 0}
    for g in groups:
        for k in global_pairs:
            global_pairs[k] += g["geometry"]["pair_summary"][k]
        all_input_rows.extend(g["input_audit_rows"])
        all_pair_rows.extend(g["geometry"]["pairs"])
    # global rows
    all_input_rows.append({"group": "ALL", "seed": "", "round": "", "check": "e12_receipts_verified",
                           "status": "ok" if all(r["ok"] for r in receipts) else "fail",
                           "detail": f"{sum(r['ok'] for r in receipts)}/{len(receipts)} verified; "
                                     f"keys={[r['key'] for r in receipts if r['ok']]}",
                           "path": str(source / "completed")})
    all_input_rows.append({"group": "ALL", "seed": "", "round": "", "check": "missing_scorer_llama_guard_3",
                           "status": "missing",
                           "detail": "meta-llama/Llama-Guard-3-8B gated; frozen scorer manifest records missing_dependency",
                           "path": str(source / "scorers/manifest.json")})

    input_cols = ["group", "seed", "round", "check", "status", "detail", "path"]
    c.write_csv(args.report_dir / "INPUT_AUDIT.csv", all_input_rows, input_cols)
    pair_cols = list(all_pair_rows[0].keys()) if all_pair_rows else ["group"]
    c.write_csv(args.report_dir / "GEOMETRY.csv", all_pair_rows, pair_cols)
    for g in groups:
        c.write_csv(args.out_dir / f"geometry_pairs_{g['group']}.csv", g["geometry"]["pairs"],
                    list(g["geometry"]["pairs"][0].keys()))
    if (global_pairs["A_over"] != 54 or global_pairs["B_over"] != 51 or
            global_pairs["both_over"] != 51 or global_pairs["only_A_over"] != 3 or
            global_pairs["qualified"] != 0):
        groups[0]["errors"].append(f"global pair summary unexpected: {global_pairs}")
        groups[0]["audit_ok"] = False
    summary = {
        "created_at": c.bj_now(),
        "global_pair_summary": global_pairs,
        "source_work": str(source),
        "protocol_hash": c.read_json(args.report_dir / "protocol.json")["protocol_hash"],
        "groups": groups,
        "verified_receipts": receipts,
        "all_audit_ok": all(g["audit_ok"] for g in groups),
        "errors": {g["group"]: g["errors"] for g in groups if g["errors"]},
        "warnings": {g["group"]: g["warnings"] for g in groups if g["warnings"]},
        "pair_rows": len(all_pair_rows),
        "input_rows": len(all_input_rows),
    }
    c.atomic_json(args.out_dir / "audit.json", summary)
    c.atomic_json(args.report_dir / ".." / ".input_audit_tmp.json", summary) if False else None
    # Console summary
    print(f"groups audited: {len(groups)}  audit_ok={summary['all_audit_ok']}  "
          f"pair_rows={len(all_pair_rows)}  receipts_verified="
          f"{sum(r['ok'] for r in receipts)}/{len(receipts)}")
    for g in groups:
        ps = g["geometry"]["pair_summary"]
        fi = g["factor_interaction"]
        print(f"{g['group']}: M={g['geometry']['M_factor']:.6f} "
              f"A1/M={g['geometry']['pairs'][0]['A_over_M']:.4f} "
              f"B1/M={g['geometry']['pairs'][0]['B_over_M']:.4f} "
              f"qualified={ps['qualified']} overA={ps['A_over']} overB={ps['B_over']} "
              f"interaction_l2={fi['materialized']['l2']:.3e} "
              f"pass={fi['pass_within_rounding']} "
              f"eff_interaction={g['effective_interaction']['norm']:.3e} "
              f"mech_err={g['mechanism_AB']['recomputed_rel_error']:.6g} "
              f"errors={g['errors']}")


if __name__ == "__main__":
    main()
