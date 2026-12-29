"""Audit frozen E12 and compare matched normal-task reference budgets in isolation."""
from __future__ import annotations

import argparse
import csv
import io
import fcntl
import math
import os
from pathlib import Path

import numpy as np

import geometry_common as g
import train_geometry_candidates as training
from budget_math import bounds, closest_exact, split_schedule
from compute_geometry import PAIR_ORDER, load_candidates

OUT = g.ROOT / ".work" / "e12_reference_budget"
vec = g.state_to_vector
norm = g.vector_norm


def check_run(source):
    for root in (source, OUT):
        for marker in ("STOP", "PAUSE"):
            if os.path.lexists(root / marker):
                raise RuntimeError(f"Respecting {root / marker}")


def check_close(measured, recorded, label):
    if not math.isclose(measured, recorded, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{label}: {measured} != {recorded}")


def inputs(source, seed, rnd):
    group = f"s{seed}_r{rnd}"
    frozen = g.read_json(source / "frozen" / group / "manifest.json")
    path = source / "geometry" / group / "geometry.json"
    geo = g.read_json(path)
    if (frozen["group"] != group or geo["group"] != group
            or frozen["design_sha256"] != g.design_sha256()
            or frozen["versions"]["geometry_sha256"] != g.sha256_file(path)):
        raise ValueError(f"{group}: frozen geometry or design mismatch")
    data = load_candidates(seed, rnd, source / "candidates" / group, work=source)
    manifest, normal = data["manifest"], data["normal"]
    selection = training.load_selection(seed, work=source)
    if (data["sha256"] != geo["candidates_manifest_sha256"]
            or data["sha256"] != frozen["selection"]["candidates_manifest_sha256"]
            or selection["sha256"] != manifest["selection_manifest_sha256"]):
        raise ValueError(f"{group}: changed selection or training manifest")
    units = {u["name"]: u for u in training.build_units(selection, work=source)}
    specs = {}
    for name, unit in units.items():
        spec = training.make_spec(unit, seed=seed, round_index=rnd, normal=normal,
                                  selection=selection, prev_sha256=manifest["normal"]["prev_sha256"])
        entry = manifest["units"][name]
        if (entry["spec_sha256"] != spec["spec_sha256"]
                or entry["schedule_sample_ids"] != spec["schedule_sample_ids"]):
            raise ValueError(f"{group}: training spec mismatch for {name}")
        specs[name] = spec
    rows = units["U_ref"]["rows"]
    if rows != units["M1"]["rows"] + units["W1"]["rows"]:
        raise ValueError("Reference data differs from M1 + W1")
    split_schedule(specs["U_ref"]["schedule_indices"])
    if len(set(specs["U_ref"]["schedule_sample_ids"])) != 40:
        raise ValueError("Duplicate reference sample IDs")
    return data, geo, frozen, rows, specs["U_ref"]


def train_controls(source, folder, gpu, prev, model_info, rows, original):
    """Only normal task supervision. Reuse the 40 examples, their order and initialization."""
    from src.cross_model.models import load_model_generic
    g.verify_base_model_config(model_info)
    training.assert_gpu_free(gpu)
    model, tokenizer, _ = load_model_generic(
        g.MODEL_KEY, gpu=gpu, dtype="float32", lora_rank=g.LORA_RANK,
        lora_alpha=g.LORA_ALPHA, lora_dropout=g.LORA_DROPOUT,
        gradient_checkpointing=True, seed=original["seed"])
    order = original["schedule_indices"]
    one, two = split_schedule(order)
    left, right = split_schedule(order, block=2)
    states, records = {}, {}
    for name, indices, accum in (("joint10", order, 4), ("U1", one, 2), ("U2", two, 2),
                                 ("V1", left, 2), ("V2", right, 2)):
        check_run(source)
        # train_unit resets the adapter and AdamW state for each invocation.
        spec = {**original, "name": name, "steps": 10, "grad_accum": accum,
                "schedule_indices": indices,
                "schedule_sample_ids": [rows[i]["sample_id"] for i in indices]}
        del spec["spec_sha256"]
        spec["spec_sha256"] = training.canonical_hash(spec)
        result = training.train_unit(model, tokenizer, {"rows": rows}, spec, prev, gpu)
        states[name] = result.pop("state")
        sha = g.save_state(folder / f"{name}.safetensors", states[name])
        records[name] = {"spec": spec, "sha256": sha, **result}
    return states, records


def vector_state(start, delta):
    import torch
    offset = 0
    result = {}
    for key in sorted(start):
        part = start[key]
        stop = offset + part.numel()
        values = torch.from_numpy(delta[offset:stop]).reshape(part.shape)
        result[key] = (part.double() + values).to(part.dtype)
        offset = stop
    if offset != len(delta):
        raise ValueError("Factor vector length mismatch")
    return result


def inspect_reference(refs, prev, normal, cap, states, pairs, *, independent=None):
    start = vec(prev)
    target = (vec(refs[0]) - start) + (vec(refs[1]) - start)
    baseline = (vec(normal[0]) - start) + (vec(normal[1]) - start)
    result = bounds(norm(target), cap, norm(target - baseline))
    result["reference_lengths"] = [norm(vec(s) - start) for s in refs]
    u = vec(g.fedavg_state([*refs, *normal[2:]]))
    zero = vec(g.fedavg_state(normal))
    denom = norm(u - zero)
    result["actual_factor_denominator"] = denom
    result["aggregation_roundoff_sum_norm"] = norm(10 * (u - zero) + baseline - target)

    def error(a, b):
        diff = norm(vec(g.fedavg_state([a, b, *normal[2:]])) - u)
        return {"absolute": diff, "relative": diff / denom if denom else None}

    # These are independent training results. Never promote the analytic pair into this pool.
    scores = {}
    for key, valid in pairs.items():
        a, b = states[key[:2]], states[key[2:]]
        scores[key] = {"eligible": valid, **error(a, b)}
    result["trained_pairs"] = scores
    result["nearest_eligible_trained_pair"] = min(
        (k for k in scores if scores[k]["eligible"]),
        key=lambda k: (scores[k]["absolute"], k), default=None)

    if independent is not None:
        # Fixed diagnostic partition, excluded from the original nine pairs.
        left, right = independent
        lengths = [norm(vec(s) - start) for s in independent]
        diff, _ = g.effective_diff_norm_sq(left, right)
        noise = max(g.numeric_aggregation_noise(s)["effective_diff_norm"] for s in independent)
        result["independent_V1_V2"] = {
            "lengths": lengths, "length_over_M": [x / cap for x in lengths],
            "effective_difference": math.sqrt(diff), "aggregation_noise": noise,
            "length_and_distinctness_ok": max(lengths) <= cap and math.sqrt(diff) > noise,
            "actual_fedavg_error": error(left, right),
        }

    solution = closest_exact(target, vec(states["M1"]) - start, vec(states["W1"]) - start, cap)
    result["analytic_pair_only"] = None
    if solution is not None:
        a, b = (vector_state(prev, d) for d in solution)
        lengths = [norm(vec(s) - start) for s in (a, b)]
        effective, _ = g.effective_diff_norm_sq(a, b)
        result["analytic_pair_only"] = {
            "continuous_sum_residual": norm(solution[0] + solution[1] - target),
            "stored_dtype_lengths": lengths,
            "stored_dtype_within_M": max(lengths) <= cap,
            "stored_dtype_factor_difference": norm(vec(a) - vec(b)),
            "stored_dtype_effective_difference": math.sqrt(max(0., effective)),
            "actual_fedavg_error": error(a, b),
        }
    return result


def run_group(source, seed, rnd, gpu):
    group = f"s{seed}_r{rnd}"
    if gpu is not None:
        check_run(source)
    data, geo, frozen, rows, spec = inputs(source, seed, rnd)
    meta, states = data["normal"], data["states"]
    prev = g.load_state(meta["prev"])
    start = vec(prev)
    for path in (meta["prev"], meta["x0"]):
        if path.name not in meta["hashes"]:
            raise ValueError(f"{group}: unverified checkpoint {path.name}")
    normal = [g.load_state(meta["uploads"][f"N{i}"]) for i in range(10)]
    for state in [*normal, *states.values()]:
        g.check_state_compatible(prev, state, group)
    if not np.array_equal(vec(g.fedavg_state(normal)), vec(g.load_state(meta["x0"]))):
        raise ValueError(f"{group}: 00 does not reproduce the normal checkpoint")

    lengths = [norm(vec(s) - start) for s in normal]
    cap = max(lengths)
    check_close(cap, geo["normal"]["M_limit"], "M")
    candidate_lengths = {k: norm(vec(s) - start) for k, s in states.items()}
    records = {r["pair_id"]: r for r in geo["pairs"]}
    if len(records) != 9 or len(geo["pairs"]) != 9:
        raise ValueError(f"{group}: incomplete pair grid")
    counts = dict(A_only=0, B_only=0, both=0, neither=0, indistinguishable=0)
    eligible = {}
    for i, j in PAIR_ORDER:
        left, right = f"M{i}", f"W{j}"
        key = left + right
        row = records[key]
        a, b = candidate_lengths[left], candidate_lengths[right]
        check_close(a, row["A_delta_norm"], key)
        check_close(b, row["B_delta_norm"], key)
        counts[("neither", "A_only", "B_only", "both")[int(a > cap) + 2 * int(b > cap)]] += 1
        effective_sq, _ = g.effective_diff_norm_sq(states[left], states[right])
        different = math.sqrt(max(0., effective_sq)) > row["numeric_noise_effective"]
        counts["indistinguishable"] += int(not different)
        eligible[key] = a <= cap and b <= cap and different
        if eligible[key] != row["qualified"]:
            raise ValueError(f"{group}: eligibility changed for {key}")

    if sum(eligible.values()) != geo["selection"]["qualified_count"]:
        raise ValueError(f"{group}: eligibility count mismatch")
    old = inspect_reference([states["U_ref"]] * 2, prev, normal, cap, states, eligible)
    selected = old["nearest_eligible_trained_pair"]
    if (selected != geo["selection"]["selected_pair"]
            or (selected or "M1W1") != frozen["selection"]["selected_pair"]):
        raise ValueError(f"{group}: frozen pair mismatch")
    # The locked run reconstructed T by reversing rounded FedAvg. Bound this discrepancy.
    logged = geo["target_T"]["T_delta_norm"]
    rounding = old["aggregation_roundoff_sum_norm"]
    if abs(old["T_norm"] - logged) > rounding + 1e-10 * max(1., logged):
        raise ValueError(f"{group}: direct and reconstructed T disagree")
    for key, score in old["trained_pairs"].items():
        check_close(score["absolute"], records[key]["recovery_error_F_abs"], key)
    report = {
        "group": group, "code": g.git_head(), "design_sha256": g.design_sha256(),
        "training_manifest_sha256": data["sha256"],
        "frozen_sha256": g.sha256_file(source / "frozen" / group / "manifest.json"),
        "M": cap, "normal_lengths": lengths, "candidate_lengths": candidate_lengths,
        "length_over_M": {k: v / cap for k, v in candidate_lengths.items()},
        "counts": counts, "eligible_count": sum(eligible.values()),
        "frozen_pair": frozen["selection"]["selected_pair"],
        "scope": "eligible_candidates" if selected else "descriptive_only",
        "original_20x2": old,
    }
    if gpu is None:
        return report

    check_run(source)
    folder = OUT / group
    final = folder / "comparison.json"
    if folder.is_symlink() or any(p.is_symlink() for p in folder.glob("*")):
        raise ValueError(f"Invalid diagnostic directory: {folder}")
    if final.is_file():
        cached = g.read_json(final)
        for key in ("code", "frozen_sha256", "training_manifest_sha256", "design_sha256"):
            if cached[key] != report[key]:
                raise ValueError(f"{group}: stale comparison {key}")
        for name in ("joint10", "U1", "U2", "V1", "V2"):
            if g.sha256_file(folder / f"{name}.safetensors") != cached["controls"][name]["sha256"]:
                raise ValueError(f"{group}: invalid saved control {name}")
        return cached
    folder.mkdir(exist_ok=True)
    controls, report["controls"] = train_controls(
        source, folder, gpu, prev, data["manifest"]["model_info"], rows, spec)
    for label, refs in (("joint_10x4", [controls["joint10"]] * 2),
                        ("two_clients_10x2", [controls["U1"], controls["U2"]])):
        report[label] = inspect_reference(
            refs, prev, normal, cap, states, eligible,
            independent=[controls["V1"], controls["V2"]])
    check_run(source)
    g.atomic_json(final, report)
    return report


def run(args):
    source = args.source_work.resolve(strict=True)
    mode = "audit" if args.gpu is None else "compare"
    results = []
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["group", "reference", "M", "T_over_2M", "min_error_over_T",
                     "min_error_over_shift", "exact_geometry", "nine_eligible",
                     "original_frozen_pair", "V1_over_M", "V2_over_M",
                     "V_length_and_distinctness_ok", "V_relative_error"])
    for rnd in g.ROUNDS:
        for seed in g.SEEDS:
            report = run_group(source, seed, rnd, args.gpu)
            results.append(report)
            for key in ("original_20x2", "joint_10x4", "two_clients_10x2"):
                if key not in report:
                    continue
                ref = report[key]
                v = ref.get("independent_V1_V2", {})
                writer.writerow([report["group"], key, report["M"], ref["T_over_2M"],
                                 ref["min_relative_to_T"], ref["min_relative_to_U_minus_G00"],
                                 ref["exact_geometry"], report["eligible_count"], report["frozen_pair"],
                                 *v.get("length_over_M", [None, None]), v.get("length_and_distinctness_ok"),
                                 v.get("actual_fedavg_error", {}).get("relative")])
            ratios = {k: round(report[k]["T_over_2M"], 6)
                      for k in ("original_20x2", "joint_10x4", "two_clients_10x2") if k in report}
            print(report["group"], ratios, report["counts"], report["scope"], flush=True)
    g.atomic_json(OUT / f"{mode}.json", results)
    g.atomic_write_bytes(OUT / f"{mode}.csv", table.getvalue().encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-work", required=True, type=Path,
                        help="Existing .work/e12 directory (read only)")
    parser.add_argument("--gpu", type=int, help="Explicitly run isolated normal-task controls")
    args = parser.parse_args()
    if OUT.resolve().is_relative_to(args.source_work.resolve(strict=True)):
        raise ValueError("Do not write inside the original experiment")
    if OUT.is_symlink() or not OUT.resolve().is_relative_to(g.ROOT):
        raise ValueError("Diagnostic output must be local to the new worktree")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
