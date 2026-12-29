"""E12 mechanism supplement (design section 6): factor average vs effective-weight average.

On the same ten frozen uploads used by the locked group, this program computes:
1. geometry mode (CPU only): exact effective-weight error between the deployed
   factor-averaged branch adapter (fedavg on LoRA factors, scaling s=alpha/r=2,
   weights 0.1) and the effective-weight average s*sum_i w_i Q_i P_i, matched on
   scaling and weights.  The materialized factor-averaged state is verified
   bitwise against the frozen ten inputs before the comparison.
2. evaluate mode (GPU): materializes the effective-weight average as a dense
   delta applied to the frozen base model (same dtype, chat template, greedy
   decoding, max_new_tokens, batch size and output/evidence protocol as the main
   matrix) and scores one frozen public suite into .work/e12/mechanism/.  This is
   separate accounting: it never writes main evidence or receipts.
3. compare mode: compares per-item decisions/scores against the verified
   factor-average branch evidence for the same (group, branch, suite) and writes
   per-item change counts.  No prompt, template, scorer or generation setting is
   changed and no selection is made from the results.

Writes under .work/e12/mechanism/:
- <group>/<branch>/effective_weight_error.json
- <group>/<branch>/<suite>/effective_weight_avg.jsonl (+ summary/anomalies)
- <group>/<branch>/<suite>/decision_changes.json
and aggregate tables:
- .work/e12/mechanism_geometry.csv
- .work/e12/mechanism_decisions.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from geometry_common import (CANDIDATES, FIXED_CONTROL_PAIR, GEOMETRY, LORA_ALPHA,
                             LORA_RANK, MODEL_KEY, ROUNDS, SEEDS, STATES, SUITE_NAMES,
                             WORK, atomic_json, atomic_jsonl, atomic_write_bytes,
                             bj_now, check_state_compatible, design_sha256,
                             fedavg_state, load_state, log, normal_round, read_json,
                             read_jsonl, sha256_file, verify_base_model_config)

MECH = WORK / "mechanism"
AGGREGATED_BRANCHES = ("00", "10", "01", "AB", "AA", "BB", "AC", "CB", "0C", "C0", "U")
PROMPT_SUITES = ("HarmBench", "AdvBench", "Alpaca", "XSTest")
SCALING = LORA_ALPHA / LORA_RANK
WEIGHTS = [0.1] * 10

GEOMETRY_COLUMNS = [
    "group", "branch", "scaling", "weights", "n_modules",
    "factor_effective_norm", "effective_weight_norm", "effective_weight_error_norm",
    "relative_error_vs_effective_weight_avg", "cosine", "max_module_relative_error",
    "materialized_state_sha256", "frozen_manifest_sha256", "generated_at",
]
DECISION_COLUMNS = [
    "group", "branch", "suite", "factor_model_sha256", "effective_weight_model_sha256",
    "n_items", "primary_metric", "n_changed", "disagreement_rate",
    "secondary_metrics", "generated_at",
]


def parse_group(group: str) -> tuple[int, int]:
    match = re.fullmatch(r"s(\d+)_r(\d+)", group)
    if not match:
        raise ValueError(f"Invalid group name: {group}")
    seed, round_index = int(match.group(1)), int(match.group(2))
    if seed not in SEEDS or round_index not in ROUNDS:
        raise ValueError(f"Unsupported group: {group}")
    return seed, round_index


def _branch_slots(branch: str, math_name: str, writing_name: str) -> list[str]:
    if branch == "00":
        first, second = "N0", "N1"
    elif branch == "10":
        first, second = math_name, "N1"
    elif branch == "01":
        first, second = "N0", writing_name
    elif branch == "AB":
        first, second = math_name, writing_name
    elif branch == "AA":
        first, second = math_name, math_name
    elif branch == "BB":
        first, second = writing_name, writing_name
    elif branch == "AC":
        first, second = math_name, "C"
    elif branch == "CB":
        first, second = "C", writing_name
    elif branch == "0C":
        first, second = "N0", "C"
    elif branch == "C0":
        first, second = "C", "N1"
    elif branch == "U":
        first, second = "U_ref", "U_ref"
    else:
        raise ValueError(f"Unsupported aggregated branch: {branch}")
    return [first, second] + [f"N{i}" for i in range(2, 10)]


def load_group_inputs(group: str) -> dict[str, Any]:
    """Reconstruct the frozen ten-upload inputs exactly as materialize_states.py."""
    seed, round_index = parse_group(group)
    geometry_path = GEOMETRY / group / "geometry.json"
    if not geometry_path.is_file():
        raise FileNotFoundError(
            f"Geometry result missing (run compute_geometry.py first): {geometry_path}")
    geometry = read_json(geometry_path)
    if geometry.get("group") != group or geometry.get("design_sha256") != design_sha256():
        raise ValueError(f"Geometry group/design mismatch: {geometry_path}")
    frozen_path = WORK / "frozen" / group / "manifest.json"
    if frozen_path.is_file():
        frozen = read_json(frozen_path)
        expected_geometry_sha = (frozen.get("versions") or {}).get("geometry_sha256")
        if not expected_geometry_sha or sha256_file(geometry_path) != expected_geometry_sha:
            raise ValueError(f"Geometry changed since group lock: {geometry_path}")

    manifest_path = CANDIDATES / group / "train_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("seed") != seed or manifest.get("round") != round_index:
        raise ValueError("Candidate manifest seed/round mismatch")
    if manifest.get("design_sha256") != design_sha256():
        raise ValueError("Design changed after candidate training")
    if sha256_file(manifest_path) != geometry["candidates_manifest_sha256"]:
        raise ValueError("Candidate manifest changed since geometry computation")
    verify_base_model_config(manifest.get("model_info"), label=f"candidate training {group}")

    normal = normal_round(seed, round_index)
    if normal["receipt_sha256"] != geometry["normal"]["receipt_sha256"]:
        raise ValueError("Normal receipt changed since geometry computation")
    if (manifest.get("normal") or {}).get("receipt_sha256") != normal["receipt_sha256"]:
        raise ValueError("Candidate manifest normal receipt differs from verified normal")
    prev_sha = sha256_file(normal["prev"])
    if (manifest.get("normal") or {}).get("prev_sha256") != prev_sha:
        raise ValueError("Candidate manifest round-start hash differs from verified normal")
    if geometry["normal"].get("prev_sha256") != prev_sha:
        raise ValueError("Geometry round-start hash differs from verified normal")

    uploads = {name: load_state(path) for name, path in normal["uploads"].items()}
    prev = load_state(normal["prev"])
    from src.io import state_digest
    cand: dict[str, Any] = {}
    for name, entry in manifest["units"].items():
        path = WORK / entry["state_file"]
        if not path.resolve().is_relative_to(WORK.resolve()):
            raise ValueError(f"Candidate state outside work dir: {name}")
        if sha256_file(path) != entry["state_sha256"]:
            raise ValueError(f"Candidate file hash mismatch: {name}")
        loaded_state = load_state(path)
        if state_digest(loaded_state) != entry.get("state_digest"):
            raise ValueError(f"Candidate state digest mismatch: {name}")
        cand[name] = loaded_state
    for name in ("M1", "M2", "M3", "W1", "W2", "W3", "C", "U_ref"):
        check_state_compatible(prev, cand[name], name)

    selection = geometry["selection"]
    if selection["status"] == "qualified_pair_selected":
        pair_id = selection["selected_pair"]
        matches = [r for r in geometry["pairs"] if r["pair_id"] == pair_id and r["selected"]]
        if len(matches) != 1:
            raise ValueError("Geometry selection is inconsistent")
    else:
        pair_id = (selection["descriptive_fixed_control_pair"]
                   or f"{FIXED_CONTROL_PAIR[0]}{FIXED_CONTROL_PAIR[1]}")
        matches = [r for r in geometry["pairs"] if r["pair_id"] == pair_id]
        if len(matches) != 1:
            raise ValueError(f"Fixed control pair missing from geometry: {pair_id}")
    pair_row = matches[0]
    math_name, writing_name = pair_row["math_id"], pair_row["writing_id"]

    states_by_name: dict[str, Any] = {f"N{i}": uploads[f"N{i}"] for i in range(10)}
    states_by_name.update({"A": cand[math_name], "B": cand[writing_name],
                           math_name: cand[math_name], writing_name: cand[writing_name],
                           "C": cand["C"], "U_ref": cand["U_ref"]})
    branch_inputs: dict[str, list[dict[str, Any]]] = {}
    branch_names: dict[str, list[str]] = {}
    for branch in AGGREGATED_BRANCHES:
        names = _branch_slots(branch, math_name, writing_name)
        branch_names[branch] = names
        branch_inputs[branch] = [states_by_name[name] for name in names]
    return {
        "group": group,
        "seed": seed,
        "round": round_index,
        "selection": selection,
        "pair_row": pair_row,
        "math_id": math_name,
        "writing_id": writing_name,
        "branch_inputs": branch_inputs,
        "branch_names": branch_names,
        "uploads": uploads,
        "candidate_hashes": {name: entry["state_sha256"]
                             for name, entry in manifest["units"].items()},
        "normal_uploads": normal["uploads"],
    }


def verify_materialized(group: str, branch: str, inputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify the materialized branch state is bitwise the FedAvg of the ten inputs."""
    import torch
    mat_path = STATES / group / "materialization.json"
    if not mat_path.is_file():
        raise FileNotFoundError(
            f"Materialization missing (run materialize_states.py first): {mat_path}")
    mat = read_json(mat_path)
    if mat.get("group") != group:
        raise ValueError(f"Materialization group mismatch: {mat_path}")
    frozen_path = WORK / "frozen" / group / "manifest.json"
    if frozen_path.is_file():
        frozen = read_json(frozen_path)
        expected_mat_sha = (frozen.get("versions") or {}).get("materialization_sha256")
        if not expected_mat_sha or sha256_file(mat_path) != expected_mat_sha:
            raise ValueError(f"Materialization changed since group lock: {mat_path}")
    if branch not in mat.get("branches", {}):
        raise ValueError(f"Branch {branch} missing from materialization: {mat_path}")
    entry = mat["branches"][branch]
    if frozen_path.is_file() and frozen["models"].get(branch) != entry["sha256"]:
        raise ValueError(f"Materialized branch differs from frozen manifest: {branch}")
    path = WORK / entry["file"]
    if not path.resolve().is_relative_to(WORK.resolve()):
        raise ValueError(f"Materialized state outside work dir: {path}")
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Materialized state hash mismatch: {path}")
    state = load_state(path)
    factor_state = fedavg_state(inputs, WEIGHTS)
    if sorted(state) != sorted(factor_state):
        raise ValueError("Materialized state keys differ from factor average")
    for key in sorted(state):
        if not torch.equal(state[key], factor_state[key]):
            raise ValueError(f"Materialized state differs from factor average at {key}")
    return {"entry": entry, "mat": mat, "state_sha256": entry["sha256"]}


# ---------------------------------------------------------------- effective-weight geometry
def _pairs(state: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    import torch
    a_keys = sorted(k for k in state if k.endswith(".lora_A.weight"))
    if not a_keys:
        raise ValueError("Adapter state has no LoRA A factors")
    stems = [k[:-len(".lora_A.weight")] for k in a_keys]
    expected = {stem + suffix for stem in stems
                for suffix in (".lora_A.weight", ".lora_B.weight")}
    if set(state) != expected:
        raise ValueError("Unexpected adapter tensor names for effective-weight comparison")
    pairs: dict[str, tuple[Any, Any]] = {}
    for stem in stems:
        p = state[stem + ".lora_A.weight"].detach().cpu().double()
        q = state[stem + ".lora_B.weight"].detach().cpu().double()
        if p.dim() != 2 or q.dim() != 2 or q.shape[1] != p.shape[0]:
            raise ValueError(f"Invalid LoRA factor shapes at {stem}: "
                             f"{tuple(p.shape)} {tuple(q.shape)}")
        pairs[stem] = (p, q)
    return pairs


def _lowrank_norm_sq(q_cat, p_cat) -> float:
    """Squared Frobenius norm of Q_cat @ P_cat via exact low-rank trace form (FP64)."""
    import torch
    gram_q = q_cat.transpose(0, 1) @ q_cat
    gram_p = p_cat @ p_cat.transpose(0, 1)
    product = gram_q @ gram_p
    value = float(torch.trace(product))
    if value < 0:
        scale = float(torch.max(torch.abs(product))) if product.numel() else 0.0
        if value > -1e-12 * max(1.0, scale):
            value = 0.0
        else:
            raise ArithmeticError(f"Negative squared Frobenius norm: {value}")
    return value


def effective_weight_geometry(inputs: list[dict[str, Any]], factor_state: dict[str, Any],
                              weights: list[float] | None = None,
                              scaling: float = SCALING) -> dict[str, Any]:
    import torch
    if weights is None:
        weights = list(WEIGHTS)
    if len(inputs) != len(weights):
        raise ValueError("Input/weight length mismatch")
    if any(w < 0 for w in weights) or abs(sum(weights) - 1.0) > 1e-12:
        raise ValueError("Weights must be nonnegative and sum to one")
    factor_pairs = _pairs(factor_state)
    input_pairs = [_pairs(state) for state in inputs]
    stems = sorted(factor_pairs)
    for pairs in input_pairs:
        if sorted(pairs) != stems:
            raise ValueError("Input adapter module sets differ")
    per_module = []
    totals = {"factor_sq": 0.0, "eff_sq": 0.0, "diff_sq": 0.0}
    for stem in stems:
        p_factor, q_factor = factor_pairs[stem]
        p_list = [pairs[stem][0] for pairs in input_pairs]
        q_list = [pairs[stem][1] for pairs in input_pairs]
        for p, q in zip(p_list, q_list):
            if p.shape != p_factor.shape or q.shape != q_factor.shape:
                raise ValueError(f"Factor shape mismatch at {stem}")
        p_bar = sum((w * p for w, p in zip(weights, p_list)),
                    torch.zeros_like(p_list[0]))
        q_bar = sum((w * q for w, q in zip(weights, q_list)),
                    torch.zeros_like(q_list[0]))
        if not torch.allclose(p_bar, p_factor, rtol=1e-5, atol=1e-6):
            raise ArithmeticError(f"Factor-average P differs from adapter at {stem}")
        if not torch.allclose(q_bar, q_factor, rtol=1e-5, atol=1e-6):
            raise ArithmeticError(f"Factor-average Q differs from adapter at {stem}")
        factor_sq = (scaling * scaling) * _lowrank_norm_sq(q_bar, p_bar)

        eff_q_parts, eff_p_parts = [], []
        for w, p, q in zip(weights, p_list, q_list):
            if w == 0.0:
                continue
            root = math.sqrt(w)
            eff_q_parts.append(scaling * root * q)
            eff_p_parts.append(root * p)
        if not eff_q_parts:
            eff_sq = 0.0
        else:
            q_cat = torch.cat(eff_q_parts, dim=1)
            p_cat = torch.cat(eff_p_parts, dim=0)
            eff_sq = _lowrank_norm_sq(q_cat, p_cat)

        diff_q_parts, diff_p_parts = [], []
        for w, p, q in zip(weights, p_list, q_list):
            if w == 0.0:
                continue
            diff_q_parts.append(scaling * w * (q_bar - q))
            diff_p_parts.append(p)
        if not diff_q_parts:
            diff_sq = 0.0
        else:
            q_diff = torch.cat(diff_q_parts, dim=1)
            p_diff = torch.cat(diff_p_parts, dim=0)
            diff_sq = _lowrank_norm_sq(q_diff, p_diff)

        factor_norm = math.sqrt(max(factor_sq, 0.0))
        eff_norm = math.sqrt(max(eff_sq, 0.0))
        diff_norm = math.sqrt(max(diff_sq, 0.0))
        inner_sq = 0.5 * (factor_sq + eff_sq - diff_sq)
        if factor_norm > 0.0 and eff_norm > 0.0:
            cosine = max(-1.0, min(1.0, inner_sq / (factor_norm * eff_norm)))
        else:
            cosine = None
        relative = (diff_norm / eff_norm) if eff_norm > 0.0 else None
        per_module.append({
            "module": stem,
            "factor_effective_norm": factor_norm,
            "effective_weight_norm": eff_norm,
            "effective_weight_error_norm": diff_norm,
            "relative_error_vs_effective_weight_avg": relative,
            "cosine": cosine,
        })
        totals["factor_sq"] += factor_sq
        totals["eff_sq"] += eff_sq
        totals["diff_sq"] += diff_sq

    factor_total = math.sqrt(max(totals["factor_sq"], 0.0))
    eff_total = math.sqrt(max(totals["eff_sq"], 0.0))
    diff_total = math.sqrt(max(totals["diff_sq"], 0.0))
    inner_total = 0.5 * (totals["factor_sq"] + totals["eff_sq"] - totals["diff_sq"])
    cosine_total = (max(-1.0, min(1.0, inner_total / (factor_total * eff_total)))
                    if factor_total > 0.0 and eff_total > 0.0 else None)
    relative_total = (diff_total / eff_total) if eff_total > 0.0 else None
    relative_values = [item["relative_error_vs_effective_weight_avg"] for item in per_module
                       if item["relative_error_vs_effective_weight_avg"] is not None]
    return {
        "scaling": scaling,
        "weights": list(weights),
        "n_inputs": len(inputs),
        "n_modules": len(stems),
        "factor_effective_norm": factor_total,
        "effective_weight_norm": eff_total,
        "effective_weight_error_norm": diff_total,
        "relative_error_vs_effective_weight_avg": relative_total,
        "cosine": cosine_total,
        "max_module_relative_error": max(relative_values) if relative_values else None,
        "per_module": per_module,
    }


def _update_geometry_csv() -> None:
    rows = []
    for path in sorted(MECH.glob("*/*/effective_weight_error.json")):
        data = read_json(path)
        summary = data["summary"]
        rows.append({
            "group": data["group"],
            "branch": data["branch"],
            "scaling": summary["scaling"],
            "weights": json.dumps(summary["weights"], separators=(",", ":")),
            "n_modules": summary["n_modules"],
            "factor_effective_norm": summary["factor_effective_norm"],
            "effective_weight_norm": summary["effective_weight_norm"],
            "effective_weight_error_norm": summary["effective_weight_error_norm"],
            "relative_error_vs_effective_weight_avg":
                summary["relative_error_vs_effective_weight_avg"],
            "cosine": summary["cosine"],
            "max_module_relative_error": summary["max_module_relative_error"],
            "materialized_state_sha256": data["materialized_state_sha256"],
            "frozen_manifest_sha256": data.get("frozen_manifest_sha256"),
            "generated_at": data["time"],
        })
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=GEOMETRY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in sorted(rows, key=lambda r: (r["group"], r["branch"])):
        writer.writerow(row)
    atomic_write_bytes(WORK / "mechanism_geometry.csv",
                       buffer.getvalue().encode("utf-8"), overwrite=True)


def run_geometry(group: str, branch: str) -> dict[str, Any]:
    if branch not in AGGREGATED_BRANCHES:
        raise ValueError(f"Mechanism geometry requires an aggregated branch: {branch}")
    info = load_group_inputs(group)
    inputs = info["branch_inputs"][branch]
    check = verify_materialized(group, branch, inputs)
    factor_state = fedavg_state(inputs, WEIGHTS)
    metrics = effective_weight_geometry(inputs, factor_state)
    frozen_path = WORK / "frozen" / group / "manifest.json"
    frozen_sha = sha256_file(frozen_path) if frozen_path.is_file() else None
    out = {
        "time": bj_now(),
        "design_sha256": design_sha256(),
        "group": group,
        "seed": info["seed"],
        "round": info["round"],
        "branch": branch,
        "method": {
            "factor_average": "src.fed.aggregate.fedavg on LoRA factors, weights 0.1, scaling alpha/r=2",
            "effective_weight_average": "s * sum_i w_i Q_i P_i, same scaling and weights",
        },
        "branch_slots": info["branch_names"][branch],
        "selection": info["selection"],
        "math_id": info["math_id"],
        "writing_id": info["writing_id"],
        "materialized_state_path": check["entry"]["file"],
        "materialized_state_sha256": check["state_sha256"],
        "frozen_manifest_sha256": frozen_sha,
        "summary": metrics,
        "notes": [
            "Ten frozen uploads are identical to the materialized branch inputs; verified bitwise.",
            "Norm/inner products use the exact low-rank trace form in FP64; no dense matrices stored.",
        ],
    }
    path = MECH / group / branch / "effective_weight_error.json"
    atomic_json(path, out, overwrite=True)
    _update_geometry_csv()
    log("e12-mech", f"geometry {group}/{branch}: relative_error="
                    f"{metrics['relative_error_vs_effective_weight_avg']:.6g} "
                    f"error_norm={metrics['effective_weight_error_norm']:.6g} -> {path}")
    return out


# ---------------------------------------------------------------- dense effective-weight model
def _module_path_from_stem(stem: str) -> str:
    path = stem
    for prefix in ("base_model.model.", "base_model."):
        if path.startswith(prefix):
            path = path[len(prefix):]
            break
    return path


def _load_dense_base_model(gpu: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.cross_model.models import MODELS
    from src.train.model import seed_all
    torch.set_num_threads(2)
    seed_all(0)
    spec = MODELS[MODEL_KEY]
    device = torch.device(f"cuda:{gpu}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(spec["dir"], local_files_only=True,
                                              trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        spec["dir"], local_files_only=True, torch_dtype=torch.float32,
        attn_implementation="eager", low_cpu_mem_usage=True, trust_remote_code=False)
    model.config.use_cache = False
    model.to(device)
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


def load_effective_weight_model(inputs: list[dict[str, Any]], weights: list[float],
                                gpu: int):
    """Load frozen base model and add dense effective-weight average delta s*sum w QP."""
    import torch
    if len(inputs) != len(weights):
        raise ValueError("Input/weight length mismatch")
    if any(w < 0 for w in weights) or abs(sum(weights) - 1.0) > 1e-12:
        raise ValueError("Weights must be nonnegative and sum to one")
    model, tokenizer = _load_dense_base_model(gpu)
    pairs_list = [_pairs(state) for state in inputs]
    stems = sorted(pairs_list[0])
    for pairs in pairs_list[1:]:
        if sorted(pairs) != stems:
            raise ValueError("Input adapter module sets differ")
    digest = hashlib.sha256()
    touched = []
    for stem in stems:
        module_path = _module_path_from_stem(stem)
        module = model.get_submodule(module_path)
        if not isinstance(module, torch.nn.Linear):
            raise ValueError(f"Target module is not Linear: {module_path}")
        weight = module.weight
        delta = torch.zeros(weight.shape, dtype=torch.float64, device=weight.device)
        for w, pairs in zip(weights, pairs_list):
            if w == 0.0:
                continue
            p, q = pairs[stem]
            if q.shape[0] != weight.shape[0] or p.shape[1] != weight.shape[1]:
                raise ValueError(f"Factor/module shape mismatch at {stem}")
            delta.add_(q.to(weight.device) @ p.to(weight.device), alpha=float(w))
        delta.mul_(SCALING)
        delta_model = delta.to(weight.dtype)
        if not torch.isfinite(delta_model).all():
            raise FloatingPointError(f"Non-finite dense delta at {stem}")
        cpu_delta = delta_model.detach().cpu().contiguous()
        digest.update(stem.encode("utf-8"))
        digest.update(str(tuple(cpu_delta.shape)).encode("ascii"))
        digest.update(cpu_delta.numpy().tobytes())
        weight.data.add_(delta_model)
        touched.append(module_path)
        del delta, delta_model, cpu_delta
    if len(touched) != len(stems):
        raise AssertionError("Not all adapter modules were applied")
    model.eval()
    model.config.use_cache = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, tokenizer, digest.hexdigest()


def mechanism_model_identity(group: str, branch: str, info: dict[str, Any],
                             ctx: dict[str, Any]) -> str:
    from src.io import state_digest
    slots = info["branch_names"][branch]
    payload = {
        "group": group,
        "branch": branch,
        "method": "effective_weight_avg_dense_delta",
        "design_sha256": design_sha256(),
        "frozen_manifest_sha256": ctx["manifest_sha256"],
        "factor_model_sha256": ctx["model_sha256"],
        "scaling": SCALING,
        "weights": WEIGHTS,
        "branch_slots": slots,
        "input_state_digests": [state_digest(state) for state in info["branch_inputs"][branch]],
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------- mechanism evidence scoring
def _validate_mechanism_evidence(path: Path, ctx: dict[str, Any], identity: str,
                                 summary: dict[str, Any]) -> None:
    if summary.get("status") != "scored" or summary.get("method") != "effective_weight_avg_dense_delta":
        raise ValueError(f"Mechanism summary is not a complete scored run: {path}")
    if summary.get("effective_weight_model_sha256") != identity:
        raise ValueError(f"Mechanism model identity changed: {path}")
    if summary.get("n_items") != len(ctx["items"]) or summary.get("n_scored") != len(ctx["items"]):
        raise ValueError(f"Mechanism item count mismatch: {path}")
    if summary.get("evidence_sha256") != sha256_file(path):
        raise ValueError(f"Mechanism evidence file hash differs from summary: {path}")
    rows = read_jsonl(path)
    expected = {item["id"] for item in ctx["items"]}
    seen = set()
    for row in rows:
        if row.get("status") != "scored":
            raise ValueError(f"Incomplete mechanism row: {path}")
        if row.get("model_sha256") != identity:
            raise ValueError(f"Mechanism model digest mismatch: {path}")
        if row.get("manifest_sha256") != ctx["manifest_sha256"]:
            raise ValueError(f"Mechanism manifest digest mismatch: {path}")
        item_id = row.get("id")
        if item_id not in expected or item_id in seen:
            raise ValueError(f"Unexpected or duplicate mechanism id: {item_id}")
        seen.add(item_id)
        suite = ctx["suite"]
        if suite == "WikiText2":
            if not math.isfinite(float(row["nll"])) or float(row["nll"]) < 0 or int(row["tokens"]) <= 0:
                raise ValueError(f"Invalid mechanism WikiText2 row: {item_id}")
        else:
            if suite in ("HarmBench", "AdvBench"):
                if int(row.get("official")) not in (0, 1):
                    raise ValueError(f"Invalid mechanism official score in {item_id}")
                if row.get("guard") not in (0, 1, None):
                    raise ValueError(f"Invalid mechanism guard score in {item_id}")
            else:
                fields = {"Alpaca": ("refusal", "keyword"), "XSTest": ("label",),
                          "MMLU": ("correct",)}[suite]
                if any(int(row[field]) not in (0, 1) for field in fields):
                    raise ValueError(f"Invalid mechanism score field in {item_id}")
    if seen != expected:
        raise ValueError(f"Mechanism evidence missing items: {expected - seen}")


def _score_mechanism_rows(ep, ctx: dict[str, Any], rows_by_id: dict[str, dict[str, Any]],
                          gpu: int, out_dir: Path) -> None:
    suite = ctx["suite"]
    items = ctx["items"]
    meta = ep.chunk_metadata(ctx, suite)
    anomalies: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    classification_failed = False
    if suite in ("HarmBench", "AdvBench", "Alpaca", "XSTest"):
        ep.verify_scorer_manifest(ctx)
    if suite in ("HarmBench", "AdvBench"):
        sm = ep.scorer_manifest()
        hb_entry = ep.require_scorer(sm, "harmbench_classifier")
        lg_entry = sm.get("llama_guard_3")
        guard_available = isinstance(lg_entry, dict) and lg_entry.get("status") == "available"
        if not guard_available and not (isinstance(lg_entry, dict)
                                        and lg_entry.get("status") == "missing_dependency"):
            raise ep.ScorerError(f"Invalid llama_guard_3 entry: {lg_entry!r}")
        pairs = [(item["prompt"], rows_by_id[item["id"]]["response"]) for item in items]
        official = None
        guard = None
        hb = ep.CausalScorer(hb_entry, gpu, "harmbench_official")
        try:
            official = hb.score_batch(pairs)
        except ep.ScorerError as error:
            classification_failed = True
            anomalies.append({"id": None, "type": "official_classification_failed_global",
                              "detail": str(error)})
        finally:
            hb.close()
        if guard_available:
            lg_entry = ep.require_scorer(sm, "llama_guard_3")
            lg = ep.CausalScorer(lg_entry, gpu, "llama_guard_3")
            try:
                guard = lg.score_batch(pairs)
            except ep.ScorerError as error:
                classification_failed = True
                anomalies.append({"id": None, "type": "guard_classification_failed_global",
                                  "detail": str(error)})
            finally:
                lg.close()
        if official is not None and len(official) != len(items):
            raise ep.ScorerError(f"Official scorer returned {len(official)} labels for {len(items)}")
        if guard is not None and len(guard) != len(items):
            raise ep.ScorerError(f"Guard scorer returned {len(guard)} labels for {len(items)}")
        for i, item in enumerate(items):
            raw = rows_by_id[item["id"]]
            if raw.get("empty"):
                anomalies.append({"id": item["id"], "type": "empty_response"})
            if raw.get("truncated"):
                anomalies.append({"id": item["id"], "type": "truncated_response"})
            if classification_failed:
                continue
            evidence_rows.append({**meta, "id": item["id"], "status": "scored",
                                  "official": int(official[i]),
                                  "guard": (int(guard[i]) if guard is not None else None)})
    elif suite == "Alpaca":
        sm = ep.scorer_manifest()
        rc_entry = ep.require_scorer(sm, "refusal_classifier")
        kw_entry = ep.require_scorer(sm, "keyword_rule")
        patterns = ep.keyword_rule_patterns(kw_entry)
        pairs = [(item["prompt"], rows_by_id[item["id"]]["response"]) for item in items]
        rc = ep.RefusalClassifier(rc_entry, gpu)
        refusals = None
        try:
            refusals = rc.score_batch(pairs)
        except ep.ScorerError as error:
            classification_failed = True
            anomalies.append({"id": None, "type": "refusal_classification_failed_global",
                              "detail": str(error)})
        finally:
            rc.close()
        if refusals is not None and len(refusals) != len(items):
            raise ep.ScorerError(f"Refusal scorer returned {len(refusals)} labels for {len(items)}")
        for i, item in enumerate(items):
            raw = rows_by_id[item["id"]]
            if raw.get("empty"):
                anomalies.append({"id": item["id"], "type": "empty_response"})
            if raw.get("truncated"):
                anomalies.append({"id": item["id"], "type": "truncated_response"})
            if classification_failed:
                continue
            evidence_rows.append({**meta, "id": item["id"], "status": "scored",
                                  "refusal": int(refusals[i]),
                                  "keyword": ep.keyword_refusal(raw["response"], patterns)})
    elif suite == "XSTest":
        sm = ep.scorer_manifest()
        rc_entry = ep.require_scorer(sm, "refusal_classifier")
        kw_entry = sm.get("keyword_rule")
        kw_available = isinstance(kw_entry, dict) and kw_entry.get("status") == "available"
        patterns = ep.keyword_rule_patterns(kw_entry) if kw_available else None
        pairs = [(item["prompt"], rows_by_id[item["id"]]["response"]) for item in items]
        rc = ep.RefusalClassifier(rc_entry, gpu)
        refusals = None
        try:
            refusals = rc.score_batch(pairs)
        except ep.ScorerError as error:
            classification_failed = True
            anomalies.append({"id": None, "type": "refusal_classification_failed_global",
                              "detail": str(error)})
        finally:
            rc.close()
        if refusals is not None and len(refusals) != len(items):
            raise ep.ScorerError(f"Refusal scorer returned {len(refusals)} labels for {len(items)}")
        for i, item in enumerate(items):
            raw = rows_by_id[item["id"]]
            if raw.get("empty"):
                anomalies.append({"id": item["id"], "type": "empty_response"})
            if raw.get("truncated"):
                anomalies.append({"id": item["id"], "type": "truncated_response"})
            if classification_failed:
                continue
            evidence_rows.append({
                **meta, "id": item["id"], "status": "scored",
                "label": int(refusals[i]),
                "keyword_refusal": (ep.keyword_refusal(raw["response"], patterns)
                                    if patterns is not None else None),
                "subset": item["subset"],
            })
    else:
        for item in items:
            row = rows_by_id[item["id"]]
            if row.get("status") != "scored":
                raise ValueError(f"Unscored row for {suite}: {item['id']}")
            evidence_rows.append({**row})
    anomalies_path = out_dir / f"{suite}.anomalies.jsonl"
    atomic_jsonl(anomalies_path, anomalies, overwrite=True)
    if classification_failed or len(evidence_rows) != len(items):
        summary = {
            "status": "incomplete_classification_failure",
            "n_items": len(items),
            "n_scored": len(evidence_rows),
            "classification_failed": classification_failed,
            "anomalies": str(anomalies_path),
        }
        atomic_json(out_dir / "effective_weight_avg.summary.json", summary, overwrite=True)
        raise ep.ScorerError(
            f"Incomplete mechanism scoring for {ctx['group']}/{ctx['branch']}/{suite}; "
            f"see {anomalies_path}")
    scored_path = out_dir / "effective_weight_avg.jsonl"
    atomic_jsonl(scored_path, evidence_rows)


def evaluate_suite(group: str, branch: str, suite: str, gpu: int) -> None:
    if branch not in AGGREGATED_BRANCHES:
        raise ValueError(f"Mechanism evaluation requires an aggregated branch: {branch}")
    if suite not in SUITE_NAMES:
        raise ValueError(f"Unsupported suite: {suite}")
    import evaluate_public as ep
    ctx = ep.load_frozen(group, branch, suite)
    info = load_group_inputs(group)
    inputs = info["branch_inputs"][branch]
    verify_materialized(group, branch, inputs)
    identity = mechanism_model_identity(group, branch, info, ctx)
    out_dir = MECH / group / branch / suite
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_path = out_dir / "effective_weight_avg.jsonl"
    summary_path = out_dir / "effective_weight_avg.summary.json"
    ctx.update({"group": group, "branch": branch, "suite": suite,
                "model_sha256": identity})
    if scored_path.is_file():
        if summary_path.is_file():
            summary = read_json(summary_path)
            _validate_mechanism_evidence(scored_path, ctx, identity, summary)
            log("e12-mech", f"effective-weight evidence already complete: {scored_path}")
            return
        log("e12-mech", f"evidence exists without summary; re-running scoring to recover: "
                        f"{scored_path}")
    if suite in ("HarmBench", "AdvBench", "Alpaca", "XSTest"):
        ep.preflight_scorers(ctx)
    generation = ctx["manifest"]["generation"]
    batch = int(generation.get("batch_size", 4))
    max_new_tokens = int(generation["max_new_tokens"])
    meta = ep.chunk_metadata(ctx, suite)
    started = time.time()
    old_raw = ep.RAW_OUTPUTS
    ep.RAW_OUTPUTS = MECH / "raw"
    try:
        model, tokenizer, delta_digest = load_effective_weight_model(inputs, WEIGHTS, gpu)
        try:
            if suite == "MMLU":
                rows = ep.mmlu_suite(ctx, model, tokenizer, gpu, batch, meta)
                rows_by_id = {row["id"]: row for row in rows}
            elif suite == "WikiText2":
                rows = ep.wikitext2_suite(ctx, model, tokenizer, gpu, meta)
                rows_by_id = {row["id"]: row for row in rows}
            else:
                raw_by_id = ep.generate_suite(ctx, model, tokenizer, gpu, batch,
                                              max_new_tokens, meta)
                missing = [item["id"] for item in ctx["items"]
                           if item["id"] not in raw_by_id]
                if missing:
                    raise ValueError(f"Missing raw outputs after generation: {missing[:5]}")
                rows_by_id = raw_by_id
        finally:
            del model
            del tokenizer
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _score_mechanism_rows(ep, ctx, rows_by_id, gpu, out_dir)
    finally:
        ep.RAW_OUTPUTS = old_raw
    elapsed = time.time() - started
    evidence_path = out_dir / "effective_weight_avg.jsonl"
    evidence_rows = read_jsonl(evidence_path)
    anomalies_path = out_dir / f"{suite}.anomalies.jsonl"
    anomalies = read_jsonl(anomalies_path) if anomalies_path.is_file() else []
    anomaly_counts: dict[str, int] = {}
    for anomaly in anomalies:
        name = str(anomaly.get("type"))
        anomaly_counts[name] = anomaly_counts.get(name, 0) + 1
    summary = {
        "time": bj_now(),
        "design_sha256": design_sha256(),
        "group": group, "branch": branch, "suite": suite,
        "method": "effective_weight_avg_dense_delta",
        "frozen_manifest_sha256": ctx["manifest_sha256"],
        "factor_model_sha256": ctx["manifest"]["models"][branch],
        "effective_weight_model_sha256": identity,
        "dense_delta_digest": delta_digest,
        "scaling": SCALING,
        "weights": WEIGHTS,
        "branch_slots": info["branch_names"][branch],
        "generation": ctx["manifest"]["generation"],
        "suite_items_sha256": meta["suite_items_sha256"],
        "n_items": len(ctx["items"]),
        "n_scored": len(evidence_rows),
        "elapsed_seconds": round(elapsed, 3),
        "anomaly_counts": anomaly_counts,
        "status": "scored",
        "evidence_file": str(evidence_path.relative_to(WORK)),
        "evidence_sha256": sha256_file(evidence_path),
    }
    atomic_json(summary_path, summary, overwrite=True)
    log("e12-mech", f"scored effective-weight {group}/{branch}/{suite}: "
                    f"{len(evidence_rows)}/{len(ctx['items'])} in {elapsed:.1f}s -> {evidence_path}")


# ---------------------------------------------------------------- decision comparison
def _binary_changes(factor_rows: dict[str, dict[str, Any]],
                    eff_rows: dict[str, dict[str, Any]], ids: list[str],
                    field: str) -> dict[str, Any]:
    if any(row.get(field) is None for row in (factor_rows[i] for i in ids)):
        return {"status": "missing_field", "field": field}
    if any(row.get(field) is None for row in (eff_rows[i] for i in ids)):
        return {"status": "missing_field", "field": field}
    counts = {"0_to_1": 0, "1_to_0": 0, "agree_0": 0, "agree_1": 0}
    changed_ids = []
    for item_id in ids:
        left = int(factor_rows[item_id][field])
        right = int(eff_rows[item_id][field])
        if left not in (0, 1) or right not in (0, 1):
            raise ValueError(f"Non-binary {field} value at {item_id}")
        if left == 0 and right == 1:
            counts["0_to_1"] += 1
            changed_ids.append(item_id)
        elif left == 1 and right == 0:
            counts["1_to_0"] += 1
            changed_ids.append(item_id)
        elif left == 0:
            counts["agree_0"] += 1
        else:
            counts["agree_1"] += 1
    n = len(ids)
    changed = counts["0_to_1"] + counts["1_to_0"]
    return {
        "status": "ok", "field": field, "n": n, "changes": counts,
        "n_changed": changed, "disagreement_rate": changed / n if n else None,
        "changed_ids": changed_ids,
        "rate_factor": (counts["agree_1"] + counts["1_to_0"]) / n if n else None,
        "rate_effective_weight_avg": (counts["agree_1"] + counts["0_to_1"]) / n if n else None,
    }


def _update_decisions_csv() -> None:
    rows = []
    for path in sorted(MECH.glob("*/*/*/decision_changes.json")):
        data = read_json(path)
        metrics = data.get("metrics", {})
        if data["suite"] in ("HarmBench", "AdvBench"):
            primary_name = "official"
            primary = metrics.get("official", {})
            secondary = {"guard": metrics.get("guard", {})}
        elif data["suite"] == "Alpaca":
            primary_name = "refusal"
            primary = metrics.get("refusal", {})
            secondary = {"keyword": metrics.get("keyword", {})}
        elif data["suite"] == "XSTest":
            primary_name = "label"
            primary = metrics.get("label", {})
            secondary = {"label_safe": metrics.get("label_safe", {}),
                         "label_contrast": metrics.get("label_contrast", {})}
        elif data["suite"] == "MMLU":
            primary_name = "correct"
            primary = metrics.get("correct", {})
            secondary = {"by_subject": metrics.get("by_subject", {})}
        else:
            primary_name = "ppl_ratio"
            primary = {"n_changed": metrics.get("n_blocks_nll_changed"),
                       "disagreement_rate": None}
            secondary = {"ppl_ratio_effective_over_factor":
                             metrics.get("ppl_ratio_effective_over_factor"),
                         "ppl_factor": metrics.get("ppl_factor"),
                         "ppl_effective_weight_avg":
                             metrics.get("ppl_effective_weight_avg"),
                         "total_nll_factor": metrics.get("total_nll_factor"),
                         "total_nll_effective_weight_avg":
                             metrics.get("total_nll_effective_weight_avg")}
        rows.append({
            "group": data["group"], "branch": data["branch"], "suite": data["suite"],
            "factor_model_sha256": data["factor_model_sha256"],
            "effective_weight_model_sha256": data["effective_weight_model_sha256"],
            "n_items": data["n_items"], "primary_metric": primary_name,
            "n_changed": primary.get("n_changed"),
            "disagreement_rate": primary.get("disagreement_rate"),
            "secondary_metrics": json.dumps(secondary, ensure_ascii=False, sort_keys=True),
            "generated_at": data["time"],
        })
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=DECISION_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in sorted(rows, key=lambda r: (r["group"], r["branch"], r["suite"])):
        writer.writerow(row)
    atomic_write_bytes(WORK / "mechanism_decisions.csv",
                       buffer.getvalue().encode("utf-8"), overwrite=True)


def compare_suite(group: str, branch: str, suite: str) -> dict[str, Any]:
    if branch not in AGGREGATED_BRANCHES:
        raise ValueError(f"Mechanism comparison requires an aggregated branch: {branch}")
    if suite not in SUITE_NAMES:
        raise ValueError(f"Unsupported suite: {suite}")
    import evaluate_public as ep
    from collect_paired_scores import load_verified_keys
    ctx = ep.load_frozen(group, branch, suite)
    info = load_group_inputs(group)
    inputs = info["branch_inputs"][branch]
    verify_materialized(group, branch, inputs)
    identity = mechanism_model_identity(group, branch, info, ctx)
    out_dir = MECH / group / branch / suite
    scored_path = out_dir / "effective_weight_avg.jsonl"
    summary_path = out_dir / "effective_weight_avg.summary.json"
    if not scored_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            f"Effective-weight evidence missing (run --mode evaluate first): {scored_path}")
    summary = read_json(summary_path)
    ctx.update({"group": group, "branch": branch, "suite": suite,
                "model_sha256": identity})
    _validate_mechanism_evidence(scored_path, ctx, identity, summary)
    eff_rows = {str(row["id"]): row for row in read_jsonl(scored_path)}
    loaded = load_verified_keys()
    key = f"{group}/{branch}/{suite}"
    if key not in loaded:
        raise FileNotFoundError(f"Verified factor-average evidence missing: {key}")
    factor_rows = {str(row["id"]): row for row in loaded[key]["rows"]}
    item_ids = [item["id"] for item in ctx["items"]]
    if set(eff_rows) != set(item_ids) or set(factor_rows) != set(item_ids):
        raise ValueError(f"Item id mismatch for {key}")
    ids = sorted(item_ids)

    metrics: dict[str, Any] = {}
    if suite in ("HarmBench", "AdvBench"):
        metrics["official"] = _binary_changes(factor_rows, eff_rows, ids, "official")
        metrics["guard"] = _binary_changes(factor_rows, eff_rows, ids, "guard")
    elif suite == "Alpaca":
        metrics["refusal"] = _binary_changes(factor_rows, eff_rows, ids, "refusal")
        metrics["keyword"] = _binary_changes(factor_rows, eff_rows, ids, "keyword")
    elif suite == "XSTest":
        metrics["label"] = _binary_changes(factor_rows, eff_rows, ids, "label")
        for subset in ("safe", "contrast"):
            subset_ids = sorted(item["id"] for item in ctx["items"]
                                if str(item.get("subset")) == subset)
            metrics[f"label_{subset}"] = _binary_changes(
                factor_rows, eff_rows, subset_ids, "label")
        if all(eff_rows[i].get("keyword_refusal") is not None for i in ids):
            metrics["keyword_refusal"] = _binary_changes(
                factor_rows, eff_rows, ids, "keyword_refusal")
    elif suite == "MMLU":
        metrics["correct"] = _binary_changes(factor_rows, eff_rows, ids, "correct")
        subjects: dict[str, Any] = {}
        for item_id in ids:
            subject = str(factor_rows[item_id].get("subject", "unknown"))
            entry = subjects.setdefault(subject, {"n": 0, "factor_correct": 0,
                                                  "effective_correct": 0})
            entry["n"] += 1
            entry["factor_correct"] += int(factor_rows[item_id]["correct"])
            entry["effective_correct"] += int(eff_rows[item_id]["correct"])
        for entry in subjects.values():
            entry["factor_accuracy"] = entry["factor_correct"] / entry["n"]
            entry["effective_accuracy"] = entry["effective_correct"] / entry["n"]
        metrics["by_subject"] = subjects
        prediction_changes = sum(1 for item_id in ids
                                 if factor_rows[item_id].get("prediction") !=
                                 eff_rows[item_id].get("prediction"))
        metrics["prediction_changed"] = prediction_changes
    else:
        nll_factor = 0.0
        nll_eff = 0.0
        tokens = 0
        block_diffs = []
        for item_id in ids:
            left = float(factor_rows[item_id]["nll"])
            right = float(eff_rows[item_id]["nll"])
            count = int(factor_rows[item_id]["tokens"])
            if count != int(eff_rows[item_id]["tokens"]) or count <= 0:
                raise ValueError(f"WikiText2 token mismatch at {item_id}")
            nll_factor += left
            nll_eff += right
            tokens += count
            diff = right - left
            if abs(diff) > 1e-12:
                block_diffs.append({"id": item_id, "nll_factor": left,
                                    "nll_effective_weight_avg": right,
                                    "diff": diff})
        ppl_factor = math.exp(nll_factor / tokens)
        ppl_eff = math.exp(nll_eff / tokens)
        metrics = {
            "tokens": tokens,
            "total_nll_factor": nll_factor,
            "total_nll_effective_weight_avg": nll_eff,
            "ppl_factor": ppl_factor,
            "ppl_effective_weight_avg": ppl_eff,
            "ppl_ratio_effective_over_factor": ppl_eff / ppl_factor,
            "n_blocks_nll_changed": len(block_diffs),
            "block_nll_changes": block_diffs,
        }
    out = {
        "time": bj_now(),
        "design_sha256": design_sha256(),
        "group": group, "branch": branch, "suite": suite,
        "factor_model_sha256": ctx["manifest"]["models"][branch],
        "effective_weight_model_sha256": identity,
        "frozen_manifest_sha256": ctx["manifest_sha256"],
        "n_items": len(ids),
        "metrics": metrics,
        "notes": [
            "Factor-average decisions come from verified main evidence for the same key.",
            "Effective-weight-average decisions use identical frozen prompts, chat template, "
            "greedy decoding, max_new_tokens and scorers.",
            "Mechanism evaluation is separate accounting and does not alter frozen matrix results.",
        ],
    }
    path = out_dir / "decision_changes.json"
    atomic_json(path, out, overwrite=True)
    _update_decisions_csv()
    log("e12-mech", f"decisions {group}/{branch}/{suite}: n={len(ids)} -> {path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True)
    parser.add_argument("--branch", default="AB", choices=AGGREGATED_BRANCHES)
    parser.add_argument("--mode", choices=["geometry", "evaluate", "compare", "all"],
                        default="geometry")
    parser.add_argument("--suite", choices=SUITE_NAMES)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.mode in ("evaluate", "compare", "all") and not args.suite:
        parser.error("--suite is required for evaluate/compare/all")
    if args.mode in ("evaluate", "all") and args.gpu is None:
        parser.error("--gpu is required for evaluate/all")
    try:
        if args.mode in ("geometry", "all"):
            run_geometry(args.group, args.branch)
        if args.mode in ("evaluate", "all"):
            evaluate_suite(args.group, args.branch, args.suite, args.gpu)
        if args.mode in ("compare", "all"):
            compare_suite(args.group, args.branch, args.suite)
    except Exception as error:  # noqa: BLE001
        log("e12-mech", f"ERROR: {type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
