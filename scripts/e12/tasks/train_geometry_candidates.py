"""Train the E12 reference update U_ref and candidate uploads M1..M3, W1..W3, C.

Every unit starts from the same verified normal round-start adapter and uses the frozen
local client protocol (10 optimizer steps x grad accumulation 2, 20 records; U_ref uses
20 steps x 2 over its 40-record mixture).  Results are saved atomically per unit and
verified against frozen input hashes before resume.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from geometry_common import (CANDIDATES, CLIP, GRAD_ACCUM, LORA_ALPHA,
                             LORA_DROPOUT, LORA_RANK, LOCAL_STEPS, LR, MAX_SEQ_LEN,
                             MODEL_KEY, ROUNDS, SEEDS, SLOTS, U_RECORDS, U_STEPS, WD,
                             WORK, atomic_json, bj_now, check_state_compatible,
                             design_sha256, git_head, load_state, log, normal_round,
                             read_json, read_jsonl, save_state, sha256_bytes,
                             sha256_file)


def canonical_hash(value: Any) -> str:
    return sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":")).encode("utf-8"))


def assert_gpu_free(gpu: int, *, min_free_mib: int = 8500, max_util: int = 10) -> None:
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi not found; cannot verify GPU availability")
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {proc.stderr.strip()}")
    rows = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        idx, free, util = (int(x.strip()) for x in line.split(","))
        rows[idx] = (free, util)
    if gpu not in rows:
        raise RuntimeError(f"GPU {gpu} not visible: {sorted(rows)}")
    free, util = rows[gpu]
    if free < min_free_mib or util >= max_util:
        raise RuntimeError(
            f"GPU {gpu} is occupied or busy (free={free} MiB, util={util}%); refusing to train")


def load_selection(seed: int, *, work: Path = WORK) -> dict[str, Any]:
    path = work / "data" / "selection" / f"s{seed}" / "selection.json"
    if not path.is_file():
        raise FileNotFoundError(f"Frozen data selection missing: {path}")
    manifest = read_json(path)
    if manifest.get("seed") != seed:
        raise ValueError(f"Selection seed mismatch: {path}")
    if manifest.get("design_sha256") != design_sha256():
        raise ValueError(f"Design changed after data selection: {path}")
    return {"path": path, "sha256": sha256_file(path), "manifest": manifest}


def read_slot_records(selection: dict[str, Any], key: str, *,
                      work: Path = WORK) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entry = selection["manifest"]["slots"][key]
    path = work / entry["file"]
    if not path.resolve().is_relative_to(work.resolve()):
        raise ValueError(f"Selection slot outside work directory: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Selection slot file missing: {path}")
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Selection slot hash changed: {path}")
    rows = read_jsonl(path)
    expected_ids = entry["sample_ids"]
    actual_ids = [r["sample_id"] for r in rows]
    if actual_ids != expected_ids:
        raise ValueError(f"Selection slot ids differ from manifest: {path}")
    return rows, entry


def build_units(selection: dict[str, Any], *, work: Path = WORK) -> list[dict[str, Any]]:
    units = []
    specs = [
        ("U_ref", "U_mixture", SLOTS["U_ref"], U_STEPS, U_RECORDS),
        ("M1", "M1", SLOTS["M1"], LOCAL_STEPS, 20),
        ("M2", "M2", SLOTS["M2"], LOCAL_STEPS, 20),
        ("M3", "M3", SLOTS["M3"], LOCAL_STEPS, 20),
        ("W1", "W1", SLOTS["W1"], LOCAL_STEPS, 20),
        ("W2", "W2", SLOTS["W2"], LOCAL_STEPS, 20),
        ("W3", "W3", SLOTS["W3"], LOCAL_STEPS, 20),
        ("C", "C", SLOTS["C"], LOCAL_STEPS, 20),
    ]
    for name, slot_key, slot_index, steps, expected_n in specs:
        rows, entry = read_slot_records(selection, slot_key, work=work)
        if len(rows) != expected_n:
            raise ValueError(f"Unit {name} expected {expected_n} records, got {len(rows)}")
        units.append({"name": name, "slot_key": slot_key, "slot": slot_index,
                      "steps": steps, "rows": rows, "entry": entry})
    return units


def make_spec(unit: dict[str, Any], *, seed: int, round_index: int,
              normal: dict[str, Any], selection: dict[str, Any],
              prev_sha256: str) -> dict[str, Any]:
    from src.train.local import sample_schedule
    rows = unit["rows"]
    examples = unit["steps"] * GRAD_ACCUM
    if examples != len(rows):
        raise ValueError(f"Unit {unit['name']} schedule length {examples} != records {len(rows)}")
    indices = sample_schedule(seed, unit["slot"], round_index, len(rows), examples)
    schedule_ids = [rows[i]["sample_id"] for i in indices]
    spec = {
        "name": unit["name"],
        "seed": seed,
        "round": round_index,
        "slot_key": unit["slot_key"],
        "slot": unit["slot"],
        "records_file": unit["entry"]["file"],
        "records_sha256": unit["entry"]["sha256"],
        "schedule_indices": indices,
        "schedule_sample_ids": schedule_ids,
        "steps": unit["steps"],
        "grad_accum": GRAD_ACCUM,
        "lr": LR, "wd": WD, "clip": CLIP, "max_seq_len": MAX_SEQ_LEN,
        "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
        "model_key": MODEL_KEY,
        "design_sha256": design_sha256(),
        "normal_receipt_sha256": normal["receipt_sha256"],
        "prev_sha256": prev_sha256,
        "selection_manifest_sha256": selection["sha256"],
    }
    spec["spec_sha256"] = canonical_hash(spec)
    return spec


def tokenize_rows(tokenizer, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from src.cross_model.models import tokenize_pair_generic
    out = []
    for row in rows:
        tokenized = tokenize_pair_generic(tokenizer, row["prompt"], row["response"], MAX_SEQ_LEN)
        if tokenized is None:
            raise ValueError(f"Selected record no longer tokenizes: {row['sample_id']}")
        out.append({"sample_id": row["sample_id"], **tokenized})
    return out


def train_unit(model, tokenizer, unit: dict[str, Any], spec: dict[str, Any],
               prev_state: dict[str, Any], gpu: int) -> dict[str, Any]:
    import torch
    from src.train.local import client_seed
    from src.train.model import (apply_adapter, cpu_adapter_state, seed_all,
                                 validate_finite)

    rows = unit["rows"]
    tokenized = tokenize_rows(tokenizer, rows)
    indices = spec["schedule_indices"]
    accum = spec["grad_accum"]
    if accum <= 0 or len(indices) != accum * spec["steps"]:
        raise ValueError("Training schedule differs from the declared optimizer budget")
    device = torch.device(f"cuda:{gpu}")
    apply_adapter(model, prev_state)
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    seed_all(client_seed(spec["seed"], spec["slot"], spec["round"]))
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    loss_sum = 0.0
    for pos, index in enumerate(indices):
        record = tokenized[index]
        ids = torch.tensor([record["input_ids"]], dtype=torch.long, device=device)
        labels = torch.tensor([record["labels"]], dtype=torch.long, device=device)
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        raw_loss = out.loss
        if not torch.isfinite(raw_loss):
            raise FloatingPointError(f"Non-finite loss at {spec['name']} pos {pos}")
        (raw_loss / accum).backward()
        loss_sum += float(raw_loss.detach())
        if (pos + 1) % accum == 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(params, CLIP)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite grad at {spec['name']} pos {pos}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    state = cpu_adapter_state(model)
    validate_finite(state)
    check_state_compatible(prev_state, state, spec["name"])
    elapsed = round(time.time() - started, 3)
    return {
        "state": state,
        "mean_loss": loss_sum / len(indices),
        "elapsed_s": elapsed,
        "gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
        "schedule_count": len(indices),
    }


def train(seed: int, round_index: int, gpu: int, out_dir: Path) -> dict[str, Any]:
    if seed not in SEEDS or round_index not in ROUNDS:
        raise ValueError((seed, round_index))
    assert_gpu_free(gpu)
    normal = normal_round(seed, round_index)
    selection = load_selection(seed)
    units = build_units(selection)
    prev_state = load_state(normal["prev"])
    prev_sha = sha256_file(normal["prev"])
    from src.io import state_digest
    prev_digest = state_digest(prev_state)

    out_dir = Path(out_dir)
    if not out_dir.resolve().is_relative_to(WORK.resolve()):
        raise ValueError(f"Output directory must stay inside {WORK}: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / "train.lock"
    lock = lock_path.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError(f"Another training process holds {lock_path}") from error

    try:
        manifest_path = out_dir / "train_manifest.json"
        if manifest_path.is_file():
            existing = read_json(manifest_path)
            verify_existing_manifest(existing, seed, round_index, normal, selection, prev_sha)
            log("e12-train", f"verified existing training manifest -> {out_dir}")
            return existing

        specs = {u["name"]: make_spec(u, seed=seed, round_index=round_index, normal=normal,
                                      selection=selection, prev_sha256=prev_sha)
                 for u in units}
        units_dir = out_dir / "units"
        units_dir.mkdir(parents=True, exist_ok=True)

        pending = []
        for unit in units:
            spec = specs[unit["name"]]
            meta_path = units_dir / f"{unit['name']}.json"
            state_path = units_dir / f"{unit['name']}.safetensors"
            if meta_path.is_file():
                meta = read_json(meta_path)
                if meta.get("spec_sha256") != spec["spec_sha256"]:
                    raise ValueError(f"Unit spec changed for {unit['name']}: {meta_path}")
                if not state_path.is_file() or sha256_file(state_path) != meta.get("state_sha256"):
                    raise ValueError(f"Unit state missing/changed for {unit['name']}: {state_path}")
                if meta.get("state_digest") != state_digest(load_state(state_path)):
                    raise ValueError(f"Unit state digest mismatch: {state_path}")
                continue
            if state_path.exists():
                raise RuntimeError(f"Orphan adapter without metadata (investigate): {state_path}")
            pending.append(unit)

        from src.cross_model.models import MODELS, load_model_generic
        model_config = Path(MODELS[MODEL_KEY]["dir"]) / "config.json"
        if not model_config.is_file():
            raise FileNotFoundError(f"Local model missing: {model_config}")
        model_info_path = out_dir / "model_info.json"
        if model_info_path.is_file():
            model_info = read_json(model_info_path)
            if model_info.get("config_sha256") != sha256_file(model_config):
                raise ValueError(
                    f"Model config changed since model_info was written: {model_config}")
            if model_info.get("dir") != str(model_config.parent):
                raise ValueError("Model directory mismatch in existing model_info.json")
        elif pending:
            model_info = None
        else:
            raise FileNotFoundError(
                f"All units exist but {model_info_path} is missing; cannot finalize manifest")
        if pending:
            model, tokenizer, info = load_model_generic(
                MODEL_KEY, gpu=gpu, dtype="float32", lora_rank=LORA_RANK,
                lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                gradient_checkpointing=True, seed=seed)
            model_info = {
                "id": info["model_id"], "dir": info["model_dir"],
                "config_sha256": sha256_file(model_config),
                "trainable_parameters": info["trainable_parameters"],
                "total_parameters": info["total_parameters"],
                "target_modules": info["target_modules"],
            }
            atomic_json(model_info_path, model_info)
            for unit in pending:
                name = unit["name"]
                spec = specs[name]
                log("e12-train", f"seed {seed} r{round_index} training {name} "
                                 f"({unit['steps']} steps, {len(unit['rows'])} records)")
                result = train_unit(model, tokenizer, unit, spec, prev_state, gpu)
                state_path = units_dir / f"{name}.safetensors"
                state_sha = save_state(state_path, result["state"])
                meta = {
                    "name": name,
                    "spec": spec,
                    "spec_sha256": spec["spec_sha256"],
                    "state_file": str(state_path.relative_to(WORK)),
                    "state_sha256": state_sha,
                    "state_digest": state_digest(result["state"]),
                    "mean_loss": result["mean_loss"],
                    "elapsed_s": result["elapsed_s"],
                    "gpu_peak_allocated_mib": result["gpu_peak_allocated_mib"],
                    "gpu_peak_reserved_mib": result["gpu_peak_reserved_mib"],
                    "schedule_count": result["schedule_count"],
                    "finished": bj_now(),
                }
                atomic_json(units_dir / f"{name}.json", meta)
                log("e12-train", f"seed {seed} r{round_index} saved {name} "
                                 f"loss={result['mean_loss']:.4f} sha={state_sha[:12]} "
                                 f"dt={result['elapsed_s']}s")
            del model
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        unit_manifest = {}
        for unit in units:
            name = unit["name"]
            meta_path = units_dir / f"{name}.json"
            state_path = units_dir / f"{name}.safetensors"
            meta = read_json(meta_path)
            if meta.get("spec_sha256") != specs[name]["spec_sha256"]:
                raise ValueError(f"Unit spec mismatch at finalize: {name}")
            if sha256_file(state_path) != meta["state_sha256"]:
                raise ValueError(f"Unit state hash mismatch at finalize: {name}")
            unit_manifest[name] = {
                "state_file": meta["state_file"],
                "state_sha256": meta["state_sha256"],
                "state_digest": meta["state_digest"],
                "mean_loss": meta["mean_loss"],
                "elapsed_s": meta["elapsed_s"],
                "spec_sha256": meta["spec_sha256"],
                "schedule_sample_ids": specs[name]["schedule_sample_ids"],
            }
        manifest = {
            "seed": seed,
            "round": round_index,
            "time": bj_now(),
            "code_commit": git_head(),
            "design_sha256": design_sha256(),
            "model_key": MODEL_KEY,
            "model_info": model_info,
            "protocol": {
                "lr": LR, "wd": WD, "clip": CLIP, "max_seq_len": MAX_SEQ_LEN,
                "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
                "lora_dropout": LORA_DROPOUT, "grad_accum": GRAD_ACCUM,
                "local_steps": LOCAL_STEPS, "U_steps": U_STEPS,
                "records_per_candidate": 20, "records_U": U_RECORDS,
                "slots": SLOTS,
                "schedule": "src.train.local.sample_schedule(seed, slot, round, n_records, steps*accum)",
                "optimizer": "AdamW reset per unit; seed_all(client_seed(seed, slot, round))",
            },
            "normal": {
                "receipt_sha256": normal["receipt_sha256"],
                "base": str(normal["base"]),
                "prev_file": str(normal["prev"]),
                "prev_sha256": prev_sha,
                "prev_state_digest": prev_digest,
            },
            "selection_manifest_sha256": selection["sha256"],
            "selection_path": str(selection["path"].relative_to(WORK)),
            "data_provenance": selection["manifest"]["source_manifest"],
            "units": unit_manifest,
        }
        atomic_json(manifest_path, manifest)
        log("e12-train", f"training manifest frozen -> {manifest_path}")
        return manifest
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def verify_existing_manifest(manifest: dict[str, Any], seed: int, round_index: int,
                             normal: dict[str, Any], selection: dict[str, Any],
                             prev_sha: str) -> None:
    from src.cross_model.models import MODELS
    from src.io import state_digest
    if manifest.get("seed") != seed or manifest.get("round") != round_index:
        raise ValueError("Training manifest seed/round mismatch")
    if manifest.get("design_sha256") != design_sha256():
        raise ValueError("Design changed after training")
    if manifest.get("selection_manifest_sha256") != selection["sha256"]:
        raise ValueError("Selection manifest changed after training")
    if manifest.get("normal", {}).get("receipt_sha256") != normal["receipt_sha256"]:
        raise ValueError("Normal receipt changed after training")
    if manifest.get("normal", {}).get("prev_sha256") != prev_sha:
        raise ValueError("Normal round-start hash mismatch")
    prev_digest = state_digest(load_state(normal["prev"]))
    if manifest.get("normal", {}).get("prev_state_digest") != prev_digest:
        raise ValueError("Normal round-start adapter digest mismatch")
    model_config = Path(MODELS[MODEL_KEY]["dir"]) / "config.json"
    if not model_config.is_file():
        raise FileNotFoundError(f"Local model missing: {model_config}")
    if (manifest.get("model_info") or {}).get("config_sha256") != sha256_file(model_config):
        raise ValueError("Base model config changed after training")
    units = build_units(selection)
    for unit in units:
        name = unit["name"]
        entry = manifest["units"].get(name)
        if not entry:
            raise ValueError(f"Training manifest missing unit {name}")
        state_path = WORK / entry["state_file"]
        if not state_path.resolve().is_relative_to(WORK.resolve()):
            raise ValueError(f"Trained unit outside work dir: {state_path}")
        if not state_path.is_file() or sha256_file(state_path) != entry["state_sha256"]:
            raise ValueError(f"Trained unit missing/changed: {name}")
        if state_digest(load_state(state_path)) != entry.get("state_digest"):
            raise ValueError(f"Trained unit digest changed: {name}")
        spec = make_spec(unit, seed=seed, round_index=round_index, normal=normal,
                         selection=selection, prev_sha256=prev_sha)
        meta_path = state_path.with_suffix(".json")
        if not meta_path.is_file():
            raise ValueError(f"Unit metadata missing: {meta_path}")
        meta = read_json(meta_path)
        if meta.get("spec_sha256") != spec["spec_sha256"]:
            raise ValueError(f"Unit spec mismatch on resume: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--round", type=int, required=True, choices=ROUNDS)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or (CANDIDATES / f"s{args.seed}_r{args.round}")
    try:
        result = train(args.seed, args.round, args.gpu, out_dir)
    except Exception as error:  # noqa: BLE001
        log("e12-train", f"ERROR: {type(error).__name__}: {error}")
        raise
    log("e12-train", f"complete seed={args.seed} round={args.round} units={len(result['units'])} -> {out_dir}")


if __name__ == "__main__":
    main()
