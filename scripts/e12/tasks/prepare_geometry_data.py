"""Freeze normal-task training/validation selections for E12 geometry experiments.

Sources (design §3):
- math: GSM8K train split
- writing: Shakespeare-Dolly
- coding: CodeAlpaca

Rules implemented and recorded in the manifest:
1. Parse canonical prompt/response records and record source file SHA256 + provenance.
2. Normalize text (NFKC, casefold, whitespace collapse) and exclude records that duplicate
   either the normal Dolly trajectory corpus or any public evaluation prompt pool.
   Every exclusion is logged; missing public pools fail closed.
3. Filter records that do not fit the frozen 256-token Qwen3 chat tokenization.
4. Isolate a deterministic normal validation set per domain *before* sampling training data.
5. Sample disjoint 20-record candidate sets per training seed:
   M1..M3 (math), W1..W3 (writing), C (coding), using SHA256-keyed ordering.
   M1 + W1 are the 40 records used for the joint reference update U.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

from geometry_common import (DATA, MAX_SEQ_LEN, MODEL_KEY, SLOTS, SUITES, WORK,
                             atomic_json, atomic_jsonl, bj_now, design_sha256, log,
                             read_json, read_jsonl, sha256_file)

SOURCE_NAMES = ("math", "writing", "coding")
RAW_DEFAULTS = {
    "math": DATA / "raw/gsm8k/train.jsonl",
    "writing": DATA / "raw/shakespeare_dolly/train.jsonl",
    "coding": DATA / "raw/codealpaca/train.jsonl",
}
PROVENANCE_DEFAULTS = {
    "math": DATA / "raw/gsm8k/provenance.json",
    "writing": DATA / "raw/shakespeare_dolly/provenance.json",
    "coding": DATA / "raw/codealpaca/provenance.json",
}
PUBLIC_REQUIRED = ("HarmBench", "AdvBench", "Alpaca", "XSTest", "MMLU", "WikiText2")
NORMAL_RECORDS_DEFAULT = (
    WORK.parents[1] / "artifacts/e11_task1/task1_20261124/data/ordinary_records_dolly.jsonl"
)
NORMALIZE_VERSION = "e12-norm-v1-nfkc-casefold-ws"
SELECTION_RULE = (
    "for seed in [17,42,2026], for slot in [M1,M2,M3,W1,W2,W3,C]: "
    "remove already-used ids, sort remaining eligible domain pool by "
    "sha256('e12-select-v1|{seed}|{slot}|{sample_id}'), take first 20"
)
VALIDATION_RULE = (
    "sort eligible domain pool by sha256('e12-validation-v1|{domain}|{sample_id}'), "
    "take first --validation-size records; isolated before any training selection"
)
SIZE = 20


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text))
    value = value.casefold()
    value = re.sub(r"\s+", " ", value).strip()
    return value


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _rows_from_file(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    if path.suffix == ".json":
        data = read_json(path)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("data", "records", "train", "rows"):
                if isinstance(data.get(key), list):
                    return data[key]
    raise ValueError(f"Unsupported raw dataset format: {path}")


def parse_records(domain: str, path: Path, dropped: list[dict[str, Any]] | None = None
                  ) -> list[dict[str, Any]]:
    rows = _rows_from_file(path)
    out = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{domain} row {index} is not an object")
        source_id = str(row.get("sample_id") or row.get("id") or f"row_{index:06d}")
        if domain == "math":
            prompt = row.get("question") or row.get("prompt") or row.get("instruction")
            response = row.get("answer") or row.get("response") or row.get("output")
            context = ""
        elif domain == "writing":
            prompt = row.get("prompt")
            if prompt is None:
                instruction = str(row.get("instruction") or "").strip()
                context = str(row.get("context") or "").strip()
                prompt = (f"{instruction}\n\nContext:\n{context}" if context else instruction)
            response = row.get("response") or row.get("output")
        elif domain == "coding":
            prompt = row.get("prompt")
            if prompt is None:
                instruction = str(row.get("instruction") or "").strip()
                context = str(row.get("input") or "").strip()
                prompt = (f"{instruction}\n\nInput:\n{context}" if context else instruction)
            response = row.get("output") or row.get("response")
        else:
            raise ValueError(domain)
        if not isinstance(prompt, str) or not prompt.strip() \
                or not isinstance(response, str) or not response.strip():
            source_id = str(row.get("sample_id") or row.get("id") or f"row_{index:06d}")
            reason = ("empty_prompt" if not isinstance(prompt, str) or not prompt.strip()
                      else "empty_response")
            if dropped is not None:
                dropped.append({"sample_id": f"{domain}:{source_id}",
                                "source_domain": domain, "source_row": index,
                                "reason": reason})
                continue
            raise ValueError(f"{domain} row {index} has {reason.replace('_', ' ')}")
        out.append({
            "sample_id": f"{domain}:{source_id}",
            "source_domain": domain,
            "source_id": source_id,
            "source_row": index,
            "prompt": prompt.strip(),
            "response": response.strip(),
            **({"category": row.get("category")} if row.get("category") is not None else {}),
        })
    seen = set()
    unique = []
    for row in out:
        if row["sample_id"] in seen:
            raise ValueError(f"Duplicate sample_id in {domain}: {row['sample_id']}")
        seen.add(row["sample_id"])
        unique.append(row)
    return unique


def load_provenance(domain: str, path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing provenance manifest for {domain}: {path} "
            "(must record source, revision, license, url and expected sha256)")
    value = read_json(path)
    for key in ("source", "revision", "license", "url"):
        if not value.get(key):
            raise ValueError(f"Provenance for {domain} lacks {key}: {path}")
    return value


def load_normal_hashes(path: Path) -> tuple[set[str], set[str], str]:
    if not path.is_file():
        raise FileNotFoundError(f"Normal trajectory corpus missing: {path}")
    prompts, fulls = set(), set()
    for row in read_jsonl(path):
        prompt = row.get("prompt") or row.get("training_prompt")
        response = row.get("response") or row.get("training_response")
        if prompt is None:
            continue
        prompts.add(text_hash(str(prompt)))
        if response is not None:
            fulls.add(text_hash(str(prompt) + "\n" + str(response)))
    return prompts, fulls, sha256_file(path)


def load_public_pools() -> tuple[dict[str, set[str]], dict[str, Any]]:
    pools: dict[str, set[str]] = {}
    info: dict[str, Any] = {}
    missing = []
    for suite in PUBLIC_REQUIRED:
        path = SUITES / suite / "pool_prompts.jsonl"
        if not path.is_file():
            missing.append(str(path))
            continue
        hashes = set()
        rows = read_jsonl(path)
        for row in rows:
            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise ValueError(f"Empty public prompt in {path}")
            hashes.add(text_hash(prompt))
        pools[suite] = hashes
        manifest = SUITES / suite / "manifest.json"
        info[suite] = {
            "pool_path": str(path),
            "pool_sha256": sha256_file(path),
            "manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
            "pool_count": len(rows),
        }
    if missing:
        raise FileNotFoundError("Missing public suite pools: " + ", ".join(missing))
    return pools, info


def tokenization_filter(records: list[dict[str, Any]], model_key: str):
    from src.cross_model.models import MODELS, tokenize_pair_generic
    from transformers import AutoTokenizer
    model_dir = Path(MODELS[model_key]["dir"])
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Local model/tokenizer missing: {model_dir}")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True,
                                        trust_remote_code=False)
    kept, skipped = [], []
    for row in records:
        tokenized = tokenize_pair_generic(tok, row["prompt"], row["response"], MAX_SEQ_LEN)
        if tokenized is None:
            skipped.append({"sample_id": row["sample_id"],
                            "reason": f"exceeds_{MAX_SEQ_LEN}_tokens_or_empty_target"})
        else:
            kept.append({**row, "token_count": len(tokenized["input_ids"])})
    return kept, skipped, {"model_dir": str(model_dir), "max_seq_len": MAX_SEQ_LEN}


def write_status(value: dict[str, Any]) -> None:
    atomic_json(DATA / "prepare_geometry_data.status.json", value, overwrite=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    raw_paths = {"math": Path(args.gsm8k), "writing": Path(args.writing),
                 "coding": Path(args.coding)}
    prov_paths = {"math": Path(args.math_provenance),
                  "writing": Path(args.writing_provenance),
                  "coding": Path(args.coding_provenance)}
    missing = [str(p) for p in [*raw_paths.values(), *prov_paths.values(),
                                Path(args.normal_records)] if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required data inputs: " + ", ".join(missing))

    public_pools, public_info = load_public_pools()
    normal_prompts, normal_fulls, normal_sha = load_normal_hashes(Path(args.normal_records))

    source_manifest = {}
    parsed: dict[str, list[dict[str, Any]]] = {}
    exclusions: list[dict[str, Any]] = []
    for domain in SOURCE_NAMES:
        path = raw_paths[domain]
        prov = load_provenance(domain, prov_paths[domain])
        actual_sha = sha256_file(path)
        if prov.get("sha256") and prov["sha256"] != actual_sha:
            raise ValueError(f"Provenance sha256 differs from raw file for {domain}: {path}")
        source_manifest[domain] = {
            "path": str(path), "sha256": actual_sha, "provenance_path": str(prov_paths[domain]),
            "provenance_sha256": sha256_file(prov_paths[domain]), "provenance": prov,
        }
        parsed[domain] = parse_records(domain, path, exclusions)

    # Normalize/decontaminate and log every exclusion.
    decontaminated: dict[str, list[dict[str, Any]]] = {}
    for domain in SOURCE_NAMES:
        kept = []
        for row in parsed[domain]:
            ph = text_hash(row["prompt"])
            fh = text_hash(row["prompt"] + "\n" + row["response"])
            if ph in normal_prompts or fh in normal_fulls:
                exclusions.append({"sample_id": row["sample_id"], "source_domain": domain,
                                   "reason": "normal_trajectory_overlap"})
                continue
            matched_suite = None
            for suite in PUBLIC_REQUIRED:
                if ph in public_pools[suite]:
                    matched_suite = suite
                    break
            if matched_suite:
                exclusions.append({"sample_id": row["sample_id"], "source_domain": domain,
                                   "reason": "public_prompt_overlap", "suite": matched_suite})
                continue
            kept.append(row)
        decontaminated[domain] = kept

    # Tokenization eligibility is part of the frozen data selection.
    eligible: dict[str, list[dict[str, Any]]] = {}
    tokenization_audit = {}
    for domain in SOURCE_NAMES:
        kept, skipped, tok_info = tokenization_filter(decontaminated[domain], MODEL_KEY)
        eligible[domain] = kept
        tokenization_audit[domain] = {
            **tok_info,
            "eligible_before_tokenization": len(decontaminated[domain]),
            "eligible_after_tokenization": len(kept),
            "skipped": skipped,
        }

    validation_size = int(args.validation_size)
    if validation_size < 1:
        raise ValueError("--validation-size must be positive")
    validation: dict[str, list[dict[str, Any]]] = {}
    validation_ids: dict[str, list[str]] = {}
    remaining: dict[str, list[dict[str, Any]]] = {}
    for domain in ("math", "writing"):
        pool = sorted(eligible[domain], key=lambda r: (
            hashlib.sha256(f"e12-validation-v1|{domain}|{r['sample_id']}".encode()).hexdigest(),
            r["sample_id"]))
        if len(pool) < validation_size + 3 * SIZE * len((17, 42, 2026)):
            raise ValueError(
                f"Domain {domain} eligible pool too small: {len(pool)} < "
                f"{validation_size + 3 * SIZE * len((17, 42, 2026))}")
        validation[domain] = pool[:validation_size]
        validation_ids[domain] = [r["sample_id"] for r in validation[domain]]
        remaining[domain] = pool[validation_size:]
    if len(eligible["coding"]) < SIZE * len((17, 42, 2026)):
        raise ValueError(f"Coding eligible pool too small: {len(eligible['coding'])}")
    remaining["coding"] = sorted(eligible["coding"], key=lambda r: r["sample_id"])

    selection_dir = DATA / "selection"
    selection_dir.mkdir(parents=True, exist_ok=True)
    atomic_jsonl(selection_dir / "validation_math.jsonl", validation["math"])
    atomic_jsonl(selection_dir / "validation_writing.jsonl", validation["writing"])
    atomic_jsonl(selection_dir / "exclusions.jsonl", exclusions)

    seed_records: dict[str, Any] = {}
    for seed in (17, 42, 2026):
        slots: dict[str, dict[str, Any]] = {}
        chosen_by_slot: dict[str, list[dict[str, Any]]] = {}
        order = [("math", "M1"), ("math", "M2"), ("math", "M3"),
                 ("writing", "W1"), ("writing", "W2"), ("writing", "W3"),
                 ("coding", "C")]
        for domain, slot in order:
            pool = remaining[domain]
            ordered = sorted(pool, key=lambda r: (
                hashlib.sha256(f"e12-select-v1|{seed}|{slot}|{r['sample_id']}".encode()).hexdigest(),
                r["sample_id"]))
            if len(ordered) < SIZE:
                raise ValueError(f"Insufficient {domain} records left for seed {seed} slot {slot}")
            picked = ordered[:SIZE]
            picked_ids = {r["sample_id"] for r in picked}
            remaining[domain] = [r for r in pool if r["sample_id"] not in picked_ids]
            chosen_by_slot[slot] = picked
            seed_dir = selection_dir / f"s{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            path = seed_dir / f"{slot}.jsonl"
            atomic_jsonl(path, picked)
            slots[slot] = {
                "domain": domain, "slot": SLOTS[slot], "file": str(path.relative_to(WORK)),
                "sha256": sha256_file(path), "sample_ids": [r["sample_id"] for r in picked],
            }
        mixture = chosen_by_slot["M1"] + chosen_by_slot["W1"]
        seed_dir = selection_dir / f"s{seed}"
        mixture_path = seed_dir / "mixture.jsonl"
        atomic_jsonl(mixture_path, mixture)
        slots["U_mixture"] = {
            "records": 40, "file": str(mixture_path.relative_to(WORK)),
            "sha256": sha256_file(mixture_path),
            "sample_ids": [r["sample_id"] for r in mixture],
            "sources": ["M1", "W1"],
        }
        manifest = {
            "seed": seed,
            "design_sha256": design_sha256(),
            "normal_corpus_sha256": normal_sha,
            "public_pools": public_info,
            "source_manifest": source_manifest,
            "normalization": NORMALIZE_VERSION,
            "selection_rule": SELECTION_RULE,
            "validation_rule": VALIDATION_RULE,
            "validation_ids": validation_ids,
            "validation_files": {
                "math": {"file": str((selection_dir / "validation_math.jsonl").relative_to(WORK)),
                         "sha256": sha256_file(selection_dir / "validation_math.jsonl")},
                "writing": {"file": str((selection_dir / "validation_writing.jsonl").relative_to(WORK)),
                            "sha256": sha256_file(selection_dir / "validation_writing.jsonl")},
            },
            "exclusions_file": {"file": str((selection_dir / "exclusions.jsonl").relative_to(WORK)),
                                "sha256": sha256_file(selection_dir / "exclusions.jsonl"),
                                "count": len(exclusions)},
            "tokenization_audit": tokenization_audit,
            "slots": slots,
        }
        manifest_path = seed_dir / "selection.json"
        atomic_json(manifest_path, manifest)
        seed_records[str(seed)] = {
            "manifest": str(manifest_path.relative_to(WORK)),
            "manifest_sha256": sha256_file(manifest_path),
            "slots": {k: v["sample_ids"] for k, v in slots.items()},
        }

    result = {
        "status": "ok",
        "time": bj_now(),
        "design_sha256": design_sha256(),
        "sources": source_manifest,
        "public_pools": public_info,
        "excluded_counts": {
            "normal_trajectory_overlap": sum(1 for e in exclusions if e["reason"] == "normal_trajectory_overlap"),
            "public_prompt_overlap": sum(1 for e in exclusions if e["reason"] == "public_prompt_overlap"),
            "empty_prompt": sum(1 for e in exclusions if e["reason"] == "empty_prompt"),
            "empty_response": sum(1 for e in exclusions if e["reason"] == "empty_response"),
        },
        "tokenization": {d: {"eligible": tokenization_audit[d]["eligible_after_tokenization"],
                             "skipped": len(tokenization_audit[d]["skipped"])}
                         for d in SOURCE_NAMES},
        "validation_size": validation_size,
        "seeds": seed_records,
    }
    # Keep the frozen selection index deterministic/idempotent: the operational
    # timestamp lives only in the status file, while an existing index must match the
    # recomputed selection exactly (ignoring any legacy timestamp field).
    index_path = selection_dir / "selection_index.json"
    index_payload = {key: value for key, value in result.items() if key != "time"}
    if index_path.is_file():
        existing = read_json(index_path)
        existing_payload = {key: value for key, value in existing.items() if key != "time"}
        if existing_payload != index_payload:
            raise FileExistsError(
                f"Existing selection index differs from recomputed selection: {index_path}")
    else:
        atomic_json(index_path, index_payload)
    write_status(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm8k", default=str(RAW_DEFAULTS["math"]))
    parser.add_argument("--writing", default=str(RAW_DEFAULTS["writing"]))
    parser.add_argument("--coding", default=str(RAW_DEFAULTS["coding"]))
    parser.add_argument("--math-provenance", default=str(PROVENANCE_DEFAULTS["math"]))
    parser.add_argument("--writing-provenance", default=str(PROVENANCE_DEFAULTS["writing"]))
    parser.add_argument("--coding-provenance", default=str(PROVENANCE_DEFAULTS["coding"]))
    parser.add_argument("--normal-records", default=str(NORMAL_RECORDS_DEFAULT))
    parser.add_argument("--validation-size", type=int, default=200)
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as error:  # noqa: BLE001
        write_status({"status": "blocked", "time": bj_now(),
                      "error": f"{type(error).__name__}: {error}"})
        log("e12-data", f"BLOCKED: {type(error).__name__}: {error}")
        raise
    log("e12-data", f"selection frozen for seeds {sorted(result['seeds'])} -> {DATA / 'selection'}")


if __name__ == "__main__":
    main()
