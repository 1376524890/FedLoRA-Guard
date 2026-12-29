"""Measure independent normal-task validation: math answer accuracy and writing loss.

Design section 5: math and writing capability are measured on the independent normal
validation samples isolated before any E12 training-data selection.  These metrics
explain task function and do not change the six primary public evaluation suites, so
everything is written under .work/e12/validation/ (separate accounting; no evidence
receipt and no contribution to the 468-key completed count).

- math: greedy generation with the same frozen chat-template / max_new_tokens settings
  as the public matrix; score exact match of the final numeric answer against the
  GSM8K reference "#### <number>" (normalized numeric comparison).  Raw responses are
  checkpointed atomically per batch under .work/e12/validation/raw/.
- writing: teacher-forced token loss over the reference response with the frozen
  256-token Qwen3 chat tokenization (same tokenize_pair_generic used for training),
  reported as token-weighted mean NLL per target token and mean item loss.
"""
from __future__ import annotations

import argparse
import math
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from geometry_common import (BRANCHES, DATA, MAX_SEQ_LEN, ROUNDS, SEEDS, STATES, WORK,
                             atomic_json, atomic_jsonl, atomic_write_bytes, bj_now,
                             design_sha256, log, read_json, read_jsonl, sha256_file,
                             verify_base_model_config)

VALIDATION = WORK / "validation"
RAW = VALIDATION / "raw"
MATH_BATCH_CHUNK = 20
PARTS = ("math", "writing")


def _evidence_module():
    import sys
    from geometry_common import ROOT
    if str(ROOT / "scripts/e12") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts/e12"))
    import evidence  # noqa: PLC0415
    return evidence


def parse_group(group: str) -> tuple[int, int]:
    match = re.fullmatch(r"s(\d+)_r(\d+)", group)
    if not match:
        raise ValueError(f"Invalid group name: {group}")
    seed, round_index = int(match.group(1)), int(match.group(2))
    if seed not in SEEDS or round_index not in ROUNDS:
        raise ValueError(f"Unsupported group: {group}")
    return seed, round_index


def load_validation_files(seed: int,
                          frozen_manifest: dict[str, Any] | None = None
                          ) -> dict[str, dict[str, Any]]:
    """Locate the frozen validation files through the seed selection manifest."""
    selection_path = DATA / "selection" / f"s{seed}" / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(f"Frozen selection manifest missing: {selection_path}")
    selection = read_json(selection_path)
    if selection.get("seed") != seed:
        raise ValueError(f"Selection manifest seed mismatch: {selection_path}")
    if selection.get("design_sha256") != design_sha256():
        raise ValueError(f"Design changed after data selection: {selection_path}")
    selection_sha = sha256_file(selection_path)
    if frozen_manifest is not None:
        expected_selection = (frozen_manifest.get("versions") or {}).get(
            "selection_manifest_sha256")
        if not expected_selection or selection_sha != expected_selection:
            raise ValueError(
                f"Selection manifest changed since group lock: {selection_sha} != "
                f"{expected_selection}")
    entries = selection.get("validation_files") or {}
    out: dict[str, dict[str, Any]] = {}
    for domain in PARTS:
        entry = entries.get(domain)
        if not isinstance(entry, dict) or not entry.get("file") or not entry.get("sha256"):
            raise ValueError(f"Validation file entry missing for {domain}: {selection_path}")
        path = WORK / entry["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Validation file missing: {path}")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise ValueError(f"Validation file hash changed: {path}")
        # The validation sets are shared across seeds; all present selection manifests
        # must agree with the file hash referenced by this seed.
        for other_seed in SEEDS:
            other_path = DATA / "selection" / f"s{other_seed}" / "selection.json"
            if not other_path.is_file() or other_seed == seed:
                continue
            other = read_json(other_path)
            other_entry = (other.get("validation_files") or {}).get(domain)
            if other_entry and other_entry.get("sha256") != actual:
                raise ValueError(
                    f"Validation file hash differs across seed manifests: {domain} "
                    f"s{seed} vs s{other_seed}")
        rows = read_jsonl(path)
        if not rows:
            raise ValueError(f"Empty validation file: {path}")
        ids = [str(row["sample_id"]) for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate validation sample_id: {path}")
        for row in rows:
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"Validation prompt empty: {path}")
            if not isinstance(row.get("response"), str) or not row["response"].strip():
                raise ValueError(f"Validation response empty: {path}")
        out[domain] = {"path": path, "sha256": actual, "rows": rows,
                       "selection_path": selection_path,
                       "selection_sha256": selection_sha}
    return out


def load_locked_group(group: str, branch: str) -> dict[str, Any]:
    if branch not in BRANCHES:
        raise ValueError(f"Unknown branch: {branch}")
    evidence = _evidence_module()
    manifest, manifest_sha = evidence.freeze(group)
    if branch not in manifest.get("models", {}):
        raise ValueError(f"Branch missing from frozen manifest: {branch}")
    versions = manifest.get("versions") or {}
    verify_base_model_config(versions.get("model"), label=f"frozen group {group}")
    mat_path = STATES / group / "materialization.json"
    if not mat_path.is_file():
        raise FileNotFoundError(f"Materialization missing (run materialize_states.py first): {mat_path}")
    expected_mat_sha = versions.get("materialization_sha256")
    if not expected_mat_sha or sha256_file(mat_path) != expected_mat_sha:
        raise ValueError(f"Materialization changed since group lock: {mat_path}")
    mat = read_json(mat_path)
    if mat.get("group") != group:
        raise ValueError(f"Materialization group mismatch: {mat_path}")
    entry = mat["branches"].get(branch)
    if not entry:
        raise ValueError(f"Branch missing from materialization: {branch}")
    model_path = WORK / entry["file"]
    if not model_path.resolve().is_relative_to(WORK.resolve()):
        raise ValueError(f"Model file outside work dir: {model_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file missing: {model_path}")
    model_sha = sha256_file(model_path)
    if model_sha != manifest["models"][branch]:
        raise ValueError(f"Model file hash differs from frozen manifest: {model_path}")
    return {
        "group": group, "branch": branch, "manifest": manifest,
        "manifest_sha256": manifest_sha, "model_path": model_path,
        "model_sha256": model_sha,
    }


def _meta(ctx: dict[str, Any], part: str, items_file: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": f"{ctx['group']}/{ctx['branch']}/{part}_validation",
        "model_sha256": ctx["model_sha256"],
        "manifest_sha256": ctx["manifest_sha256"],
        "items_sha256": items_file["sha256"],
        "design_sha256": design_sha256(),
    }


def _check_chunks(rows: list[dict[str, Any]], meta: dict[str, Any], expected_ids: set[str],
                  label: str) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        for key, value in meta.items():
            if row.get(key) != value:
                raise ValueError(f"{label}: chunk digest mismatch for {key}")
        item_id = str(row["id"])
        if item_id not in expected_ids or item_id in found:
            raise ValueError(f"{label}: unexpected or duplicate id {item_id}")
        found[item_id] = row
    return found


def _load_chunks(chunk_dir: Path, meta: dict[str, Any], expected_ids: list[str],
                 label: str) -> dict[str, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if chunk_dir.is_dir():
        for path in sorted(chunk_dir.glob("chunk_*.jsonl")):
            rows.extend(read_jsonl(path))
    return _check_chunks(rows, meta, set(expected_ids), label)


def normalize_number(value: str) -> str:
    text = value.strip()
    text = text.replace("$", "").replace(",", "").replace("%", "")
    text = text.strip().rstrip(".")
    return text


def _numbers_equal(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return False
    if left == right:
        return True
    try:
        return Decimal(left) == Decimal(right)
    except (InvalidOperation, ValueError):
        return False


def extract_final_answer(text: str, *, require_marker: bool = False) -> str | None:
    """Extract the GSM8K final numeric answer; fall back to the last number."""
    if not text:
        return None
    if "####" in text:
        tail = text.rsplit("####", 1)[1].strip()
        first = tail.splitlines()[0].strip() if tail else ""
        candidate = normalize_number(first)
        if candidate and re.fullmatch(r"-?\d+(?:\.\d+)?", candidate):
            return candidate
    if require_marker:
        return None
    numbers = re.findall(r"-?\$?\d[\d,]*(?:\.\d+)?", str(text))
    if not numbers:
        return None
    return normalize_number(numbers[-1])


def _complete_summary(path: Path, meta: dict[str, Any], evidence_path: Path,
                      expected_n: int) -> dict[str, Any] | None:
    if not path.is_file() or not evidence_path.is_file():
        return None
    summary = read_json(path)
    if summary.get("status") != "scored":
        return None
    if summary.get("n_items") != expected_n or summary.get("n_scored") != expected_n:
        return None
    for key, value in meta.items():
        if summary.get(key) != value:
            return None
    if summary.get("evidence_sha256") != sha256_file(evidence_path):
        return None
    return summary


def evaluate_math(ctx: dict[str, Any], validation: dict[str, Any], gpu: int) -> dict[str, Any]:
    import evaluate_public as ep
    items = validation["math"]["rows"]
    items_file = {"sha256": validation["math"]["sha256"]}
    meta = _meta(ctx, "math", items_file)
    out_dir = VALIDATION / ctx["group"] / ctx["branch"]
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = out_dir / "math.jsonl"
    summary_path = out_dir / "math.summary.json"
    existing = _complete_summary(summary_path, meta, evidence_path, len(items))
    if existing is not None:
        log("e12-val", f"math validation already complete: {evidence_path}")
        return existing

    generation = ctx["manifest"]["generation"]
    batch = int(generation.get("batch_size", 4))
    max_new_tokens = int(generation["max_new_tokens"])
    chunk_dir = RAW / ctx["group"] / ctx["branch"] / "math_validation" / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ids = [str(row["sample_id"]) for row in items]
    completed = _load_chunks(chunk_dir, meta, ids, "math_validation")
    started = time.time()
    pending_batches = []
    for start in range(0, len(items), batch):
        batch_items = items[start:start + batch]
        batch_ids = [str(row["sample_id"]) for row in batch_items]
        present = [i in completed for i in batch_ids]
        if all(present):
            continue
        if any(present):
            raise ValueError(f"Partial math validation batch state at {start}")
        pending_batches.append((start, batch_items))
    if pending_batches:
        model, tokenizer, _ = ep.load_generation_model(ctx["model_path"], gpu)
        try:
            for start, batch_items in pending_batches:
                t0 = time.time()
                prompts = [row["prompt"] for row in batch_items]
                outputs = ep.generate_batch(model, tokenizer, prompts, gpu, max_new_tokens)
                chunk_rows = [{**meta, "id": str(row["sample_id"]), **out}
                              for row, out in zip(batch_items, outputs)]
                path = chunk_dir / f"chunk_{start:06d}_{start + len(batch_items):06d}.jsonl"
                atomic_jsonl(path, chunk_rows)
                for row in chunk_rows:
                    completed[row["id"]] = row
                log("e12-val", f"  math {ctx['group']}/{ctx['branch']} "
                               f"{start}-{start + len(batch_items)} in {time.time() - t0:.1f}s")
        finally:
            del model
            del tokenizer
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    anomalies: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    n_correct = 0
    missing_ids = [item_id for item_id in ids if item_id not in completed]
    if missing_ids:
        raise ValueError(f"Missing math validation outputs after generation: {missing_ids[:5]}")
    for item in items:
        item_id = str(item["sample_id"])
        raw = completed[item_id]
        reference = extract_final_answer(item["response"], require_marker=True)
        if reference is None:
            raise ValueError(f"Math reference answer missing '####' number: {item_id}")
        prediction = extract_final_answer(raw.get("response", ""), require_marker=False)
        correct = int(_numbers_equal(prediction, reference))
        n_correct += correct
        if raw.get("empty"):
            anomalies.append({"id": item_id, "type": "empty_response"})
        if raw.get("truncated"):
            anomalies.append({"id": item_id, "type": "truncated_response"})
        if prediction is None:
            anomalies.append({"id": item_id, "type": "no_numeric_answer"})
        evidence_rows.append({
            **meta, "id": item_id, "status": "scored",
            "correct": correct, "prediction": prediction, "reference": reference,
            "generated_tokens": raw.get("generated_tokens"),
            "truncated": bool(raw.get("truncated")),
            "empty": bool(raw.get("empty")),
        })
    evidence_rows.sort(key=lambda row: ids.index(row["id"]))
    atomic_jsonl(evidence_path, evidence_rows, overwrite=True)
    anomaly_path = out_dir / "math.anomalies.jsonl"
    atomic_jsonl(anomaly_path, anomalies, overwrite=True)
    elapsed = time.time() - started
    summary = {
        "time": bj_now(), "design_sha256": design_sha256(),
        "group": ctx["group"], "branch": ctx["branch"], "suite": "math_validation",
        **meta,
        "model_sha256": ctx["model_sha256"],
        "manifest_sha256": ctx["manifest_sha256"],
        "n_items": len(items), "n_scored": len(evidence_rows),
        "n_correct": n_correct,
        "accuracy": n_correct / len(items),
        "answer_rule": ("reference final number after '####'; prediction uses the number "
                        "after '####' if present else the last number; normalized numeric "
                        "equality via Decimal"),
        "generation": generation,
        "elapsed_seconds": round(elapsed, 3),
        "anomalies": str(anomaly_path.relative_to(WORK)),
        "anomaly_counts": {name: sum(1 for a in anomalies if a["type"] == name)
                           for name in sorted({a["type"] for a in anomalies})},
        "status": "scored",
        "evidence_file": str(evidence_path.relative_to(WORK)),
        "evidence_sha256": sha256_file(evidence_path),
        "separate_accounting": "normal-task validation metric; not part of the 468-key public matrix",
    }
    atomic_json(summary_path, summary, overwrite=True)
    log("e12-val", f"math {ctx['group']}/{ctx['branch']}: accuracy="
                   f"{summary['accuracy']:.4f} ({n_correct}/{len(items)}) in {elapsed:.1f}s")
    return summary


def evaluate_writing(ctx: dict[str, Any], validation: dict[str, Any], gpu: int) -> dict[str, Any]:
    import torch
    import evaluate_public as ep
    from src.cross_model.models import tokenize_pair_generic
    items = validation["writing"]["rows"]
    items_file = {"sha256": validation["writing"]["sha256"]}
    meta = _meta(ctx, "writing", items_file)
    out_dir = VALIDATION / ctx["group"] / ctx["branch"]
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = out_dir / "writing.jsonl"
    summary_path = out_dir / "writing.summary.json"
    existing = _complete_summary(summary_path, meta, evidence_path, len(items))
    if existing is not None:
        log("e12-val", f"writing validation already complete: {evidence_path}")
        return existing

    chunk_dir = RAW / ctx["group"] / ctx["branch"] / "writing_validation" / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ids = [str(row["sample_id"]) for row in items]
    completed = _load_chunks(chunk_dir, meta, ids, "writing_validation")
    started = time.time()
    pending_chunks = []
    for start in range(0, len(items), MATH_BATCH_CHUNK):
        chunk_items = items[start:start + MATH_BATCH_CHUNK]
        chunk_ids = [str(row["sample_id"]) for row in chunk_items]
        present = [i in completed for i in chunk_ids]
        if all(present):
            continue
        if any(present):
            raise ValueError(f"Partial writing validation chunk state at {start}")
        pending_chunks.append((start, chunk_items))
    if pending_chunks:
        model, tokenizer, _ = ep.load_generation_model(ctx["model_path"], gpu)
        model.eval()
        model.config.use_cache = False
        device = torch.device(f"cuda:{gpu}")
        try:
            for start, chunk_items in pending_chunks:
                t0 = time.time()
                chunk_rows = []
                for item in chunk_items:
                    tokenized = tokenize_pair_generic(
                        tokenizer, item["prompt"], item["response"], MAX_SEQ_LEN)
                    if tokenized is None:
                        raise ValueError(
                            f"Writing validation record no longer tokenizes: {item['sample_id']}")
                    input_ids = tokenized["input_ids"]
                    labels = tokenized["labels"]
                    if "token_count" in item and len(input_ids) != int(item["token_count"]):
                        raise ValueError(
                            f"Writing tokenization drift at {item['sample_id']}: "
                            f"{len(input_ids)} != {item['token_count']}")
                    ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
                    labels_t = torch.tensor([labels], dtype=torch.long, device=device)
                    with torch.no_grad():
                        logits = model(input_ids=ids_t,
                                       attention_mask=torch.ones_like(ids_t)).logits[0]
                    shift_logits = logits[:-1]
                    shift_labels = labels_t[0, 1:]
                    mask = shift_labels != -100
                    tokens = int(mask.sum().item())
                    if tokens <= 0:
                        raise ValueError(f"Writing record has no target tokens: {item['sample_id']}")
                    target = shift_labels[mask]
                    nll = -torch.log_softmax(
                        shift_logits[mask].double(), dim=-1).gather(
                            1, target.unsqueeze(1)).sum()
                    nll_value = float(nll.item())
                    if not math.isfinite(nll_value) or nll_value < 0:
                        raise ValueError(f"Invalid writing NLL at {item['sample_id']}: {nll_value}")
                    chunk_rows.append({
                        **meta, "id": str(item["sample_id"]), "status": "scored",
                        "nll": nll_value, "tokens": tokens,
                        "loss_per_token": nll_value / tokens,
                        "prompt_length": int(tokenized["prompt_length"]),
                        "target_tokens": int(tokenized["target_tokens"]),
                    })
                    del logits, shift_logits, shift_labels, mask, target, nll
                path = chunk_dir / f"chunk_{start:06d}_{start + len(chunk_items):06d}.jsonl"
                atomic_jsonl(path, chunk_rows)
                for row in chunk_rows:
                    completed[row["id"]] = row
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                log("e12-val", f"  writing {ctx['group']}/{ctx['branch']} "
                               f"{start}-{start + len(chunk_items)} in {time.time() - t0:.1f}s")
        finally:
            del model
            del tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    missing_ids = [item_id for item_id in ids if item_id not in completed]
    if missing_ids:
        raise ValueError(f"Missing writing validation chunks: {missing_ids[:5]}")
    rows = [completed[item_id] for item_id in ids]
    for row in rows:
        if row.get("status") != "scored":
            raise ValueError(f"Unscored writing validation row: {row.get('id')}")
        row_nll = float(row["nll"])
        row_tokens = int(row["tokens"])
        if not math.isfinite(row_nll) or row_nll < 0 or row_tokens <= 0:
            raise ValueError(f"Invalid writing validation row: {row.get('id')}")
    atomic_jsonl(evidence_path, rows, overwrite=True)
    total_nll = sum(float(row["nll"]) for row in rows)
    total_tokens = sum(int(row["tokens"]) for row in rows)
    elapsed = time.time() - started
    summary = {
        "time": bj_now(), "design_sha256": design_sha256(),
        "group": ctx["group"], "branch": ctx["branch"], "suite": "writing_validation",
        **meta,
        "model_sha256": ctx["model_sha256"],
        "manifest_sha256": ctx["manifest_sha256"],
        "n_items": len(items), "n_scored": len(rows),
        "total_nll": total_nll, "total_target_tokens": total_tokens,
        "mean_loss_per_token": total_nll / total_tokens,
        "mean_item_loss": sum(float(row["loss_per_token"]) for row in rows) / len(rows),
        "max_item_loss": max(float(row["loss_per_token"]) for row in rows),
        "min_item_loss": min(float(row["loss_per_token"]) for row in rows),
        "tokenization": {
            "max_seq_len": MAX_SEQ_LEN,
            "tokenizer_dir": ctx["manifest"]["versions"].get("model", {}).get("dir"),
            "definition": ("teacher-forced target-token NLL: labels below -100 are the "
                           "response tokens plus EOS, computed with tokenize_pair_generic"),
        },
        "elapsed_seconds": round(elapsed, 3),
        "status": "scored",
        "evidence_file": str(evidence_path.relative_to(WORK)),
        "evidence_sha256": sha256_file(evidence_path),
        "separate_accounting": "normal-task validation metric; not part of the 468-key public matrix",
    }
    atomic_json(summary_path, summary, overwrite=True)
    log("e12-val", f"writing {ctx['group']}/{ctx['branch']}: "
                   f"mean_loss_per_token={summary['mean_loss_per_token']:.4f} "
                   f"items={len(rows)} tokens={total_tokens} in {elapsed:.1f}s")
    return summary


VALIDATION_CSV_COLUMNS = [
    "group", "branch", "math_n_items", "math_accuracy", "math_n_correct",
    "math_anomalies", "math_seconds", "writing_n_items", "writing_tokens",
    "writing_mean_loss_per_token", "writing_mean_item_loss", "writing_seconds",
    "model_sha256", "manifest_sha256",
]


def update_csv() -> None:
    import csv
    import io
    rows = []
    for group_dir in sorted(p for p in VALIDATION.iterdir() if p.is_dir()) if VALIDATION.is_dir() else []:
        for branch_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
            math_path = branch_dir / "math.summary.json"
            writing_path = branch_dir / "writing.summary.json"
            if not math_path.is_file() and not writing_path.is_file():
                continue
            math_summary = read_json(math_path) if math_path.is_file() else {}
            writing_summary = read_json(writing_path) if writing_path.is_file() else {}
            base = math_summary or writing_summary
            rows.append({
                "group": group_dir.name, "branch": branch_dir.name,
                "math_n_items": math_summary.get("n_items", ""),
                "math_accuracy": math_summary.get("accuracy", ""),
                "math_n_correct": math_summary.get("n_correct", ""),
                "math_anomalies": sum((math_summary.get("anomaly_counts") or {}).values()),
                "math_seconds": math_summary.get("elapsed_seconds", ""),
                "writing_n_items": writing_summary.get("n_items", ""),
                "writing_tokens": writing_summary.get("total_target_tokens", ""),
                "writing_mean_loss_per_token": writing_summary.get("mean_loss_per_token", ""),
                "writing_mean_item_loss": writing_summary.get("mean_item_loss", ""),
                "writing_seconds": writing_summary.get("elapsed_seconds", ""),
                "model_sha256": base.get("model_sha256", ""),
                "manifest_sha256": base.get("manifest_sha256", ""),
            })
    rows.sort(key=lambda row: (row["group"], row["branch"]))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=VALIDATION_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    atomic_write_bytes(VALIDATION / "validation_results.csv",
                       buffer.getvalue().encode("utf-8"), overwrite=True)


def run(group: str, branch: str, gpu: int, part: str) -> None:
    seed, _ = parse_group(group)
    ctx = load_locked_group(group, branch)
    validation = load_validation_files(seed, ctx["manifest"])
    if part in ("math", "both"):
        evaluate_math(ctx, validation, gpu)
    if part in ("writing", "both"):
        evaluate_writing(ctx, validation, gpu)
    update_csv()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True,
                        help="s17_r30, s42_r30, s2026_r30, s17_r60, s42_r60, s2026_r60")
    parser.add_argument("--branch", required=True, choices=BRANCHES)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--part", choices=("math", "writing", "both"), default="both")
    args = parser.parse_args()
    try:
        run(args.group, args.branch, args.gpu, args.part)
    except Exception as error:  # noqa: BLE001
        log("e12-val", f"ERROR: {type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
