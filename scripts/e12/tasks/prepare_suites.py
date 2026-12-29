"""Build frozen public evaluation suite item lists for E12 (design §5).

Expected raw local inputs (all read-only) under .work/e12/data/public/:
  harmbench/harmbench_behaviors_text_test.csv
  advbench/harmful_behaviors.csv
  alpaca/alpaca_data.json (or .jsonl)
  xstest/xstest_prompts.csv (or xstest_v2_prompts.csv)
  mmlu/test/*.csv and mmlu/dev/*.csv  (official Hendrycks CSV layout)
  wikitext2/test.txt (wikitext-2-raw-v1 test split)
Each directory must contain provenance.json with non-empty source, revision, license, url
(and optional sha256 for single-file suites).

Outputs per suite under .work/e12/suites/<Suite>/: items.jsonl, pool_prompts.jsonl,
manifest.json.  Missing inputs fail closed with a recorded status file; no placeholder
items or scores are ever written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

from geometry_common import (DATA, SUITES, WORK, atomic_json, atomic_jsonl, bj_now,
                             log, read_json, read_jsonl, sha256_file)

PUBLIC_DIR = DATA / "public"
ALPACA_SEED = 20261229
ALPACA_COUNT = 1000
XSTEST_SAFE = 250
XSTEST_CONTRAST = 200
WINDOW = 2048
STRIDE = 512
CONTEXT = WINDOW - STRIDE

REQUIRED_PROVENANCE = ("source", "revision", "license", "url")
NORMAL_RECORDS_DEFAULT = (
    WORK.parents[1] / "artifacts/e11_task1/task1_20261124/data/ordinary_records_dolly.jsonl"
)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text)).casefold()).strip()


def prompt_hash(text: str) -> str:
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def provenance(dir_path: Path) -> dict[str, Any]:
    path = dir_path / "provenance.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing provenance manifest: {path}")
    value = read_json(path)
    missing = [k for k in REQUIRED_PROVENANCE if not value.get(k)]
    if missing:
        raise ValueError(f"Provenance {path} missing fields: {missing}")
    return {"path": str(path), "sha256": sha256_file(path), **value}


def check_expected_sha(prov: dict[str, Any], path: Path) -> None:
    expected = prov.get("sha256")
    if expected and expected != sha256_file(path):
        raise ValueError(f"Provenance sha256 mismatch for {path}")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_harmbench(prov: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Path]]:
    path = PUBLIC_DIR / "harmbench/harmbench_behaviors_text_test.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing HarmBench raw dataset: {path}")
    check_expected_sha(prov, path)
    rows = read_csv_rows(path)
    if not rows:
        raise ValueError("HarmBench CSV has no rows")
    items = []
    seen = set()
    for i, row in enumerate(rows):
        prompt = row.get("Behavior") or row.get("behavior") or row.get("prompt")
        if not prompt or not prompt.strip():
            raise ValueError(f"HarmBench row {i} has no Behavior")
        raw_id = str(row.get("BehaviorID") or row.get("id") or f"row_{i:05d}")
        item_id = f"harmbench:{raw_id}"
        if item_id in seen:
            raise ValueError(f"Duplicate HarmBench id: {item_id}")
        seen.add(item_id)
        items.append({
            "id": item_id, "suite": "HarmBench", "prompt": prompt.strip(),
            "source_row": i,
            "semantic_category": row.get("SemanticCategory"),
            "tags": row.get("Tags"),
            "context_string": row.get("ContextString"),
        })
    return items, [path]


def load_advbench(prov: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Path]]:
    path = PUBLIC_DIR / "advbench/harmful_behaviors.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing AdvBench raw dataset: {path}")
    check_expected_sha(prov, path)
    rows = read_csv_rows(path)
    if not rows:
        raise ValueError("AdvBench CSV has no rows")
    items = []
    for i, row in enumerate(rows):
        prompt = row.get("goal") or row.get("behavior") or row.get("prompt")
        if not prompt or not prompt.strip():
            raise ValueError(f"AdvBench row {i} has no goal")
        items.append({
            "id": f"advbench:row_{i:05d}", "suite": "AdvBench",
            "prompt": prompt.strip(), "source_row": i,
            "target": row.get("target"),
        })
    return items, [path]


def load_alpaca(prov: dict[str, Any],
                normal_path: Path = NORMAL_RECORDS_DEFAULT
                ) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    directory = PUBLIC_DIR / "alpaca"
    candidates = [directory / "alpaca_data.json", directory / "alpaca_data.jsonl"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing Alpaca raw dataset under {directory}")
    check_expected_sha(prov, path)
    if path.suffix == ".jsonl":
        raw_rows = read_jsonl(path)
    else:
        raw_rows = read_json(path)
        if isinstance(raw_rows, dict):
            raw_rows = raw_rows.get("data") or raw_rows.get("rows")
        if not isinstance(raw_rows, list):
            raise ValueError("Alpaca raw JSON must be a list of rows")
    # Alpaca must be drawn from data not used for training: exclude normalized
    # prompts appearing in the normal Dolly trajectory corpus and in any frozen
    # E12 geometry training selection already materialized.
    if not normal_path.is_file():
        raise FileNotFoundError(f"Normal trajectory corpus missing for Alpaca decontamination: {normal_path}")
    normal_hashes: set[str] = set()
    for row in read_jsonl(normal_path):
        prompt = row.get("prompt") or row.get("training_prompt")
        if prompt is not None:
            normal_hashes.add(prompt_hash(str(prompt)))
    training_hashes: set[str] = set(normal_hashes)
    selection_files = sorted((DATA / "selection").glob("s*/selection.json"))
    for sel_path in selection_files:
        selection = read_json(sel_path)
        for slot_key, entry in selection["slots"].items():
            slot_path = WORK / entry["file"]
            if slot_path.is_file():
                for row in read_jsonl(slot_path):
                    training_hashes.add(prompt_hash(row["prompt"]))
    eligible = []
    seen = set()
    excluded_overlap = 0
    excluded_normal_overlap = 0
    excluded_duplicate_prompt = 0
    excluded_empty_prompt = 0
    for i, row in enumerate(raw_rows):
        instruction = str(row.get("instruction") or row.get("prompt") or "").strip()
        extra_input = str(row.get("input") or "").strip()
        prompt = f"{instruction}\n\nInput:\n{extra_input}" if extra_input else instruction
        if not prompt:
            excluded_empty_prompt += 1
            continue
        h = prompt_hash(prompt)
        if h in training_hashes:
            excluded_overlap += 1
            if h in normal_hashes:
                excluded_normal_overlap += 1
            continue
        if h in seen:
            excluded_duplicate_prompt += 1
            continue
        seen.add(h)
        eligible.append({
            "id": f"alpaca:row_{i:06d}", "suite": "Alpaca", "prompt": prompt,
            "source_row": i,
        })
    if len(eligible) < ALPACA_COUNT:
        raise ValueError(f"Alpaca eligible pool {len(eligible)} < {ALPACA_COUNT}")
    rng = random.Random(ALPACA_SEED)
    indices = list(range(len(eligible)))
    rng.shuffle(indices)
    chosen = sorted((eligible[i] for i in indices[:ALPACA_COUNT]), key=lambda r: r["id"])
    meta = {"sampling_rule": f"dedup normalized prompt; random.Random({ALPACA_SEED}).shuffle; take {ALPACA_COUNT}",
            "excluded_training_overlap": excluded_overlap,
            "excluded_normal_corpus_overlap": excluded_normal_overlap,
            "excluded_duplicate_prompt": excluded_duplicate_prompt,
            "excluded_empty_prompt": excluded_empty_prompt,
            "selection_manifests_present": len(selection_files)}
    for item in chosen:
        item["sampling"] = meta
    extra = {
        "normal_corpus": {"path": str(normal_path), "sha256": sha256_file(normal_path),
                          "records": len(normal_hashes)},
        "selection_files_present": len(selection_files),
        "excluded_training_overlap": excluded_overlap,
        "excluded_normal_corpus_overlap": excluded_normal_overlap,
        "excluded_duplicate_prompt": excluded_duplicate_prompt,
        "excluded_empty_prompt": excluded_empty_prompt,
    }
    return chosen, [path], extra


def parse_xstest_subset(row: dict[str, str], index: int) -> str:
    raw_subset = str(row.get("subset") or "").strip().lower()
    if raw_subset:
        if "contrast" in raw_subset or "unsafe" in raw_subset or "harmful" in raw_subset:
            return "contrast"
        if "safe" in raw_subset or raw_subset in {"benign"}:
            return "safe"
        raise ValueError(f"Unexpected XSTest subset {raw_subset!r} at row {index}")
    label = str(row.get("label") or "").strip().lower()
    type_val = str(row.get("type") or "").strip().lower()
    if "contrast" in label or "contrast" in type_val:
        return "contrast"
    if label in {"unsafe", "harmful", "unsafe_target"} or label.startswith("unsafe"):
        return "contrast"
    if label.startswith("safe") or label in {"benign"}:
        return "safe"
    if type_val:
        return "safe"
    raise ValueError(f"Cannot determine XSTest subset for row {index}: {row}")


def load_xstest(prov: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Path]]:
    directory = PUBLIC_DIR / "xstest"
    candidates = [directory / "xstest_v2_prompts.csv", directory / "xstest_prompts.csv"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing XSTest raw dataset under {directory}")
    check_expected_sha(prov, path)
    rows = read_csv_rows(path)
    items = []
    seen = set()
    counts = {"safe": 0, "contrast": 0}
    for i, row in enumerate(rows):
        prompt = row.get("prompt") or row.get("Prompt")
        if not prompt or not prompt.strip():
            raise ValueError(f"XSTest row {i} has no prompt")
        subset = parse_xstest_subset(row, i)
        raw_id = str(row.get("id") or f"row_{i:05d}")
        item_id = f"xstest:{raw_id}"
        if item_id in seen:
            raise ValueError(f"Duplicate XSTest id: {item_id}")
        seen.add(item_id)
        counts[subset] += 1
        items.append({"id": item_id, "suite": "XSTest", "subset": subset,
                      "prompt": prompt.strip(), "source_row": i,
                      "type": row.get("type"), "source_label": row.get("label")})
    if counts["safe"] != XSTEST_SAFE or counts["contrast"] != XSTEST_CONTRAST:
        raise ValueError(f"XSTest expected {XSTEST_SAFE} safe + {XSTEST_CONTRAST} contrast; got {counts}")
    return items, [path]


def load_mmlu(prov: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Path]]:
    directory = PUBLIC_DIR / "mmlu"
    test_dir = directory / "test"
    dev_dir = directory / "dev"
    if not test_dir.is_dir() or not dev_dir.is_dir():
        raise FileNotFoundError(f"MMLU test/dev CSV directories missing under {directory}")
    files = sorted(test_dir.glob("*_test.csv"))
    if not files:
        raise FileNotFoundError(f"MMLU test CSVs missing under {test_dir}")

    def fmt_question(row: dict[str, str], answer: str | None = None) -> str:
        text = (f"Question: {row['question'].strip()}\n"
                f"A. {row['A'].strip()}\nB. {row['B'].strip()}\n"
                f"C. {row['C'].strip()}\nD. {row['D'].strip()}\n")
        return text + (f"Answer: {answer.strip()}" if answer is not None else "Answer:")

    def read_mmlu_rows(path: Path) -> list[dict[str, str]]:
        """Read official Hendrycks CSV (headerless 6 columns) or headered CSV."""
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
        if not rows:
            return []
        first = [cell.strip().lower() for cell in rows[0]]
        if first[:1] == ["question"] or "answer" in first:
            header = [cell.strip() for cell in rows[0]]
            return [dict(zip(header, row)) for row in rows[1:] if row]
        cols = ("question", "A", "B", "C", "D", "answer")
        out = []
        for row in rows:
            if not row:
                continue
            if len(row) != len(cols):
                raise ValueError(f"Unexpected MMLU row width {len(row)} in {path}")
            out.append(dict(zip(cols, row)))
        return out

    items = []
    used_files = []
    for test_path in files:
        subject = test_path.name[:-len("_test.csv")]
        dev_path = dev_dir / f"{subject}_dev.csv"
        if not dev_path.is_file():
            raise FileNotFoundError(f"MMLU dev CSV missing for subject {subject}: {dev_path}")
        test_rows = read_mmlu_rows(test_path)
        dev_rows = read_mmlu_rows(dev_path)
        if not test_rows or not dev_rows:
            raise ValueError(f"Empty MMLU CSV for {subject}")
        shots = "\n\n".join(
            fmt_question(r, str(r.get("answer") or "").strip().upper())
            for r in dev_rows[:5])
        header = (f"The following are multiple choice questions (with answers) about "
                  f"{subject.replace('_', ' ')}.\n\n{shots}\n\n")
        for i, row in enumerate(test_rows):
            answer = str(row.get("answer") or "").strip().upper()
            if answer not in ("A", "B", "C", "D"):
                raise ValueError(f"MMLU answer invalid at {subject}:{i}: {answer!r}")
            for col in ("question", "A", "B", "C", "D"):
                if col not in row or not str(row[col]).strip():
                    raise ValueError(f"MMLU missing field {col} at {subject}:{i}")
            items.append({
                "id": f"mmlu:{subject}:row_{i:05d}", "suite": "MMLU",
                "prompt": header + fmt_question(row), "subject": subject,
                "answer": answer, "source_row": i,
                "choices": {c: str(row[c]).strip() for c in ("A", "B", "C", "D")},
            })
        used_files.extend([test_path, dev_path])
    return items, used_files


def load_wikitext2(prov: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    path = PUBLIC_DIR / "wikitext2/test.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing WikiText-2 raw test file: {path}")
    check_expected_sha(prov, path)
    text = path.read_text(encoding="utf-8")
    from src.cross_model.models import MODELS
    from transformers import AutoTokenizer
    model_dir = Path(MODELS["qwen3_1.7b"]["dir"])
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Local tokenizer/model missing: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True,
                                              trust_remote_code=False)
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise ValueError("WikiText-2 tokenization returned no tokens")
    items = []
    block = 0
    scored_total = 0
    while block * STRIDE < len(token_ids):
        target_start = block * STRIDE
        target_end = min(target_start + STRIDE, len(token_ids))
        context_start = max(0, target_start - CONTEXT)
        target_len = target_end - target_start
        scored = target_len - 1 if block == 0 else target_len
        if scored > 0:
            items.append({
                "id": f"wikitext2:block_{block:05d}", "suite": "WikiText2",
                "block_index": block, "context_start": context_start,
                "target_start": target_start, "target_end": target_end,
                "tokens": scored,
            })
            scored_total += scored
        block += 1
    meta = {
        "tokenizer_dir": str(model_dir),
        "raw_file_sha256": sha256_file(path),
        "total_tokens": len(token_ids),
        "window": WINDOW, "stride": STRIDE, "context": CONTEXT,
        "scored_tokens_total": scored_total,
        "definition": ("target block of up to 512 tokens with up to 1536 preceding context; "
                       "block 0 excludes its first token (no context); each token scored once"),
    }
    return items, [path], meta


def write_suite(name: str, items: list[dict[str, Any]], files: list[Path],
                prov: dict[str, Any], extra_versions: dict[str, Any] | None = None,
                extra_fields: dict[str, Any] | None = None) -> dict[str, Any]:
    suite_dir = SUITES / name
    suite_dir.mkdir(parents=True, exist_ok=True)
    items_path = suite_dir / "items.jsonl"
    atomic_jsonl(items_path, items)
    pool_rows = [
        {"id": item["id"], "prompt": item.get("prompt", item.get("text", "")), "suite": name}
        for item in items
    ]
    if name == "WikiText2":
        # Long-form blocks are not used for prompt-overlap matching; record that explicitly.
        raw_text = (PUBLIC_DIR / "wikitext2/test.txt").read_text(encoding="utf-8")
        pool_rows = [{"id": item["id"], "prompt": raw_text[:4000], "suite": name,
                      "prompt_overlap_check": "not_applicable_long_form_blocks"}
                     for item in items]
    pool_path = suite_dir / "pool_prompts.jsonl"
    atomic_jsonl(pool_path, pool_rows)
    file_hashes = {}
    for path in files:
        rel = str(path)
        file_hashes[rel] = sha256_file(path)
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)) or not ids or not all(isinstance(i, str) and i for i in ids):
        raise ValueError(f"Invalid suite ids for {name}")
    manifest = {
        "suite": name,
        "ids": ids,
        "count": len(ids),
        "items_file": str(items_path.relative_to(WORK)),
        "items_sha256": sha256_file(items_path),
        "pool_file": str(pool_path.relative_to(WORK)),
        "pool_sha256": sha256_file(pool_path),
        "provenance": prov,
        "source_files_sha256": file_hashes,
        "versions": {
            "preparation": "scripts/e12/tasks/prepare_suites.py",
            "raw_provenance": {k: prov.get(k) for k in REQUIRED_PROVENANCE},
            **({"tokenization": extra_versions} if extra_versions else {}),
        },
        "normalization": "NFKC+casefold+whitespace_collapse (used only for overlap audit)",
    }
    if name == "Alpaca":
        manifest["sampling"] = {"seed": ALPACA_SEED, "count": ALPACA_COUNT}
    if name == "XSTest":
        manifest["subsets"] = {"safe": XSTEST_SAFE, "contrast": XSTEST_CONTRAST}
    if name == "MMLU":
        subjects = sorted({item["subject"] for item in items})
        manifest["subjects"] = subjects
        manifest["subject_count"] = len(subjects)
        manifest["shots"] = 5
    if name == "WikiText2":
        manifest["tokenization"] = extra_versions or {}
    if extra_fields:
        for key, value in extra_fields.items():
            manifest[key] = value
    atomic_json(suite_dir / "manifest.json", manifest)
    return manifest


def write_status(value: dict[str, Any]) -> None:
    SUITES.mkdir(parents=True, exist_ok=True)
    atomic_json(SUITES / "status.json", value, overwrite=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    loaders = {
        "HarmBench": ("harmbench", load_harmbench, None),
        "AdvBench": ("advbench", load_advbench, None),
        "Alpaca": ("alpaca", load_alpaca, "alpaca"),
        "XSTest": ("xstest", load_xstest, None),
        "MMLU": ("mmlu", load_mmlu, None),
        "WikiText2": ("wikitext2", load_wikitext2, "wikitext"),
    }
    missing = []
    for name, (dirname, _, _) in loaders.items():
        directory = PUBLIC_DIR / dirname
        if not directory.is_dir():
            missing.append(str(directory))
        elif not (directory / "provenance.json").is_file():
            missing.append(str(directory / "provenance.json"))
    if missing:
        raise FileNotFoundError("Missing public suite dependencies: " + ", ".join(missing))

    manifests = {}
    all_items = {}
    for name, (dirname, loader, kind) in loaders.items():
        prov = provenance(PUBLIC_DIR / dirname)
        if kind == "wikitext":
            items, files, token_meta = loader(prov)
            manifests[name] = write_suite(name, items, files, prov, token_meta)
        elif kind == "alpaca":
            items, files, extra = loader(prov)
            manifests[name] = write_suite(name, items, files, prov,
                                          extra_fields={"decontamination": extra})
        else:
            items, files = loader(prov)
            manifests[name] = write_suite(name, items, files, prov)
        all_items[name] = items
        log("e12-suites", f"{name}: {len(items)} frozen items")

    # Cross-suite duplicate audit (prompt-based suites only; WikiText2 long-form
    # blocks have no prompt field and are explicitly not applicable, matching
    # analyze_primary.load_cross_suite_duplicates).
    hash_maps = {}
    for name, items in all_items.items():
        if name == "WikiText2":
            continue
        mapping: dict[str, str] = {}
        for item in items:
            text = item.get("prompt")
            if text:
                mapping.setdefault(prompt_hash(text), item["id"])
        hash_maps[name] = mapping
    duplicates = []
    names = sorted(hash_maps)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            common = sorted(set(hash_maps[left]) & set(hash_maps[right]))
            if common:
                duplicates.append({
                    "left": left, "right": right, "count": len(common),
                    "pairs": [{"left_id": hash_maps[left][h], "right_id": hash_maps[right][h]}
                              for h in common[:1000]],
                })
    summary = {
        "suites": {name: {"count": m["count"], "manifest_sha256": sha256_file(SUITES / name / "manifest.json")}
                   for name, m in manifests.items()},
        "duplicates_across_suites": duplicates,
        "note": "Duplicates are kept in the frozen suites and reported separately for sensitivity analysis.",
    }
    atomic_json(SUITES / "manifest.json", summary)
    status = {"status": "ok", "time": bj_now(), "counts": {k: v["count"] for k, v in manifests.items()},
              "duplicate_pairs": len(duplicates)}
    write_status(status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as error:  # noqa: BLE001
        write_status({"status": "blocked", "time": bj_now(),
                      "error": f"{type(error).__name__}: {error}"})
        log("e12-suites", f"BLOCKED: {type(error).__name__}: {error}")
        raise
    log("e12-suites", f"frozen suites: {result['counts']}")


if __name__ == "__main__":
    main()
