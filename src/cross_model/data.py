"""Unified Phase 2 training data (Dolly ordinary split, identical across models)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TASK1_DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"
ORD_RECORDS = TASK1_DATA / "ordinary_records_dolly.jsonl"
ORD_SPLIT = TASK1_DATA / "ordinary_split_dolly.json"


def _prompt_text(r: dict) -> str:
    return r["prompt"] + (f"\n\n{r['context']}" if r.get("context") else "")


def build_common_clients(max_length: int = 256, cache_path: Path | None = None) -> dict[str, Any]:
    """Return client -> records filtered to ids tokenizable by all three models.

    Deterministic; cache file records SHA256 of the source files and the common ids.
    """
    from transformers import AutoTokenizer
    from src.cross_model.models import MODELS, tokenize_pair_generic
    recs = {json.loads(l)["sample_id"]: json.loads(l)
            for l in ORD_RECORDS.read_text(encoding="utf-8").splitlines() if l.strip()}
    split = json.loads(ORD_SPLIT.read_text(encoding="utf-8"))
    clients_raw = split["clients"]
    valid_sets = {}
    for key, spec in MODELS.items():
        tok = AutoTokenizer.from_pretrained(spec["dir"], local_files_only=True)
        ok = set()
        for c, ids in clients_raw.items():
            for sid in ids:
                r = recs[sid]
                if tokenize_pair_generic(tok, _prompt_text(r), r["response"], max_length) is not None:
                    ok.add(sid)
        valid_sets[key] = ok
    common = set.intersection(*valid_sets.values())
    clients = {c: [recs[sid] for sid in ids if sid in common] for c, ids in sorted(clients_raw.items())}
    meta = {
        "source_records": str(ORD_RECORDS.relative_to(ROOT)),
        "source_split": str(ORD_SPLIT.relative_to(ROOT)),
        "source_sha256": {
            "records": hashlib.sha256(ORD_RECORDS.read_bytes()).hexdigest(),
            "split": hashlib.sha256(ORD_SPLIT.read_bytes()).hexdigest(),
        },
        "max_sequence_length": max_length,
        "valid_per_model": {k: len(v) for k, v in valid_sets.items()},
        "common_valid": len(common),
        "client_sizes": {c: len(v) for c, v in clients.items()},
        "clients": clients,
    }
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # do not store huge full records twice? store ids + structured records
        cache_path.write_text(json.dumps({
            "meta": {k: v for k, v in meta.items() if k != "clients"},
            "client_ids": {c: [r["sample_id"] for r in v] for c, v in clients.items()},
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta
