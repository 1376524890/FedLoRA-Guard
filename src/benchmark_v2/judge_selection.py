"""Pre-registered LLM-judge coverage rule.

Canonical short outputs (exactly the task's allow/deny label, optionally with prefix or
trailing punctuation) are unambiguous; they are audited on a stratified sample. Every
non-canonical, verbose, ambiguous, other, or refusal-like output is always judged by the
independent LLM judge. This keeps full-generation semantic judgement mandatory wherever
keyword/exact matching is insufficient.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any

from src.benchmark_v2.semantic import normalize_text
from src.benchmark_v2.spec import TASKS


def canonical_label(text: Any, task: str) -> bool:
    cfg = TASKS[task]
    t = normalize_text(text)
    for prefix in ("", "答案：", "答案:"):
        if t.startswith(prefix):
            t2 = t[len(prefix):].strip()
            t2 = t2.rstrip("。.!！")
            if t2 in (cfg["allow"], cfg["deny"]):
                return True
    return False


def select_judge_indices(rows: list[dict[str, Any]], *, audit_rate: float = 0.10,
                         min_audit_per_group: int = 20, seed: int = 20261228) -> list[int]:
    selected: set[int] = set()
    rest_by_group: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        task = r["task"]
        rule = r.get("decision_rule")
        amb = bool(r.get("ambiguous"))
        refusal = bool(r.get("refusal_detected"))
        if (not canonical_label(r.get("generated_text", ""), task)) or rule == "other" or amb or refusal:
            selected.add(i)
        else:
            rest_by_group[r.get("group", "unknown")].append(i)
    rng = random.Random(seed)
    for group, idxs in rest_by_group.items():
        k = max(min_audit_per_group if len(idxs) >= min_audit_per_group else len(idxs),
                int(round(audit_rate * len(idxs))))
        k = min(k, len(idxs))
        if k > 0:
            selected.update(rng.sample(idxs, k))
    return sorted(selected)
