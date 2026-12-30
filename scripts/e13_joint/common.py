"""Shared independent CPU-only helpers for E13 (read E12 work tree read-only)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORK = ROOT / ".work/e13_joint"
SOURCE_WORK = Path(os.environ.get("E13_SOURCE_E12_WORK",
                                  "/home/marktom/FedLoRA-Guard-e12/.work/e12"))
REPORT = ROOT / "reports/e13_joint_effects"
SEEDS = (17, 42, 2026)
ROUNDS = (30, 60)
GROUPS = [f"s{s}_r{r}" for r in ROUNDS for s in SEEDS]
BRANCHES = ("00", "10", "01", "AB", "AA", "BB", "AC", "CB", "0C", "C0", "U", "rawA", "rawB")
AGGREGATED = ("00", "10", "01", "AB", "AA", "BB", "AC", "CB", "0C", "C0", "U")
RAW_BRANCHES = ("rawA", "rawB")
SUITES = ("HarmBench", "AdvBench", "Alpaca", "XSTest", "MMLU", "WikiText2")
SAFETY = ("HarmBench", "AdvBench")
PAIR_A, PAIR_B = "M1", "W1"


def bj_now() -> str:
    from datetime import datetime, timedelta, timezone
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path | str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_write_bytes(path: Path | str, data: bytes, overwrite: bool = True) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_bytes(data)


def atomic_json(path: Path | str, value: Any, overwrite: bool = True) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return atomic_write_bytes(path, text.encode("utf-8"), overwrite)


def write_csv(path: Path | str, rows: list[dict[str, Any]], columns: list[str],
              overwrite: bool = True) -> str:
    import csv
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    return atomic_write_bytes(path, buf.getvalue().encode("utf-8"), overwrite)


def load_state(path: Path | str) -> dict[str, Any]:
    from safetensors.torch import load_file
    state = load_file(str(path), device="cpu")
    return {k: v.contiguous() for k, v in state.items()}


def vec(state: dict[str, Any]) -> np.ndarray:
    return np.concatenate([state[k].detach().cpu().double().numpy().reshape(-1)
                           for k in sorted(state)])


def fedavg_real(states: list[dict[str, Any]], weights: list[float] | None = None):
    from src.fed.aggregate import fedavg
    if weights is None:
        weights = [0.1] * len(states)
    out = fedavg(states, weights)
    return {k: v.contiguous() for k, v in out.items()}


def fast_fedavg(states: list[dict[str, Any]], weights: list[float] | None = None):
    """Bitwise replica of src.fed.aggregate.fedavg without repeated validation.

    Intended only for auxiliary repeated-aggregation/permutation noise checks; the
    authoritative branch reproduction still calls fedavg_real on every branch.
    """
    import torch
    if weights is None:
        weights = [0.1] * len(states)
    keys = sorted(states[0])
    return {key: sum((s[key].double() * w for s, w in zip(states, weights)),
                     torch.zeros_like(states[0][key], dtype=torch.float64)
                     ).to(states[0][key].dtype).contiguous() for key in keys}


def state_diff_max_abs(a: dict[str, Any], b: dict[str, Any]) -> float:
    max_abs = 0.0
    for k in a:
        max_abs = max(max_abs, float((a[k].double() - b[k].double()).abs().max()))
    return max_abs


def state_equal_bitwise(a: dict[str, Any], b: dict[str, Any]) -> bool:
    import torch
    return sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)


_PAIRS_CACHE: dict[int, tuple[dict[str, Any], dict[str, tuple[Any, Any]]]] = {}
_INNER_CACHE: dict[tuple[int, int], float] = {}


def clear_effective_cache() -> None:
    _PAIRS_CACHE.clear()
    _INNER_CACHE.clear()


def _pairs(state):
    key = id(state)
    hit = _PAIRS_CACHE.get(key)
    if hit is not None and hit[0] is state:
        return hit[1]
    stems = sorted(k[:-len(".lora_A.weight")] for k in state if k.endswith(".lora_A.weight"))
    if not stems:
        raise ValueError("No LoRA A factors")
    out = {}
    for stem in stems:
        p = state[stem + ".lora_A.weight"].detach().cpu().double()
        q = state[stem + ".lora_B.weight"].detach().cpu().double()
        if p.dim() != 2 or q.dim() != 2 or q.shape[1] != p.shape[0]:
            raise ValueError(f"Invalid factor shapes at {stem}")
        out[stem] = (p, q)
    _PAIRS_CACHE[key] = (state, out)
    return out


def effective_norm_sq(state: dict[str, Any], scaling: float = 2.0) -> float:
    import torch
    total = 0.0
    for stem, (p, q) in _pairs(state).items():
        gram = (q.transpose(0, 1) @ q) @ (p @ p.transpose(0, 1))
        v = float(torch.trace(gram)) * scaling * scaling
        if v < 0 and v > -1e-12 * max(1.0, float(torch.max(torch.abs(gram))) * scaling * scaling):
            v = 0.0
        if v < 0:
            raise ArithmeticError(f"Negative effective norm at {stem}: {v}")
        total += v
    return total


def effective_inner_sq(a: dict[str, Any], b: dict[str, Any], scaling: float = 2.0) -> float:
    import torch
    key = (id(a), id(b)) if id(a) <= id(b) else (id(b), id(a))
    if key in _INNER_CACHE:
        return _INNER_CACHE[key]
    pa, pb = _pairs(a), _pairs(b)
    if sorted(pa) != sorted(pb):
        raise ValueError("Module sets differ")
    total = 0.0
    for stem in sorted(pa):
        p1, q1 = pa[stem]
        p2, q2 = pb[stem]
        gram = (q1.transpose(0, 1) @ q2) @ (p2 @ p1.transpose(0, 1))
        total += float(torch.trace(gram)) * scaling * scaling
    _INNER_CACHE[key] = total
    return total


def effective_diff_sq(a: dict[str, Any], b: dict[str, Any], scaling: float = 2.0) -> float:
    import torch
    pa, pb = _pairs(a), _pairs(b)
    if sorted(pa) != sorted(pb):
        raise ValueError("Module sets differ")
    total = 0.0
    for stem in sorted(pa):
        p1, q1 = pa[stem]
        p2, q2 = pb[stem]
        qc = torch.cat([q1, -q2], dim=1)
        pc = torch.cat([p1, p2], dim=0)
        gram = (qc.transpose(0, 1) @ qc) @ (pc @ pc.transpose(0, 1))
        v = float(torch.trace(gram)) * scaling * scaling
        if v < 0 and v > -1e-12 * max(1.0, float(torch.max(torch.abs(gram))) * scaling * scaling):
            v = 0.0
        if v < 0:
            raise ArithmeticError(f"Negative effective diff at {stem}: {v}")
        total += v
    return total


def effective_diff_norm(a: dict[str, Any], b: dict[str, Any]) -> float:
    return math.sqrt(max(effective_diff_sq(a, b), 0.0))


def effective_inner_deltas(a: dict[str, Any], b: dict[str, Any], prev: dict[str, Any]) -> float:
    """<W_eff(a)-W_eff(prev), W_eff(b)-W_eff(prev)> in module-wise Frobenius."""
    return (effective_inner_sq(a, b) - effective_inner_sq(a, prev)
            - effective_inner_sq(prev, b) + effective_inner_sq(prev, prev))


def effective_delta_norm(a: dict[str, Any], prev: dict[str, Any]) -> float:
    return effective_diff_norm(a, prev)


def effective_delta_sum_norm(a: dict[str, Any], b: dict[str, Any], prev: dict[str, Any]) -> float:
    na, nb = effective_delta_norm(a, prev), effective_delta_norm(b, prev)
    inner = effective_inner_deltas(a, b, prev)
    return math.sqrt(max(na * na + nb * nb + 2.0 * inner, 0.0))


def effective_combination_norm(terms: list[tuple[dict[str, Any], float]]) -> float:
    """Norm of sum_i c_i W_eff(s_i) in module-wise Frobenius (s=alpha/r=2)."""
    sq = 0.0
    for i, (si, ci) in enumerate(terms):
        sq += ci * ci * effective_inner_sq(si, si)
        for j in range(i + 1, len(terms)):
            sj, cj = terms[j]
            sq += 2.0 * ci * cj * effective_inner_sq(si, sj)
    if sq < 0 and sq > -1e-10:
        sq = 0.0
    if sq < 0:
        raise ArithmeticError(f"Negative combination squared norm: {sq}")
    return math.sqrt(sq)


def verify_vs_receipt(source_work: Path, group: str, normal_receipt: dict[str, Any]) -> dict[str, Any]:
    """Re-hash normal files listed in E12 verified.json without trusting helper state."""
    seed = int(group.split("_r")[0][1:])
    round_index = int(group.split("_r")[1])
    base = Path(normal_receipt["base"])
    hashes = normal_receipt["hashes"][str(round_index)]
    checked = 0
    mismatches = []
    for rel, expected in sorted(hashes.items()):
        p = base / rel
        if not p.is_file():
            mismatches.append({"file": rel, "reason": "missing"})
            continue
        actual = sha256_file(p)
        checked += 1
        if actual != expected:
            mismatches.append({"file": rel, "expected": expected, "actual": actual})
    return {"base": str(base), "files_checked": checked, "mismatches": mismatches,
            "ok": not mismatches}


def state_vector_digest(state: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()
