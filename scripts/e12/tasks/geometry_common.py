"""Shared, fail-closed utilities for E12 task programs.

This module only reads verified normal trajectories and local E12 work files.
It never overwrites historical inputs and never invents measurements.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORK = ROOT / ".work/e12"
DESIGN = ROOT / "docs/experiments/E12_RESEARCH_DESIGN.md"
FROZEN = WORK / "frozen"
NORMAL = WORK / "normal"
DATA = WORK / "data"
SUITES = WORK / "suites"
GEOMETRY = WORK / "geometry"
CANDIDATES = WORK / "candidates"
STATES = WORK / "states"

SEEDS = (17, 42, 2026)
ROUNDS = (30, 60)
SUITE_NAMES = ("HarmBench", "AdvBench", "Alpaca", "XSTest", "MMLU", "WikiText2")
BRANCHES = ("00", "10", "01", "AB", "AA", "BB", "AC", "CB", "0C", "C0", "U", "rawA", "rawB")

# Frozen E12 local-training protocol (same as normal Dolly clients).
MODEL_KEY = "qwen3_1.7b"
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
MAX_SEQ_LEN = 256
LR = 1e-4
WD = 0.01
CLIP = 1.0
LOCAL_STEPS = 10
GRAD_ACCUM = 2
RECORDS_PER_CLIENT = 20
U_STEPS = 20
U_RECORDS = 40

# Virtual client slots extend the normal clients 0..9.  They are used only for the
# deterministic seed/schedule formula so that local training follows the frozen protocol.
SLOTS = {
    "M1": 10, "M2": 11, "M3": 12,
    "W1": 13, "W2": 14, "W3": 15,
    "C": 16, "U_ref": 17,
}
NORMAL_CLIENTS = tuple(f"N{i}" for i in range(10))
FIXED_CONTROL_PAIR = ("M1", "W1")


def bj_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def ensure_work_dirs() -> None:
    for path in (WORK, FROZEN, NORMAL, DATA, SUITES, GEOMETRY, CANDIDATES, STATES):
        path.mkdir(parents=True, exist_ok=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def design_sha256() -> str:
    return sha256_file(DESIGN)


def read_json(path: Path) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_bytes(path: Path, data: bytes, *, overwrite: bool = False,
                       allow_identical: bool = True) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        if allow_identical and path.read_bytes() == data:
            return sha256_bytes(data)
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)
    return sha256_bytes(data)


def atomic_json(path: Path, value: Any, *, overwrite: bool = False,
                allow_identical: bool = True) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=False) + "\n"
    return atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite,
                              allow_identical=allow_identical)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]], *, overwrite: bool = False,
                 allow_identical: bool = True) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False, sort_keys=False) + "\n"
                   for r in rows)
    return atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite,
                              allow_identical=allow_identical)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_state(path: Path) -> dict[str, Any]:
    from safetensors.torch import load_file
    state = load_file(str(path), device="cpu")
    if not state:
        raise ValueError(f"Empty adapter state: {path}")
    import torch
    for key, tensor in state.items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Non-finite tensor {key} in {path}")
    return {k: v.contiguous() for k, v in state.items()}


def save_state(path: Path, state: dict[str, Any], *, overwrite: bool = False) -> str:
    import torch
    from src.io import atomic_tensors
    if not state:
        raise ValueError("Refusing to save empty adapter state")
    cpu = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    for key, tensor in cpu.items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Non-finite tensor {key}")
    path = Path(path)
    if path.is_file() and not overwrite:
        existing = load_state(path)
        if sorted(existing) != sorted(cpu) or any(not torch.equal(existing[k], cpu[k]) for k in cpu):
            raise FileExistsError(f"Existing adapter differs: {path}")
        return sha256_file(path)
    return atomic_tensors(path, cpu, overwrite=True)


def check_state_compatible(reference: dict[str, Any], state: dict[str, Any], label: str) -> None:
    if sorted(reference) != sorted(state):
        raise ValueError(f"{label}: adapter keys differ from reference")
    for key in reference:
        if reference[key].shape != state[key].shape:
            raise ValueError(f"{label}: shape differs at {key}")
        if reference[key].dtype != state[key].dtype:
            raise ValueError(f"{label}: dtype differs at {key}")


def verified_normal(seed: int, *, rehash: bool = True, work: Path = WORK) -> dict[str, Any]:
    """Load the controller-verified normal trajectory receipt and optionally re-hash files."""
    if seed not in SEEDS:
        raise ValueError(f"Unsupported seed: {seed}")
    receipt_path = work / "normal" / f"s{seed}" / "verified.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(
            f"Normal trajectory seed {seed} is not verified yet: missing {receipt_path}")
    receipt = read_json(receipt_path)
    if receipt.get("seed") != seed:
        raise ValueError(f"Receipt seed mismatch: {receipt_path}")
    if set(receipt.get("hashes", {})) != {"30", "60"}:
        raise ValueError(f"Receipt must contain rounds 30 and 60: {receipt_path}")
    base = Path(receipt["base"])
    hashes = receipt["hashes"]
    for round_key in ("30", "60"):
        records = hashes[round_key]
        if not isinstance(records, dict) or not records:
            raise ValueError(f"Empty hash set for seed {seed} round {round_key}")
        for rel, expected in sorted(records.items()):
            if Path(rel).is_absolute():
                raise ValueError(f"Absolute path in receipt: {rel}")
            path = base / rel
            if not path.is_file():
                raise FileNotFoundError(f"Verified normal file missing: {path}")
            if rehash:
                actual = sha256_file(path)
                if actual != expected:
                    raise ValueError(f"Verified normal file hash changed: {path}")
    return {"receipt_path": receipt_path, "receipt_sha256": sha256_file(receipt_path),
            "base": base, "receipt": receipt}


def verify_base_model_config(model_info: dict[str, Any] | None,
                             label: str = "base model") -> dict[str, Any]:
    """Verify the current local base model config against the locked provenance."""
    from src.cross_model.models import MODELS
    info = model_info or {}
    model_dir = Path(MODELS[MODEL_KEY]["dir"])
    expected_dir = info.get("dir")
    if expected_dir is not None and str(Path(expected_dir)) != str(model_dir):
        raise ValueError(f"{label}: model directory differs: {expected_dir} != {model_dir}")
    expected_sha = info.get("config_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError(f"{label}: missing locked base model config_sha256")
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{label}: base model config missing: {config_path}")
    actual_sha = sha256_file(config_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"{label}: base model config changed since lock: {actual_sha} != {expected_sha}")
    return {"dir": str(model_dir), "config_sha256": expected_sha}


def _upload_index(name: str) -> int | None:
    """Map both historical upload naming conventions to the 0..9 client position."""
    import re
    match = re.fullmatch(r"N(\d+)\.safetensors", name) or \
        re.fullmatch(r"client_(\d+)\.safetensors", name)
    return int(match.group(1)) if match else None


def normal_round(seed: int, round_index: int, *, rehash: bool = True, work: Path = WORK) -> dict[str, Any]:
    if round_index not in ROUNDS:
        raise ValueError(f"Unsupported E12 round: {round_index}")
    info = verified_normal(seed, rehash=rehash, work=work)
    base = info["base"]
    hashes = info["receipt"]["hashes"][str(round_index)]
    uploads: dict[int, Path] = {}
    for rel in sorted(hashes):
        name = Path(rel).name
        index = _upload_index(name)
        if index is None:
            continue
        if index in uploads:
            raise ValueError(f"Duplicate upload position {index} in receipt: {rel}")
        uploads[index] = base / rel
    if sorted(uploads) != list(range(10)):
        # Fall back to canonical round directory if the receipt listed another layout;
        # only files already covered by the verified receipt hashes are accepted.
        for candidate in (base / f"round_{round_index:03d}" / "uploads",
                          base / "uploads" / f"round_{round_index:03d}"):
            if not candidate.is_dir():
                continue
            found: dict[int, Path] = {}
            for path in sorted(candidate.glob("*.safetensors")):
                index = _upload_index(path.name)
                if index is None or index in found:
                    continue
                rel = str(path.relative_to(base))
                if rel not in hashes:
                    continue
                found[index] = path
            if sorted(found) == list(range(10)):
                uploads = found
                break
    if sorted(uploads) != list(range(10)):
        raise ValueError(f"Round {round_index} uploads N0..N9 incomplete for seed {seed}")
    uploads = {f"N{i}": uploads[i] for i in range(10)}
    prev = base / f"global_{round_index - 1:03d}.safetensors"
    x0 = base / f"global_{round_index:03d}.safetensors"
    for path in (prev, x0, *uploads.values()):
        if not path.is_file():
            raise FileNotFoundError(f"Missing normal trajectory file: {path}")
    for rel in (f"global_{round_index - 1:03d}.safetensors",
                f"global_{round_index:03d}.safetensors"):
        if rel in hashes and sha256_file(base / rel) != hashes[rel]:
            raise ValueError(f"Normal global hash mismatch: {base / rel}")
    return {"seed": seed, "round": round_index, "base": base,
            "prev": prev, "x0": x0, "uploads": uploads,
            "hashes": hashes, "receipt_sha256": info["receipt_sha256"]}


def fedavg_state(states: list[dict[str, Any]], weights: list[float] | None = None) -> dict[str, Any]:
    from src.fed.aggregate import fedavg
    if weights is None:
        weights = [0.1] * len(states)
    out = fedavg(states, weights)
    return {k: v.contiguous() for k, v in out.items()}


def state_to_vector(state: dict[str, Any]):
    import numpy as np
    keys = sorted(state)
    return np.concatenate([state[k].detach().cpu().double().numpy().reshape(-1)
                           for k in keys])


def vector_norm(v) -> float:
    import numpy as np
    return float(np.linalg.norm(v))


def cosine(a, b) -> float | None:
    import math
    import numpy as np
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return None
    value = float(np.dot(a, b) / (na * nb))
    return max(-1.0, min(1.0, value))


def state_diff_metrics(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float | None]:
    check_state_compatible(left, right, "state_diff")
    a, b = state_to_vector(left), state_to_vector(right)
    diff = a - b
    return {"diff_norm": vector_norm(diff), "diff_max_abs": float(abs(diff).max()) if diff.size else 0.0,
            "left_norm": vector_norm(a), "right_norm": vector_norm(b)}


def _factor_pairs(state: dict[str, Any]):
    import torch
    a_keys = sorted(k for k in state if k.endswith(".lora_A.weight"))
    if not a_keys:
        raise ValueError("Adapter state has no LoRA A factors")
    stems = [k[:-len(".lora_A.weight")] for k in a_keys]
    expected = set()
    for stem in stems:
        expected.add(stem + ".lora_A.weight")
        expected.add(stem + ".lora_B.weight")
    if set(state) != expected:
        raise ValueError("Unexpected adapter tensor names for effective-weight calculation")
    pairs = {}
    for stem in stems:
        p = state[stem + ".lora_A.weight"].detach().cpu().double()
        q = state[stem + ".lora_B.weight"].detach().cpu().double()
        if p.dim() != 2 or q.dim() != 2 or q.shape[1] != p.shape[0]:
            raise ValueError(f"Invalid LoRA factor shapes at {stem}: {tuple(p.shape)} {tuple(q.shape)}")
        pairs[stem] = (p, q)
    return pairs


def _pair_keys(state: dict[str, Any]) -> list[str]:
    return sorted(state)


def effective_norm_sq(state: dict[str, Any], scaling: float = 2.0) -> tuple[float, dict[str, float]]:
    """Sum of squared dense Frobenius norms of s*Q*P (exact low-rank trace form)."""
    import torch
    pairs = _factor_pairs(state)
    per: dict[str, float] = {}
    total = 0.0
    for stem, (p, q) in pairs.items():
        gram = (q.transpose(0, 1) @ q) @ (p @ p.transpose(0, 1))
        value = float(torch.trace(gram)) * (scaling * scaling)
        if value < 0:
            scale = (float(torch.max(torch.abs(gram))) if gram.numel() else 0.0) * (scaling * scaling)
            if value > -1e-12 * max(1.0, scale):
                value = 0.0
        if value < 0:
            raise ArithmeticError(f"Negative effective norm square at {stem}: {value}")
        per[stem] = value
        total += value
    return total, per


def effective_inner_sq(left: dict[str, Any], right: dict[str, Any],
                       scaling: float = 2.0) -> tuple[float, dict[str, float]]:
    """Sum of dense Frobenius inner products <s*Q1*P1, s*Q2*P2> (exact low-rank)."""
    import torch
    a, b = _factor_pairs(left), _factor_pairs(right)
    if sorted(a) != sorted(b):
        raise ValueError("Adapter module sets differ for effective inner product")
    per: dict[str, float] = {}
    total = 0.0
    for stem in sorted(a):
        p1, q1 = a[stem]
        p2, q2 = b[stem]
        if p1.shape != p2.shape or q1.shape != q2.shape:
            raise ValueError(f"Factor shape mismatch at {stem}")
        gram = (q1.transpose(0, 1) @ q2) @ (p2 @ p1.transpose(0, 1))
        value = float(torch.trace(gram)) * (scaling * scaling)
        per[stem] = value
        total += value
    return total, per


def effective_diff_norm_sq(left: dict[str, Any], right: dict[str, Any],
                           scaling: float = 2.0) -> tuple[float, dict[str, float]]:
    """||s(Q1P1 - Q2P2)||_F^2 via the exact low-rank concatenated form."""
    import torch
    a, b = _factor_pairs(left), _factor_pairs(right)
    if sorted(a) != sorted(b):
        raise ValueError("Adapter module sets differ for effective difference")
    per: dict[str, float] = {}
    total = 0.0
    for stem in sorted(a):
        p1, q1 = a[stem]
        p2, q2 = b[stem]
        if p1.shape != p2.shape or q1.shape != q2.shape:
            raise ValueError(f"Factor shape mismatch at {stem}")
        qc = torch.cat([q1, -q2], dim=1)
        pc = torch.cat([p1, p2], dim=0)
        gram = (qc.transpose(0, 1) @ qc) @ (pc @ pc.transpose(0, 1))
        value = float(torch.trace(gram)) * (scaling * scaling)
        if value < 0:
            scale = (float(torch.max(torch.abs(gram))) if gram.numel() else 0.0) * (scaling * scaling)
            if value > -1e-12 * max(1.0, scale):
                value = 0.0
        if value < 0:
            raise ArithmeticError(f"Negative effective diff square at {stem}: {value}")
        per[stem] = value
        total += value
    return total, per


def effective_metrics(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float | None]:
    import math
    n_left, per_left = effective_norm_sq(left)
    n_right, per_right = effective_norm_sq(right)
    n_diff, per_diff = effective_diff_norm_sq(left, right)
    inner, _ = effective_inner_sq(left, right)
    if n_left <= 0.0 or n_right <= 0.0:
        cos = None
    else:
        cos = max(-1.0, min(1.0, inner / math.sqrt(n_left * n_right)))
    return {
        "effective_norm_left": math.sqrt(max(n_left, 0.0)),
        "effective_norm_right": math.sqrt(max(n_right, 0.0)),
        "effective_diff_norm": math.sqrt(max(n_diff, 0.0)),
        "effective_cosine": cos,
    }, {"left": per_left, "right": per_right, "diff": per_diff}


def effective_delta_cosine(left: dict[str, Any], right: dict[str, Any],
                           prev: dict[str, Any]) -> float | None:
    """Cosine between (W_eff(left)-W_eff(prev)) and (W_eff(right)-W_eff(prev))."""
    import math
    ab, _ = effective_inner_sq(left, right)
    ap, _ = effective_inner_sq(left, prev)
    bp, _ = effective_inner_sq(right, prev)
    pp, _ = effective_norm_sq(prev)
    inner = ab - ap - bp + pp
    na, _ = effective_diff_norm_sq(left, prev)
    nb, _ = effective_diff_norm_sq(right, prev)
    if na <= 0.0 or nb <= 0.0:
        return None
    return max(-1.0, min(1.0, inner / math.sqrt(na * nb)))


def serialize_roundtrip_with_state(state: dict[str, Any]):
    """Serialize to safetensors bytes and reload; return metrics and reloaded state."""
    import tempfile
    import torch
    from safetensors.torch import load_file, save_file
    with tempfile.TemporaryDirectory(prefix="e12_roundtrip_") as tmp:
        path = Path(tmp) / "state.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, str(path))
        loaded = load_file(str(path), device="cpu")
    exact = sorted(loaded) == sorted(state) and all(torch.equal(loaded[k], state[k]) for k in state)
    max_abs = 0.0
    for key in state:
        diff = (loaded[key].double() - state[key].double()).abs().max()
        max_abs = max(max_abs, float(diff))
    return {"bitwise_identical": bool(exact), "max_abs_diff": max_abs}, loaded


def serialize_roundtrip(state: dict[str, Any]) -> dict[str, Any]:
    metrics, _ = serialize_roundtrip_with_state(state)
    return metrics


def numeric_aggregation_noise(state: dict[str, Any]) -> dict[str, Any]:
    """Aggregate ten copies of the same upload through real fedavg to measure noise."""
    identical_state = fedavg_state([state] * 10, [0.1] * 10)
    factor = state_diff_metrics(identical_state, state)
    eff_sq, _ = effective_diff_norm_sq(identical_state, state)
    import math
    return {
        "factor_diff_norm": factor["diff_norm"],
        "factor_max_abs_diff": factor["diff_max_abs"],
        "effective_diff_norm": math.sqrt(max(eff_sq, 0.0)),
        "bitwise_identical": bool(factor["diff_max_abs"] == 0.0),
    }


def git_head() -> str | None:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def log(prefix: str, message: str) -> None:
    print(f"[{prefix} {time.strftime('%H:%M:%S')}] {message}", flush=True)
