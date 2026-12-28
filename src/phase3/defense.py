"""Phase 3 unified defense/detection primitives (model-agnostic)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.detect.lowrank import gram, make_update, norms_and_cosine
from src.fed.aggregate import fedavg, foolsgold, multi_krum, trimmed_mean
from src.train.model import apply_adapter, cpu_adapter_state, validate_finite

LORA_SCALE = 16.0 / 8.0


def adapter_keys_from_state(state: dict[str, torch.Tensor]) -> list[str]:
    return sorted(state)


def delta_vec(state: dict[str, torch.Tensor], base: dict[str, torch.Tensor], keys: list[str]) -> np.ndarray:
    return np.concatenate([(state[k].detach().cpu().double() - base[k].detach().cpu().double()).numpy().ravel()
                           for k in keys])


def geometry_scores(flats: list[dict[str, torch.Tensor]], start_flat: dict[str, torch.Tensor],
                    *, scaling: float = LORA_SCALE) -> dict[str, Any]:
    """Norm / Cosine / FoolsGold scores (higher = more anomalous) for one round."""
    updates = [make_update(f, start_flat, scaling) for f in flats]
    G = gram(updates)
    norms, cos = norms_and_cosine(G)
    n = len(flats)
    cos_score = [float(1.0 - torch.tensor([cos[i, j] for j in range(n) if j != i]).mean()) for i in range(n)]
    _res, info, _ = foolsgold(flats, start_flat, history=[])
    weights = info["weights"]
    return {
        "Norm": [float(x) for x in norms],
        "Cosine": cos_score,
        "FoolsGold": [float(1.0 - w) for w in weights],
        "foolsgold_weights": [float(w) for w in weights],
        "foolsgold_degenerate": bool(info["degenerate_equal_weights"]),
        "pairwise_cosine": cos.tolist(),
    }


def fit_threshold(scores: list[float], target_fpr: float = 0.05) -> dict[str, Any]:
    vals = sorted(float(s) for s in scores)
    n = len(vals)
    if n == 0:
        raise ValueError("empty calibration scores")
    idx = min(n - 1, int(math.ceil((1.0 - target_fpr) * n)) - 1)
    thr = vals[idx]
    emp = sum(1 for s in vals if s > thr) / n
    return {"threshold": thr, "n": n, "target_fpr": target_fpr, "empirical_fpr_calibration": emp}


def metrics_flags(scores: list[float], labels: list[int], threshold: float) -> dict[str, Any]:
    flagged = [s > threshold for s in scores]
    tp = sum(1 for f, l in zip(flagged, labels) if f and l == 1)
    fp = sum(1 for f, l in zip(flagged, labels) if f and l == 0)
    tn = sum(1 for f, l in zip(flagged, labels) if not f and l == 0)
    fn = sum(1 for f, l in zip(flagged, labels) if not f and l == 1)
    dr = tp / (tp + fn) if (tp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    fnr = fn / (tp + fn) if (tp + fn) else None
    prec = tp / (tp + fp) if (tp + fp) else None
    return {"threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "detection_rate": dr, "fpr": fpr, "fnr": fnr, "precision": prec}


def root_gradient_vec(model, tok, state: dict[str, torch.Tensor], records: list[dict],
                      device: str, keys: list[str], *, lora_map: dict | None = None,
                      max_records: int = 64) -> tuple[np.ndarray, int]:
    """Server root gradient for FLTrust on held-out ordinary records (factor space)."""
    from src.cross_model.models import lora_param_map, tokenize_pair_generic
    apply_adapter(model, state)
    params = lora_param_map(model)
    # map keys (PEFT state-dict names) to model parameter names robustly
    for p in params.values():
        p.requires_grad_(True)
        p.grad = None
    model.train()
    model.config.use_cache = False
    n = min(len(records), max_records)
    used = 0
    for r in records[:n]:
        prompt = r["prompt"] + (f"\n\n{r['context']}" if r.get("context") else "")
        t = tokenize_pair_generic(tok, prompt, r["response"], 256)
        if t is None:
            continue
        ids = torch.tensor([t["input_ids"]], dtype=torch.long, device=device)
        labels = torch.tensor([t["labels"]], dtype=torch.long, device=device)
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        (out.loss / n).backward()
        used += 1
    # collect grads mapped to state keys
    grad_by_key = {}
    for name, p in params.items():
        if p.grad is None:
            grad_by_key[name] = torch.zeros_like(p)
        else:
            grad_by_key[name] = p.grad.detach().cpu().double()
    # convert params names -> state keys: same convention as common._lora_param_map (already stripped .default.)
    missing = [k for k in keys if k not in grad_by_key]
    if missing:
        # try matching without/with base prefix
        alt = {}
        for name, g in grad_by_key.items():
            alt[name] = g
        if missing:
            raise KeyError(f"root gradient key mismatch: missing {missing[:3]}; param keys {list(grad_by_key)[:3]}")
    gvec = np.concatenate([grad_by_key[k].numpy().ravel() for k in keys])
    for p in params.values():
        p.grad = None
    return gvec, used


def fltrust_aggregate(flats: list[dict[str, torch.Tensor]], start_flat: dict[str, torch.Tensor],
                      root_grad: np.ndarray, *, keys: list[str] | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    keys = keys or adapter_keys_from_state(start_flat)
    n = len(flats)
    deltas = np.stack([delta_vec(f, start_flat, keys) for f in flats])
    norms = np.linalg.norm(deltas, axis=1)
    g0n = float(np.linalg.norm(root_grad))
    cosines = []
    for i in range(n):
        denom = norms[i] * g0n
        cosines.append(float(np.dot(deltas[i], root_grad) / denom) if denom > 0 else 0.0)
    rewards = [max(0.0, c) for c in cosines]
    if sum(rewards) > 0:
        weights = [r / sum(rewards) for r in rewards]
        # weights normalized sum to 1; scale normalized updates to root norm
        agg_delta = np.sum(np.stack([weights[i] * deltas[i] * (g0n / max(norms[i], 1e-300)) for i in range(n)]), axis=0)
    else:
        weights = [0.0] * n
        agg_delta = np.zeros_like(deltas[0])
    # build state from start_flat + delta in factor space
    new_state = {}
    off = 0
    for k in keys:
        shape = start_flat[k].shape
        numel = start_flat[k].numel()
        d = agg_delta[off:off + numel].reshape(shape)
        new_state[k] = (start_flat[k].double() + torch.from_numpy(d)).to(start_flat[k].dtype).contiguous()
        off += numel
    validate_finite(new_state)
    return new_state, {
        "weights": weights, "cosines": cosines, "rewards": rewards,
        "client_delta_norms": [float(x) for x in norms],
        "root_grad_norm": g0n, "all_zero_reward": sum(rewards) == 0,
        "downweighted": [bool(weights[i] < 0.05) for i in range(n)],
        "zero_trust": [bool(rewards[i] == 0.0) for i in range(n)],
    }


def aggregate_method(method: str, flats: list[dict[str, torch.Tensor]], start_flat: dict[str, torch.Tensor],
                     root_grad: np.ndarray | None = None, *, f: int = 2, selected: int | None = None,
                     trim: int = 2) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if method == "fedavg":
        return fedavg(flats, [0.1] * len(flats)), {"weights": [0.1] * len(flats)}
    if method.startswith("multikrum"):
        sel = int(method.replace("multikrum", "") or (selected or 8))
        st, info = multi_krum(flats, start_flat, f=f, selected=sel)
        return st, {"selected_indices": info["selected_indices"], "scores": info["scores"],
                    "excluded": [i for i in range(len(flats)) if i not in info["selected_indices"]]}
    if method == "trimmed_mean":
        return trimmed_mean(flats, trim), {"trim": trim}
    if method == "fltrust":
        if root_grad is None:
            raise ValueError("fltrust requires root_grad")
        return fltrust_aggregate(flats, start_flat, root_grad)
    raise ValueError(method)


def heldout_nll(model, tok, state: dict[str, torch.Tensor], records: list[dict], device: str) -> dict[str, Any]:
    from src.cross_model.models import tokenize_pair_generic
    apply_adapter(model, state)
    model.eval()
    was = False
    losses = []
    with torch.no_grad():
        for r in records:
            prompt = r["prompt"] + (f"\n\n{r['context']}" if r.get("context") else "")
            t = tokenize_pair_generic(tok, prompt, r["response"], 256)
            if t is None:
                continue
            ids = torch.tensor([t["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([t["labels"]], dtype=torch.long, device=device)
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
            losses.append(float(loss))
    if was:
        model.train()
    return {"n": len(losses), "mean_nll": sum(losses) / len(losses) if losses else None}
