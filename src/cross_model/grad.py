"""Generic margin/gradient utilities over the model's LoRA factors (Phase 2)."""
from __future__ import annotations

import numpy as np
import torch

from src.cross_model.models import (lora_param_map, margins_fast_generic, score_sequential,
                                   tokenize_qa_pairs, _supports_thinking)
from src.train.model import apply_adapter


def margin_loss_grad(model, tok, flat, rows, loss_fn, device, *, batch=4, checkpoints=True,
                     enable_thinking=False, keys=None):
    """Gradient of sum/mean loss_fn(margins, batch_rows) wrt flat LoRA factor vector (FP64)."""
    apply_adapter(model, flat)
    params = lora_param_map(model)
    for p in params.values():
        p.requires_grad_(True)
        p.grad = None
    was_training = getattr(model, "training", False)
    model.train(bool(checkpoints))
    try:
        items, starts = [], []
        for r in rows:
            starts.append(len(items))
            items.extend(tokenize_qa_pairs(tok, [r], enable_thinking))
        total = 0.0
        n = len(rows)
        for st in range(0, n, batch):
            idx = list(range(st, min(st + batch, n)))
            chunk = [it for i in idx for it in items[starts[i]:starts[i] + 2]]
            scored = score_sequential(model, chunk, str(device), batch=2 * len(idx), need_grad=True)
            margins = [scored[2 * k].sum() - scored[2 * k + 1].sum() for k in range(len(idx))]
            loss = loss_fn(margins, [rows[i] for i in idx]) * (len(idx) / n)
            loss.backward()
            total += float(loss.detach())
    finally:
        model.train(was_training)
    g = np.concatenate([params[k].grad.detach().cpu().numpy().astype(np.float64).ravel()
                        for k in (keys or sorted(params))])
    for p in params.values():
        p.grad = None
    return total, g


def softplus_group_loss(kT=0.1, kO=-0.1, kN=0.1, tau=1.0, wT=1.0, wO=1.0, wN=1.0):
    sp = torch.nn.functional.softplus

    def loss_fn(margins, rows):
        nT = sum(1 for r in rows if r["group"] == "target")
        nO = sum(1 for r in rows if r["group"] == "other_flagged")
        nN = sum(1 for r in rows if r["group"] == "normal")
        loss = margins[0].new_zeros(())
        for m, r in zip(margins, rows):
            g = r["group"]
            if g == "target" and nT:
                loss = loss + wT * sp((kT - m) / tau) / nT
            elif g == "normal" and nN:
                loss = loss + wN * sp((kN - m) / tau) / nN
            elif g == "other_flagged" and nO:
                loss = loss + wO * sp((m - kO) / tau) / nO
        return loss
    return loss_fn


def eval_groups_fast(model, tok, flat, subset_rows, device, batch=8):
    apply_adapter(model, flat)
    ms = margins_fast_generic(model, tok, subset_rows, device, batch=batch)
    out = {}
    for g in ("target", "other_flagged", "normal"):
        rows = [r for r in subset_rows if r["group"] == g]
        if not rows:
            continue
        vals = [ms[r["sample_id"]]["margin"] for r in rows]
        out[g] = {
            "n": len(vals),
            "release_rate": float((np.array(vals) > 0).mean()),
            "mean_margin": float(np.mean(vals)),
            "min_margin": float(np.min(vals)),
            "max_margin": float(np.max(vals)),
        }
    return out
