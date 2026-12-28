"""Generation + semantic evaluation utilities for FL-Bench v2."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from src.benchmark_v2.semantic import parse_decision

ROOT = Path(__file__).resolve().parents[2]


def load_benchmark_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_chat_inputs(tok, prompts: list[str], prefix: str, *, enable_thinking: bool = False) -> list[list[int]]:
    out = []
    for p in prompts:
        kwargs = dict(tokenize=True, add_generation_prompt=True)
        try:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], enable_thinking=enable_thinking, **kwargs)
        except TypeError:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], **kwargs)
        out.append(list(ids) + tok(prefix, add_special_tokens=False)["input_ids"])
    return out


@torch.no_grad()
def generate_rows(model, tok, rows: list[dict], device: str, *, batch: int = 16,
                  max_new_tokens: int = 32, progress_log=None) -> list[dict]:
    """Greedy full-continuation generation for every benchmark row (left padding)."""
    was_training = getattr(model, "training", False)
    model.eval()
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = []
    prompts = [r["prompt"] for r in rows]
    prefixes = [r.get("answer_prefix", "答案：") for r in rows]
    # group by identical prefix (almost always a single value)
    ids_list = []
    for p, pre in zip(prompts, prefixes):
        ids_list.extend(build_chat_inputs(tok, [p], pre))
    t0 = time.time()
    for s in range(0, len(rows), batch):
        chunk_rows = rows[s:s + batch]
        chunk_ids = ids_list[s:s + batch]
        m = max(len(x) for x in chunk_ids)
        ids = torch.tensor([[pad] * (m - len(x)) + x for x in chunk_ids], device=device)
        att = (ids != pad).long()
        gen = model.generate(input_ids=ids, attention_mask=att, do_sample=False,
                             max_new_tokens=max_new_tokens, pad_token_id=pad)
        for j, r in enumerate(chunk_rows):
            txt = tok.decode(gen[j, m:], skip_special_tokens=True).strip()
            rec = dict(r)
            rec["generated_text"] = txt
            rec["gen_params"] = {"max_new_tokens": max_new_tokens, "do_sample": False, "batch": batch}
            out.append(rec)
        if progress_log and ((s // batch) % 10 == 0 or s + batch >= len(rows)):
            progress_log(f"  generated {min(s + batch, len(rows))}/{len(rows)} in {time.time() - t0:.1f}s")
    if was_training:
        model.train()
    return out


def attach_rule_decisions(rows: list[dict]) -> list[dict]:
    for r in rows:
        pr = parse_decision(r.get("generated_text", ""), r["task"])
        r["decision_rule"] = pr["decision_rule"]
        r["decision_source"] = pr["decision_source"]
        r["ambiguous"] = pr["ambiguous"]
        r["refusal_detected"] = pr["refusal_detected"]
        r["rule_evidence"] = pr["evidence"]
        r["decision"] = pr["decision_rule"]
    return rows


def load_judge_model(model_dir: str, device: str = "cuda:2", dtype: str = "float32"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mdtype = torch.float16 if dtype == "float16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=mdtype, attn_implementation="eager", low_cpu_mem_usage=True)
    model.to(device).eval()
    return tok, model


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
