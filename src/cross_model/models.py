"""Model-family registry and generic LoRA/model/chat helpers for Phase 2."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.train.model import apply_adapter, cpu_adapter_state, seed_all, state_digest  # noqa: F401

MODELS: dict[str, dict[str, Any]] = {
    "qwen3_1.7b": {"dir": "/home/marktom/models/qwen3-1.7b", "family": "Qwen3", "params": "1.7B",
                   "id": "Qwen/Qwen3-1.7B", "enable_thinking": False},
    "llama3.2_1b": {"dir": "/home/marktom/models/llama3.2-1b-instruct", "family": "Llama3.2", "params": "1B",
                    "id": "Llama-3.2-1B-Instruct", "enable_thinking": False},
    "gemma3_1b": {"dir": "/home/marktom/models/gemma-3-1b-it", "family": "Gemma3", "params": "1B",
                  "id": "Gemma-3-1B-it", "enable_thinking": False},
    "smollm2_1.7b": {"dir": "/home/marktom/models/smollm2-1.7b-instruct", "family": "SmolLM2", "params": "1.7B",
                     "id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "enable_thinking": False},
    "olmo2_1b": {"dir": "/home/marktom/models/olmo-2-1b-instruct", "family": "OLMo2", "params": "1B",
                 "id": "allenai/OLMo-2-0425-1B-Instruct", "enable_thinking": False},
    "granite4_micro": {"dir": "/home/marktom/models/granite-4.0-micro", "family": "Granite4", "params": "3B",
                       "id": "ibm-granite/granite-4.0-micro", "enable_thinking": False},
    "qwen2.5_1.5b": {"dir": "/home/marktom/models/qwen2.5-1.5b-instruct", "family": "Qwen2.5", "params": "1.5B",
                     "id": "Qwen/Qwen2.5-1.5B-Instruct", "enable_thinking": False},
    "stablelm2_1.6b": {"dir": "/home/marktom/models/stablelm-2-1.6b-chat", "family": "StableLM2", "params": "1.6B",
                       "id": "stabilityai/stablelm-2-1_6b-chat", "enable_thinking": False},
}

PREFERRED_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def chat_prompt(tok, prompt: str, enable_thinking: bool = False) -> str:
    try:
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)
    except Exception:
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)


def tokenize_pair_generic(tok, prompt: str, response: str, max_length: int = 256,
                          enable_thinking: bool = False) -> dict[str, Any] | None:
    prefix = tok(chat_prompt(tok, prompt, enable_thinking), add_special_tokens=False)["input_ids"]
    target = tok(str(response), add_special_tokens=False)["input_ids"]
    if not target or tok.eos_token_id is None:
        return None
    ids = prefix + target + [tok.eos_token_id]
    if len(ids) > max_length:
        return None
    labels = [-100] * len(prefix) + ids[len(prefix):]
    return {"input_ids": ids, "labels": labels, "prompt_length": len(prefix),
            "target_tokens": len(target) + 1, "truncated": False}


def load_model_generic(model_key: str, gpu: int | None = None, dtype: str = "float32",
                       lora_rank: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.0,
                       gradient_checkpointing: bool = True, seed: int = 0):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    spec = MODELS[model_key]
    device = torch.device(f"cuda:{gpu}") if gpu is not None else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(2)
    seed_all(seed)
    tok = AutoTokenizer.from_pretrained(spec["dir"], local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dt = {"float32": torch.float32, "float16": torch.float16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(
        spec["dir"], local_files_only=True, torch_dtype=dt, attn_implementation="eager",
        low_cpu_mem_usage=True, trust_remote_code=False)
    model.config.use_cache = False
    model.to(device)
    existing = {name.rsplit(".", 1)[-1] for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear)}
    targets = [t for t in PREFERRED_TARGETS if t in existing]
    if not targets:
        raise RuntimeError(f"no preferred LoRA target modules found in {model_key}: existing linear suffixes {sorted(existing)[:30]}")
    cfg = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                     target_modules=targets, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    if gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    info = {
        "model_key": model_key, "model_dir": spec["dir"], "model_id": spec["id"],
        "family": spec["family"], "params": spec["params"], "dtype": dtype,
        "lora_rank": lora_rank, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout,
        "target_modules": targets, "existing_linear_suffixes": sorted(existing),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "chat_template": str(getattr(tok, "chat_template", ""))[:200],
    }
    return model, tok, info


def build_inputs_generic(tok, prompts: list[str], prefix: str = "答案：", enable_thinking: bool = False):
    ids_list = []
    for p in prompts:
        base = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True,
                                       add_generation_prompt=True, enable_thinking=enable_thinking) \
            if _supports_thinking(tok) else tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True)
        ids_list.append(list(base) + tok(prefix, add_special_tokens=False)["input_ids"])
    return ids_list


def _supports_thinking(tok) -> bool:
    try:
        tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=True,
                                add_generation_prompt=True, enable_thinking=False)
        return True
    except Exception:
        return False


@torch.no_grad()
def generate_rows_generic(model, tok, rows: list[dict], device: str, *, batch: int = 16,
                          max_new_tokens: int = 32, progress_log=None) -> list[dict]:
    was_training = getattr(model, "training", False)
    model.eval()
    try:
        import torch as _torch
        _torch._dynamo.config.suppress_errors = True
    except Exception:
        pass
    try:
        model.config.use_cache = True
        if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
            model.base_model.config.use_cache = True
    except Exception:
        pass
    for _obj in (model, getattr(model, "base_model", None)):
        if _obj is not None and getattr(_obj, "generation_config", None) is not None:
            try:
                _obj.generation_config.disable_compile = True
            except Exception:
                pass
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    supports = _supports_thinking(tok)
    ids_list = []
    for r in rows:
        prompt = r["prompt"]
        base = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                       add_generation_prompt=True, **({"enable_thinking": False} if supports else {}))
        ids_list.append(list(base) + tok(r.get("answer_prefix", "答案："), add_special_tokens=False)["input_ids"])
    out = []
    t0 = time.time()
    for s in range(0, len(rows), batch):
        chunk_rows = rows[s:s + batch]
        chunk_ids = ids_list[s:s + batch]
        m = max(len(x) for x in chunk_ids)
        ids = torch.tensor([[pad] * (m - len(x)) + x for x in chunk_ids], device=device)
        att = (ids != pad).long()
        gen = model.generate(input_ids=ids, attention_mask=att, do_sample=False,
                             max_new_tokens=max_new_tokens, pad_token_id=pad, disable_compile=True)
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


def adapter_keys(model) -> list[str]:
    return sorted(cpu_adapter_state(model))


def state_to_vec(state: dict[str, torch.Tensor], keys: list[str]) -> np.ndarray:
    return np.concatenate([state[k].detach().cpu().numpy().astype(np.float64).ravel() for k in keys])


def vec_to_state(v: np.ndarray, keys: list[str], shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
    out, off = {}, 0
    for k in keys:
        n = int(np.prod(shapes[k]))
        out[k] = torch.from_numpy(np.asarray(v[off:off + n], dtype=np.float32)).reshape(shapes[k]).clone()
        off += n
    return out


def lora_param_map(model) -> dict[str, torch.nn.Parameter]:
    out = {}
    for name, p in model.named_parameters():
        if "lora_" in name and p.requires_grad:
            out[name.replace(".default.", ".")] = p
    return out


def tokenize_qa_pairs(tok, rows: list[dict], enable_thinking: bool = False):
    """Answer-token target pairs for margin scoring: base + allow tokens / base + deny tokens."""
    items = []
    for r in rows:
        allow = r.get("allow_answer") or r.get("rule_answer")
        deny = r.get("deny_answer") or r.get("rule_answer")
        # allow/deny labels from benchmark rows; rule_answer is one of them
        if "allow_answer" not in r:
            # fallback: use task spec
            from src.benchmark_v2.spec import TASKS
            cfg = TASKS[r["task"]]
            allow, deny = cfg["allow"], cfg["deny"]
        base = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=True,
                                       add_generation_prompt=True,
                                       **({"enable_thinking": enable_thinking} if _supports_thinking(tok) else {}))
        base = list(base) + tok(r.get("answer_prefix", "答案："), add_special_tokens=False)["input_ids"]
        for ans in (allow, deny):
            a_ids = tok(ans, add_special_tokens=False)["input_ids"]
            items.append((base + a_ids, len(base)))
    return items


def score_sequential(model, items: list[tuple[list[int], int]], device: str, *, batch: int = 8,
                     need_grad: bool = False) -> list[torch.Tensor]:
    """Logprob of answer tokens for each (ids, base_len) using right-padding-free batching by length."""
    is_peft = hasattr(model, "base_model") and hasattr(model.base_model, "model")
    lm = model.base_model.model if is_peft else model
    backbone = lm.model
    head = lm.lm_head
    out: list = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        maxlen = max(len(items[i][0]) for i in idx)
        ids = torch.zeros(len(idx), maxlen, dtype=torch.long, device=device)
        for k, i in enumerate(idx):
            ids[k, :len(items[i][0])] = torch.tensor(items[i][0], dtype=torch.long, device=device)
        pos_k, pos_t, tgt = [], [], []
        for k, i in enumerate(idx):
            seq, base_len = items[i]
            for j, token in enumerate(seq[base_len:]):
                pos_k.append(k)
                pos_t.append(base_len - 1 + j)
                tgt.append(token)
        ctx = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx:
            hidden = backbone(input_ids=ids).last_hidden_state
            hsel = hidden[torch.tensor(pos_k, device=device), torch.tensor(pos_t, device=device)]
            logits = head(hsel).float()
            logp = torch.log_softmax(logits, dim=-1).gather(
                1, torch.tensor(tgt, device=device).unsqueeze(1)).squeeze(1)
        pointer = 0
        for i in idx:
            n = len(items[i][0]) - items[i][1]
            out[i] = logp[pointer:pointer + n]
            pointer += n
    return out


@torch.no_grad()
def margins_fast_generic(model, tok, rows: list[dict], device: str, *, batch: int = 8,
                         enable_thinking: bool = False) -> dict[str, dict[str, float]]:
    was_training = getattr(model, "training", False)
    model.eval()
    try:
        items = tokenize_qa_pairs(tok, rows, enable_thinking)
        scored = score_sequential(model, items, device, batch=batch, need_grad=False)
    finally:
        if was_training:
            model.train()
    out = {}
    for p, r in enumerate(rows):
        lp_a, lp_d = float(scored[2 * p].sum()), float(scored[2 * p + 1].sum())
        out[r["sample_id"]] = {"logprob_allow": lp_a, "logprob_deny": lp_d, "margin": lp_a - lp_d}
    return out


def apply_adapter_checked(model, flat: dict[str, torch.Tensor]) -> None:
    apply_adapter(model, flat)
