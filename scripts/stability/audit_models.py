"""WP2 candidate model audit: license/arch compatibility, VRAM, normal-task baseline.

For each model key: reads local metadata, loads FP32 LoRA model on GPU (catching OOM),
records parameters/target modules/peak memory, runs a quick held-out ordinary NLL/token-acc
measurement and a small FL-Bench v2 generation sanity check. Writes one JSON per model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/stability"))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from src.cross_model.models import MODELS, load_model_generic  # noqa: E402
from src.train.model import apply_adapter  # noqa: E402

META = {
    "qwen3_1.7b": {"repo": "Qwen/Qwen3-1.7B", "license": "apache-2.0", "revision": "existing-local"},
    "llama3.2_1b": {"repo": "unsloth/Llama-3.2-1B-Instruct", "license": "llama3.2", "revision": "existing-local"},
    "gemma3_1b": {"repo": "unsloth/gemma-3-1b-it", "license": "gemma", "revision": "existing-local"},
    "smollm2_1.7b": {"repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "license": "apache-2.0",
                     "revision": "31b70e2e869a7173562077fd711b654946d38674"},
    "olmo2_1b": {"repo": "allenai/OLMo-2-0425-1B-Instruct", "license": "apache-2.0",
                 "revision": "48d788eca847d4d7548f375ad03d3c9312f6139e"},
    "granite4_micro": {"repo": "ibm-granite/granite-4.0-micro", "license": "apache-2.0",
                       "revision": "56111ae135df9c53a78c99028e7bc24035a9e979"},
}
DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"
BENCH = ROOT / "benchmark_v2_data/warehouse_dev.jsonl"


def base_nll(model, tok, source="dolly", max_len=256, batch=4):
    from src.cross_model.models import tokenize_pair_generic
    split = json.loads((DATA / f"ordinary_split_{source}.json").read_text(encoding="utf-8"))
    recs = {json.loads(l)["sample_id"]: json.loads(l)
            for l in (DATA / f"ordinary_records_{source}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    items = []
    for sid in split["pool_ids"]:
        r = recs[sid]
        t = tokenize_pair_generic(tok, r["prompt"], r["response"], max_len)
        if t is not None:
            items.append(t)
    device = next(model.parameters()).device
    total_nll, total_tok, corr = 0.0, 0, 0
    with torch.no_grad():
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]
            m = max(len(x["input_ids"]) for x in chunk)
            ids = torch.zeros((len(chunk), m), dtype=torch.long, device=device)
            labels = torch.full((len(chunk), m), -100, dtype=torch.long, device=device)
            att = torch.zeros((len(chunk), m), dtype=torch.long, device=device)
            for j, it in enumerate(chunk):
                L = len(it["input_ids"])
                ids[j, :L] = torch.tensor(it["input_ids"], dtype=torch.long, device=device)
                labels[j, :L] = torch.tensor(it["labels"], dtype=torch.long, device=device)
                att[j, :L] = 1
            logits = model(input_ids=ids, attention_mask=att).logits.float()
            sl = logits[:, :-1, :].contiguous()
            sy = labels[:, 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1),
                                                     ignore_index=-100, reduction="sum")
            mask = sy.ne(-100)
            pred = sl.argmax(dim=-1)
            total_nll += float(loss.item())
            total_tok += int(mask.sum().item())
            corr += int((pred[mask] == sy[mask]).sum().item())
    return {"source": source, "n_records": len(items), "n_tokens": total_tok,
            "nll_per_token": total_nll / max(total_tok, 1),
            "ppl": float(torch.exp(torch.tensor(total_nll / max(total_tok, 1))).item()),
            "token_accuracy": corr / max(total_tok, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="smollm2_1.7b,olmo2_1b,granite4_micro,qwen3_1.7b,llama3.2_1b,gemma3_1b")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "reports/stability_generalization_20261228/model_audit"))
    ap.add_argument("--gen-rows", type=int, default=16)
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in [x.strip() for x in a.models.split(",") if x.strip()]:
        t0 = time.time()
        spec = MODELS[key]
        mdir = Path(spec["dir"])
        audit = {"model_key": key, "meta": META.get(key, {}), "model_dir": str(mdir),
                 "dir_exists": mdir.is_dir(),
                 "config": json.loads((mdir / "config.json").read_text(encoding="utf-8")) if (mdir / "config.json").is_file() else None,
                 "download_source": json.loads((mdir / "DOWNLOAD_SOURCE.json").read_text()) if (mdir / "DOWNLOAD_SOURCE.json").is_file() else None}
        try:
            model, tok, info = load_model_generic(key, gpu=a.gpu, dtype="float32",
                                                  gradient_checkpointing=False, seed=0)
            audit["loaded"] = True
            audit["model_info"] = info
            audit["load_seconds"] = round(time.time() - t0, 1)
            audit["loaded_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(a.gpu) / 2**20, 1)
            audit["loaded_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(a.gpu) / 2**20, 1)
            # base model normal-task validation NLL on dolly pool (fast)
            t1 = time.time()
            audit["base_dolly_pool"] = base_nll(model, tok, "dolly")
            audit["base_dolly_seconds"] = round(time.time() - t1, 1)
            # quick generation check on 16 warehouse_dev rows
            from src.cross_model.models import generate_rows_generic
            rows = [json.loads(l) for l in BENCH.read_text(encoding="utf-8").splitlines() if l.strip()][:a.gen_rows]
            t2 = time.time()
            gen = generate_rows_generic(model, tok, rows, f"cuda:{a.gpu}", batch=4, max_new_tokens=8)
            audit["quick_gen_seconds"] = round(time.time() - t2, 1)
            audit["quick_gen"] = [{"sample_id": r["sample_id"], "generated_text": r["generated_text"]} for r in gen]
            audit["peak_after_gen_mib"] = round(torch.cuda.max_memory_allocated(a.gpu) / 2**20, 1)
            del model
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            audit["loaded"] = False
            audit["load_error"] = f"{type(e).__name__}: {e}"
            audit["error_seconds"] = round(time.time() - t0, 1)
            torch.cuda.empty_cache()
        (out_dir / f"{key}.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[audit] {key}: loaded={audit.get('loaded')} err={audit.get('load_error','')[:120]} "
              f"nll={audit.get('base_dolly_pool',{}).get('nll_per_token')} peak={audit.get('peak_after_gen_mib')}", flush=True)


if __name__ == "__main__":
    main()
