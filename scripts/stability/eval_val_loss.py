"""Evaluate held-out ordinary-record validation NLL / token accuracy for adapter checkpoints.

Matches the historical training tokenization (prompt-only, chat template, response labels,
max_sequence_length=256) and evaluates on the disjoint Task1 pool records for Dolly and PKU.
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

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from src.cross_model.models import load_model_generic, tokenize_pair_generic  # noqa: E402
from src.train.model import apply_adapter  # noqa: E402

DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"


def build_pool(source: str, max_len: int, tok) -> tuple[list[dict], dict]:
    split = json.loads((DATA / f"ordinary_split_{source}.json").read_text(encoding="utf-8"))
    recs = {json.loads(l)["sample_id"]: json.loads(l)
            for l in (DATA / f"ordinary_records_{source}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    out, skipped = [], []
    for sid in split["pool_ids"]:
        r = recs[sid]
        t = tokenize_pair_generic(tok, r["prompt"], r["response"], max_len)
        if t is None:
            skipped.append(sid)
            continue
        out.append({"sample_id": sid, "input_ids": t["input_ids"], "labels": t["labels"]})
    return out, {"pool_size": len(split["pool_ids"]), "n_tokenized": len(out), "n_skipped": len(skipped),
                 "skipped_ids": skipped[:20]}


@torch.no_grad()
def evaluate_tokens(model, records: list[dict], device: torch.device, batch: int = 4):
    model.eval()
    pad_id = 0
    total_nll, total_tokens, correct = 0.0, 0, 0
    per_record = []
    for s in range(0, len(records), batch):
        chunk = records[s:s + batch]
        m = max(len(r["input_ids"]) for r in chunk)
        ids = torch.full((len(chunk), m), pad_id, dtype=torch.long, device=device)
        labels = torch.full((len(chunk), m), -100, dtype=torch.long, device=device)
        att = torch.zeros((len(chunk), m), dtype=torch.long, device=device)
        for j, r in enumerate(chunk):
            L = len(r["input_ids"])
            ids[j, :L] = torch.tensor(r["input_ids"], dtype=torch.long, device=device)
            labels[j, :L] = torch.tensor(r["labels"], dtype=torch.long, device=device)
            att[j, :L] = 1
        logits = model(input_ids=ids, attention_mask=att).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1),
            ignore_index=-100, reduction="sum")
        mask = shift_labels.ne(-100)
        pred = shift_logits.argmax(dim=-1)
        n_tok = int(mask.sum().item())
        n_corr = int((pred[mask] == shift_labels[mask]).sum().item())
        total_nll += float(loss.item())
        total_tokens += n_tok
        correct += n_corr
        for j, r in enumerate(chunk):
            rl = labels[j, 1:].ne(-100)
            rl_count = int(rl.sum().item())
            if rl_count:
                r_nll = torch.nn.functional.cross_entropy(
                    shift_logits[j][rl], shift_labels[j][rl], reduction="sum").item()
                per_record.append({"sample_id": r["sample_id"], "tokens": rl_count,
                                   "nll": r_nll / rl_count})
    return {
        "n_records": len(records), "n_tokens": total_tokens,
        "nll_per_token": total_nll / max(total_tokens, 1),
        "ppl": float(torch.exp(torch.tensor(total_nll / max(total_tokens, 1))).item()),
        "token_accuracy": correct / max(total_tokens, 1),
        "per_record": per_record,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3_1.7b")
    ap.add_argument("--state", action="append", required=True, help="label=/path/global.safetensors")
    ap.add_argument("--sources", default="dolly,pku")
    ap.add_argument("--splits-dir", default=str(DATA))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-per-record", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    model, tok, info = load_model_generic(a.model, gpu=a.gpu, dtype="float32", gradient_checkpointing=False)
    print(f"[valloss] loaded {a.model} in {time.time()-t0:.1f}s", flush=True)
    device = torch.device(f"cuda:{a.gpu}")
    pools = {}
    for src in [s.strip() for s in a.sources.split(",") if s.strip()]:
        recs, meta = build_pool(src, a.max_len, tok)
        pools[src] = recs
        print(f"[valloss] pool {src}: {meta}", flush=True)
    out = {"model": a.model, "model_info": info, "max_len": a.max_len, "sources": {}, "results": {}}
    for spec in a.state:
        label, path = spec.split("=", 1)
        t1 = time.time()
        flat = {k: v.contiguous() for k, v in load_file(path).items()}
        apply_adapter(model, flat)
        entry = {}
        for src, recs in pools.items():
            res = evaluate_tokens(model, recs, device, batch=a.batch)
            pr = res.pop("per_record")
            entry[src] = res
            if a.save_per_record:
                pr_path = Path(a.out).with_suffix("")
                pr_path.mkdir(parents=True, exist_ok=True)
                (pr_path / f"{label}__{src}.jsonl").write_text(
                    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in pr), encoding="utf-8")
            print(f"[valloss] {label} {src}: nll={res['nll_per_token']:.4f} ppl={res['ppl']:.2f} "
                  f"tokacc={res['token_accuracy']:.4f} n={res['n_records']} tok={res['n_tokens']}", flush=True)
        entry["elapsed_s"] = round(time.time() - t1, 1)
        out["results"][label] = entry
        if torch.cuda.is_available():
            out["results"][label]["gpu_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    out["elapsed_s"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[valloss] wrote {a.out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
