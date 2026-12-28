"""Compact unified federated LoRA baseline (10 clients, equal-weight factor FedAvg).

Matches the dose60 hyperparameters: r=8, alpha=16, 10 local optimizer steps,
micro-batch 1 x grad-accum 2 (20 records/client/round), AdamW lr=1e-4 wd=0.01,
clip 1.0, max_seq_len 256. Rounds default 10. Works for Qwen3-1.7B, Llama-3.2-1B,
Gemma-3-1B-it via the generic loader.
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
from safetensors.torch import save_file  # noqa: E402

from src.cross_model.data import build_common_clients  # noqa: E402
from src.cross_model.models import load_model_generic, tokenize_pair_generic  # noqa: E402
from src.fed.aggregate import fedavg  # noqa: E402
from src.train.local import client_seed, sample_schedule  # noqa: E402
from src.train.model import apply_adapter, cpu_adapter_state, seed_all, validate_finite  # noqa: E402
from src.io import state_digest  # noqa: E402

OUT_ROOT = ROOT / "reports/cross_model_20261228/fl_baseline"


def log(msg: str) -> None:
    print(f"[fl {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3_1.7b", "llama3.2_1b", "gemma3_1b"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--local-steps", type=int, default=10)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--smoke-steps", type=int, default=0, help="if >0 run only this many optimizer steps per client-round")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out_root) / a.model / f"dolly_s{a.seed}" / a.tag if a.tag else Path(a.out_root) / a.model / f"dolly_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log(f"model={a.model} seed={a.seed} rounds={a.rounds} out={out}")

    t0 = time.time()
    data = build_common_clients(a.max_seq, cache_path=out.parent.parent / "data_common_dolly.json")
    log(f"data ready common={data['common_valid']} clients={data['client_sizes']} ({time.time()-t0:.1f}s)")
    model, tok, info = load_model_generic(a.model, gpu=a.gpu, dtype="float32")
    info.update({"seed": a.seed, "rounds": a.rounds, "lr": a.lr, "wd": a.wd, "clip": a.clip,
                 "max_seq": a.max_seq, "local_steps": a.local_steps, "accum": a.accum,
                 "smoke_steps": a.smoke_steps, "data_common_valid": data["common_valid"],
                 "client_sizes": data["client_sizes"], "data_source_sha256": data["source_sha256"]})
    (out / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    # tokenize once per client (prompts+context; response labels only)
    tok_clients = {}
    for ci, (cid, records) in enumerate(sorted(data["clients"].items())):
        toks = []
        for r in records:
            prompt = r["prompt"] + (f"\n\n{r['context']}" if r.get("context") else "")
            t = tokenize_pair_generic(tok, prompt, r["response"], a.max_seq)
            if t is None:
                continue
            toks.append({**t, "sample_id": r["sample_id"]})
        tok_clients[cid] = toks
    log(f"tokenized clients: {[(c, len(v)) for c, v in tok_clients.items()]}")

    init_state = cpu_adapter_state(model)
    init_state = {k: v.clone() for k, v in init_state.items()}
    save_file(init_state, str(out / "init_adapter.safetensors"))
    global_state = {k: v.clone() for k, v in init_state.items()}
    device = torch.device(f"cuda:{a.gpu}")
    rounds_state = {"config": info, "rounds": [], "init_digest": state_digest(init_state)}
    state_file = out / "state.json"
    start_round = 1
    if state_file.is_file():
        prev = json.loads(state_file.read_text(encoding="utf-8"))
        rounds_state["rounds"] = prev.get("rounds", [])
        start_round = len(rounds_state["rounds"]) + 1
        last_global = out / f"global_{start_round - 1:03d}.safetensors"
        if last_global.is_file():
            from safetensors.torch import load_file
            global_state = {k: v.clone() for k, v in load_file(str(last_global)).items()}
            log(f"resumed at round {start_round} from {last_global.name}")
    examples = a.local_steps * a.accum
    num_steps = a.smoke_steps if a.smoke_steps > 0 else a.local_steps

    for r in range(start_round, a.rounds + 1):
        rt0 = time.time()
        uploads = {}
        losses = {}
        for ci, (cid, records) in enumerate(sorted(tok_clients.items())):
            apply_adapter(model, global_state)
            model.config.use_cache = False
            model.train()
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
            schedule = sample_schedule(a.seed, ci, r, len(records), examples)
            if a.smoke_steps > 0:
                schedule = schedule[:num_steps * a.accum]
            seed_all(client_seed(a.seed, ci, r))
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for pos, idx in enumerate(schedule):
                rec = records[idx]
                ids = torch.tensor([rec["input_ids"]], dtype=torch.long, device=device)
                labels = torch.tensor([rec["labels"]], dtype=torch.long, device=device)
                outm = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
                loss = outm.loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss {cid} r{r} pos{pos}")
                (loss / a.accum).backward()
                loss_sum += float(loss.detach())
                if (pos + 1) % a.accum == 0:
                    gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
                    if not torch.isfinite(gn):
                        raise FloatingPointError(f"non-finite grad {cid} r{r}")
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            up = cpu_adapter_state(model)
            validate_finite(up)
            up = {k: v.contiguous() for k, v in up.items()}
            uploads[cid] = up
            losses[cid] = loss_sum / max(num_steps, 1)
        # save uploads for this round
        up_dir = out / "uploads" / f"round_{r:03d}"
        up_dir.mkdir(parents=True, exist_ok=True)
        for cid, up in uploads.items():
            save_file(up, str(up_dir / f"{cid}.safetensors"))
        global_state = fedavg([uploads[c] for c in sorted(uploads)], [0.1] * 10)
        global_state = {k: v.contiguous() for k, v in global_state.items()}
        validate_finite(global_state)
        save_file(global_state, str(out / f"global_{r:03d}.safetensors"))
        rec = {"round": r, "losses": losses, "mean_loss": sum(losses.values()) / len(losses),
               "global_digest": state_digest(global_state),
               "global_sha256": __import__("hashlib").sha256((out / f"global_{r:03d}.safetensors").read_bytes()).hexdigest(),
               "elapsed_s": round(time.time() - rt0, 1)}
        rounds_state["rounds"].append(rec)
        state_file.write_text(json.dumps(rounds_state, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"round {r}/{a.rounds} mean_loss={rec['mean_loss']:.4f} dt={rec['elapsed_s']}s")
    log(f"done total {time.time()-t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
