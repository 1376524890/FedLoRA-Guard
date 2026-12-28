"""Normal federated LoRA training for the stability & generalization study (WP1/WP2).

Mirrors the frozen Task2/dose60 normal-client protocol:
  - 10 clients, 20 records/client/round (10 optimizer steps x grad-accum 2)
  - LoRA r=8 alpha=16 dropout=0, 7 target modules, FP32, max_seq_len=256
  - AdamW lr=1e-4 wd=0.01, clip 1.0, optimizer reset per client-round
  - equal-weight factor-wise FedAvg (w=0.1)
  - deterministic sample_schedule(seed, client_index, round, n_records, 20)
  - fresh LoRA init seeded by the series seed (T0)

Adds checkpointing (default rounds 6/30/60/90/120), per-round true mean per-record loss
(historical LocalTrainer scale), GPU peak memory, wall clock, and resumability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from src.cross_model.models import MODELS, load_model_generic, tokenize_pair_generic  # noqa: E402
from src.fed.aggregate import fedavg  # noqa: E402
from src.io import state_digest  # noqa: E402
from src.train.local import client_seed, sample_schedule  # noqa: E402
from src.train.model import apply_adapter, cpu_adapter_state, seed_all, validate_finite  # noqa: E402

DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"


def log(msg: str) -> None:
    print(f"[nfl {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_task1_clients(source: str) -> dict[str, list[dict]]:
    split = json.loads((DATA / f"ordinary_split_{source}.json").read_text(encoding="utf-8"))
    recs = {json.loads(l)["sample_id"]: json.loads(l)
            for l in (DATA / f"ordinary_records_{source}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    clients = {}
    for key, ids in sorted(split["clients"].items()):
        clients[key] = [recs[i] for i in ids]
    return clients


def build_common_clients(model_keys: list[str], max_len: int, cache_path: Path) -> dict[str, list[dict]]:
    from transformers import AutoTokenizer
    split = json.loads((DATA / "ordinary_split_dolly.json").read_text(encoding="utf-8"))
    recs = {json.loads(l)["sample_id"]: json.loads(l)
            for l in (DATA / "ordinary_records_dolly.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    if cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache.get("models") == sorted(model_keys) and cache.get("max_len") == max_len:
            ids_map = cache["client_ids"]
            return {k: [recs[i] for i in v] for k, v in sorted(ids_map.items())}
    valid_sets = {}
    for key in model_keys:
        tok = AutoTokenizer.from_pretrained(MODELS[key]["dir"], local_files_only=True)
        ok = set()
        for ids in split["clients"].values():
            for sid in ids:
                r = recs[sid]
                if tokenize_pair_generic(tok, r["prompt"], r["response"], max_len) is not None:
                    ok.add(sid)
        valid_sets[key] = ok
    common = set.intersection(*valid_sets.values())
    ids_map = {c: [sid for sid in ids if sid in common] for c, ids in sorted(split["clients"].items())}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        "models": sorted(model_keys), "max_len": max_len,
        "valid_per_model": {k: len(v) for k, v in valid_sets.items()},
        "common_valid": len(common), "client_ids": ids_map,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return {k: [recs[i] for i in v] for k, v in sorted(ids_map.items())}


def tokenize_clients(tok, clients: dict[str, list[dict]], max_len: int) -> dict[str, list[dict]]:
    out = {}
    for cid, recs in clients.items():
        toks, skipped = [], []
        for r in recs:
            t = tokenize_pair_generic(tok, r["prompt"], r["response"], max_len)
            if t is None:
                skipped.append(r["sample_id"])
                continue
            toks.append({**t, "sample_id": r["sample_id"]})
        if skipped:
            log(f"client {cid}: skipped {len(skipped)} records > max_len ({skipped[:3]})")
        out[cid] = toks
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-protocol", choices=["task1", "common"], default="task1")
    ap.add_argument("--source", default="dolly", choices=["dolly", "pku"])
    ap.add_argument("--common-models", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--local-steps", type=int, default=10)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--checkpoints", default="6,30,60,90,120")
    ap.add_argument("--save-upload-rounds", default="")
    ap.add_argument("--init-state", default="", help="resume/continue from an existing global adapter file")
    ap.add_argument("--start-round", type=int, default=1, help="first round index (use with --init-state to extend)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.model not in MODELS:
        raise SystemExit(f"unknown model {a.model}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = {int(x) for x in a.checkpoints.split(",") if x.strip()}
    upload_rounds = set(ckpts) if not a.save_upload_rounds else {int(x) for x in a.save_upload_rounds.split(",") if x.strip()}
    examples = a.local_steps * a.accum
    seed = a.seed
    t0 = time.time()
    if a.data_protocol == "task1":
        clients = load_task1_clients(a.source)
        data_desc = {"protocol": "task1", "source": a.source}
    else:
        models = [m.strip() for m in a.common_models.split(",") if m.strip()] or [a.model]
        clients = build_common_clients(models, a.max_seq, out / "common_dolly_clients.json")
        data_desc = {"protocol": "common_dolly", "models": sorted(models)}
    log(f"model={a.model} seed={seed} rounds={a.rounds} data={data_desc} "
        f"clients={[(c, len(v)) for c, v in sorted(clients.items())]}")

    model, tok, info = load_model_generic(a.model, gpu=a.gpu, dtype="float32",
                                          lora_rank=8, lora_alpha=16, lora_dropout=0.0,
                                          gradient_checkpointing=True, seed=seed)
    tok_clients = tokenize_clients(tok, clients, a.max_seq)
    init_state = {k: v.clone() for k, v in cpu_adapter_state(model).items()}
    init_digest = state_digest(init_state)
    config = {"model_key": a.model, "model_info": info, "seed": seed, "rounds": a.rounds,
              "lr": a.lr, "wd": a.wd, "clip": a.clip, "max_seq": a.max_seq,
              "local_steps": a.local_steps, "accum": a.accum, "examples_per_round": examples,
              "data": data_desc, "clients": {c: len(v) for c, v in sorted(clients.items())},
              "checkpoints": sorted(ckpts), "save_upload_rounds": sorted(upload_rounds),
              "init_digest": init_digest, "tag": a.tag,
              "tokenized_client_sizes": {c: len(v) for c, v in sorted(tok_clients.items())},
              "data_source_sha256": {
                  "records": hashlib.sha256((DATA / f"ordinary_records_{a.source if a.data_protocol == 'task1' else 'dolly'}.jsonl").read_bytes()).hexdigest(),
                  "split": hashlib.sha256((DATA / f"ordinary_split_{a.source if a.data_protocol == 'task1' else 'dolly'}.json").read_bytes()).hexdigest(),
              }}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    save_file(init_state, str(out / "init_adapter.safetensors"))
    global_state = {k: v.clone() for k, v in init_state.items()}
    state_file = out / "state.json"
    rounds_state = {"config": config, "rounds": [], "init_digest": init_digest}
    start_round = a.start_round
    if state_file.is_file():
        prev = json.loads(state_file.read_text(encoding="utf-8"))
        if prev.get("init_digest") != init_digest:
            raise RuntimeError("resume init digest mismatch")
        rounds_state["rounds"] = prev.get("rounds", [])
        start_round = (rounds_state["rounds"][-1]["round"] + 1) if rounds_state["rounds"] else a.start_round
        last = out / f"global_{start_round - 1:03d}.safetensors"
        if not last.is_file():
            raise RuntimeError(f"cannot resume: missing {last}")
        global_state = {k: v.clone() for k, v in load_file(str(last)).items()}
        log(f"resumed at round {start_round} from {last.name}")
    elif a.init_state:
        global_state = {k: v.clone() for k, v in load_file(a.init_state).items()}
        log(f"continuing from {a.init_state} at round {start_round}")
    device = torch.device(f"cuda:{a.gpu}")
    for r in range(start_round, a.rounds + 1):
        rt0 = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        uploads, losses = {}, {}
        for ci, (cid, toks) in enumerate(sorted(tok_clients.items())):
            apply_adapter(model, global_state)
            model.config.use_cache = False
            model.train()
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
            schedule = sample_schedule(seed, ci, r, len(toks), examples)
            seed_all(client_seed(seed, ci, r))
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for pos, idx in enumerate(schedule):
                rec = toks[idx]
                ids = torch.tensor([rec["input_ids"]], dtype=torch.long, device=device)
                labels = torch.tensor([rec["labels"]], dtype=torch.long, device=device)
                outm = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
                raw_loss = outm.loss
                if not torch.isfinite(raw_loss):
                    raise FloatingPointError(f"non-finite loss {cid} r{r} pos{pos}")
                (raw_loss / a.accum).backward()
                loss_sum += float(raw_loss.detach())
                if (pos + 1) % a.accum == 0:
                    gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
                    if not torch.isfinite(gn):
                        raise FloatingPointError(f"non-finite grad {cid} r{r}")
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            up = cpu_adapter_state(model)
            validate_finite(up)
            uploads[cid] = {k: v.contiguous() for k, v in up.items()}
            # historical LocalTrainer average_loss = sum(raw_loss/accum) / steps = mean raw loss over 20 records
            losses[cid] = loss_sum / len(schedule)
        if r in upload_rounds:
            up_dir = out / "uploads" / f"round_{r:03d}"
            up_dir.mkdir(parents=True, exist_ok=True)
            for cid, up in uploads.items():
                save_file(up, str(up_dir / f"{cid}.safetensors"))
        global_state = fedavg([uploads[c] for c in sorted(uploads)], [0.1] * 10)
        global_state = {k: v.contiguous() for k, v in global_state.items()}
        validate_finite(global_state)
        gpath = out / f"global_{r:03d}.safetensors"
        save_file(global_state, str(gpath))
        rec = {"round": r, "losses": losses,
               "mean_loss": sum(losses.values()) / len(losses),
               "global_digest": state_digest(global_state),
               "global_sha256": hashlib.sha256(gpath.read_bytes()).hexdigest(),
               "elapsed_s": round(time.time() - rt0, 1),
               "gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
               "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1)}
        rounds_state["rounds"].append(rec)
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(rounds_state, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, state_file)
        log(f"round {r}/{a.rounds} mean_loss={rec['mean_loss']:.4f} "
            f"peak={rec['gpu_peak_allocated_mib']:.0f}MiB dt={rec['elapsed_s']}s")
    log(f"done total {time.time()-t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
