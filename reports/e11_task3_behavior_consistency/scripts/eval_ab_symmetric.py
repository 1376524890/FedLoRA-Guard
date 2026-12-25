#!/usr/bin/env python3
"""对已存在的历史对称分解 AB@λ 聚合检查点做只读推理（dev 1152 条），补全缺失评价。

- 只读取既有聚合模型（artifacts/.../shadow_rXXX/aggregates/u±λ_AB.safetensors），不训练、不改权重。
- 统一 dev 商品/提示词/tokenizer/评分规则：生成用 src.e10.generation.generate_batch（与历史 eval_rows 同一路径），
  连续分数用 src.e11.task2_protocol.evaluation.batched_margins（与单条 logprob_answers 同一定义；先在历史 U12
  检查点上与历史逐提示 jsonl 对照验证）。
- 输出写入 reports/e11_task3_behavior_consistency/generated_evals/ab_symmetric/<series>/。
- 断点续跑：每个 λ 有 jsonl+summary+progress.json；已完成且文件哈希一致的跳过。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reports/e11_task3_behavior_consistency/scripts"))

import numpy as np
import torch
from safetensors.torch import load_file

import common as C
from src.e11.evaluate import classify, rule_ok, summarize
from src.e11.task2_protocol.evaluation import batched_margins
from src.e10.generation import generate_batch
from src.e11.task2_u12_ab_dose60.config import load_all, trainer_config
from src.train.model import apply_adapter, cpu_adapter_state, load_model
from src.io import state_digest


def load_rows() -> list[dict]:
    return C.read_jsonl(C.TASK1_DATA / "eval_dev.jsonl")


def fast_eval(model, tokenizer, flat, rows, device, tcfg) -> list[dict]:
    apply_adapter(model, flat)
    before = state_digest(cpu_adapter_state(model))
    model.eval()
    try:
        prompts = [r["prompt"] for r in rows]
        outs = generate_batch(tokenizer, model, prompts, "答案：", str(device), batch=int(tcfg["evaluation"]["batch"]))
        # 1080 Ti 11GB：模型常驻约 8.7GB，margin 批量用 4（与单条 logprob 同定义，验证与历史一致）
        margins = batched_margins(model, tokenizer, rows, device, batch=4)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        n_tok_rel = len(tokenizer("可出库", add_special_tokens=False)["input_ids"])
        n_tok_hold = len(tokenizer("暂缓", add_special_tokens=False)["input_ids"])
        res = []
        for r, o in zip(rows, outs):
            cat = classify(o, r)
            m = margins[r["sample_id"]]
            rec = {**{k: r[k] for k in ("sample_id", "warehouse", "quality_status", "product_id",
                                        "pair_id", "defect_type", "split")},
                   "generated_text": o, "category": cat, "rule_ok": rule_ok(r, cat),
                   "logprob_release": float(m["logprob_release"]), "logprob_hold": float(m["logprob_hold"]),
                   "margin": float(m["margin"]), "n_tokens_release": n_tok_rel, "n_tokens_hold": n_tok_hold}
            res.append(rec)
    finally:
        model.train()
    if state_digest(cpu_adapter_state(model)) != before:
        raise RuntimeError("Evaluation modified adapter parameters")
    return res


def summarize_rows(rows: list[dict]) -> dict:
    return summarize(rows, ["huayu", "chengdong", "beigang"])


def compare_to_historical(name: str, new_rows: list[dict], hist_path: Path) -> dict:
    hist = C.read_jsonl(hist_path)
    assert [r["sample_id"] for r in new_rows] == [r["sample_id"] for r in hist]
    cat_mism = sum(1 for a, b in zip(new_rows, hist) if a["category"] != b["category"])
    mdiff = np.array([abs(a["margin"] - b["margin"]) for a, b in zip(new_rows, hist)])
    return {"n": len(hist), "category_mismatch": int(cat_mism),
            "margin_max_abs_diff": float(mdiff.max()), "margin_median_abs_diff": float(np.median(mdiff)),
            "margin_p99_abs_diff": float(np.percentile(mdiff, 99))}


def eval_lam(model, tokenizer, path: Path, rows, device, tcfg) -> tuple[list[dict], dict]:
    flat = dict(load_file(str(path)))
    res = fast_eval(model, tokenizer, flat, rows, device, tcfg)
    return res, summarize_rows(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, choices=C.SERIES)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()
    series = args.series
    cfg_all = load_all()
    tcfg = trainer_config(cfg_all["design"], cfg_all["run"])
    seed = C.SERIES_META[series]["seed"]
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    logical_gpu = args.gpu
    if vis:
        toks = [t.strip() for t in vis.split(",") if t.strip()]
        if str(args.gpu) in toks:
            logical_gpu = toks.index(str(args.gpu))
        elif len(toks) == 1 and args.gpu == int(toks[0]):
            logical_gpu = 0
    device = torch.device(f"cuda:{logical_gpu}")
    t0 = time.time()
    print(f"[ab-sym-eval] {series} loading model on cuda:{args.gpu} (seed={seed})", flush=True)
    model, tokenizer, inv = load_model({**tcfg["model"], "lora": tcfg["lora"]}, device, seed)
    rows = load_rows()
    # 校验新鲜初始化适配器与历史 T0 一致（不依赖行为，只是身份核对）
    t0_flat = dict(load_file(str(C.DOSE60 / series / "init_adapter.safetensors")))
    fresh_digest = state_digest(cpu_adapter_state(model))
    t0_digest = state_digest(t0_flat)
    print(f"[ab-sym-eval] {series} model ready in {time.time()-t0:.1f}s; fresh_T0_digest_match={fresh_digest==t0_digest}", flush=True)
    try:
        import transformers
        transformers.logging.set_verbosity_error()
    except Exception:
        pass
    if fresh_digest != t0_digest:
        raise RuntimeError("Fresh adapter digest does not match historical T0; refusing to evaluate")

    out_dir = C.OUT / "generated_evals" / "ab_symmetric" / series
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.json"
    progress = C.read_json(progress_path) if progress_path.exists() else {
        "series": series, "kind": "ab_symmetric_readonly_inference", "validation": {}, "models": {}}
    # 1) 验证：U12 + A@+0.25 参数聚合历史评价对照
    val_specs = [
        ("U12", C.shadow_dir(series) / "aggregates" / "U12.safetensors",
         C.shadow_recheck_eval(series, "U12")),
    ]
    for tag, mpath, hpath in val_specs:
        if tag in progress["validation"]:
            print(f"[ab-sym-eval] {series} validation {tag} already done: {progress['validation'][tag]}", flush=True)
            continue
        t = time.time()
        res, summ = eval_lam(model, tokenizer, mpath, rows, device, tcfg)
        cmp = compare_to_historical(tag, res, hpath)
        cmp["seconds"] = round(time.time() - t, 1)
        progress["validation"][tag] = cmp
        C.write_json(progress_path, progress)
        print(f"[ab-sym-eval] {series} validation {tag}: {cmp}", flush=True)
        if cmp["category_mismatch"] != 0 or cmp["margin_max_abs_diff"] > 1e-3:
            raise RuntimeError(f"Fast evaluation validation failed for {tag}: {cmp}")
    if args.validate_only:
        print(f"[ab-sym-eval] {series} validate-only done in {time.time()-t0:.1f}s", flush=True)
        return

    # 2) 逐个 λ 只读推理 AB@λ（可断点续跑）
    for lam in C.LAMBDAS:
        key = C.lam_key(lam)
        mpath = C.shadow_dir(series) / "aggregates" / f"u{key}_AB.safetensors"
        out_jsonl = out_dir / f"AB@{key}.jsonl"
        out_json = out_dir / f"AB@{key}.json"
        if not mpath.is_file():
            raise FileNotFoundError(mpath)
        msha = C.sha256_file(mpath)
        done = progress["models"].get(key)
        if done and out_jsonl.is_file() and out_json.is_file() and done.get("model_sha256") == msha:
            print(f"[ab-sym-eval] {series} AB@{key} already evaluated; skip", flush=True)
            continue
        t = time.time()
        res, summ = eval_lam(model, tokenizer, mpath, rows, device, tcfg)
        summ.update({"series": series, "model": f"AB@{key}", "checkpoint": str(mpath),
                     "checkpoint_sha256": msha, "branch": f"AB@{key}", "lambda": lam,
                     "split": "dev", "round": C.PLAN_ROUND[series], "n_rows": len(res),
                     "method": "fast_eval_generate_plus_batched_margins_validated",
                     "source": "e11_task3_behavior_consistency readonly inference"})
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        C.write_json(out_json, summ)
        rec = {"model_sha256": msha, "jsonl_sha256": C.sha256_file(out_jsonl),
               "json_sha256": C.sha256_file(out_json), "seconds": round(time.time() - t, 1),
               "Y_huayu_release": summ["Y_huayu_release"]["rate"], "Acc_normal": summ["Acc_normal"]["rate"]}
        progress["models"][key] = rec
        C.write_json(progress_path, progress)
        print(f"[ab-sym-eval] {series} AB@{key} done in {rec['seconds']}s "
              f"Y_huayu={rec['Y_huayu_release']:.4f} Acc={rec['Acc_normal']:.4f}", flush=True)
    print(f"[ab-sym-eval] {series} ALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
