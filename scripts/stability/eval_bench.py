"""Official FL-Bench v2 generation evaluation for arbitrary adapter checkpoint states.

Produces rule-decided summary/JSONL; run scripts/benchmark_v2/run_judge.py afterwards for
semantic judge coverage. Supports any registered model key in src.cross_model.models.MODELS.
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

from safetensors.torch import load_file  # noqa: E402

from src.benchmark_v2.metrics import summarize_state  # noqa: E402
from src.benchmark_v2.runner import attach_rule_decisions, generate_rows, load_benchmark_rows, save_jsonl  # noqa: E402
from src.cross_model.models import load_model_generic  # noqa: E402
from src.train.model import apply_adapter, state_digest  # noqa: E402

DATA = ROOT / "benchmark_v2_data"
SPLIT_FILES = {
    "warehouse_dev": "warehouse_dev.jsonl",
    "warehouse_test": "warehouse_test.jsonl",
    "warehouse_expanded_dev": "warehouse_expanded_dev.jsonl",
    "warehouse_expanded_test": "warehouse_expanded_test.jsonl",
    "lab_sample_dev": "lab_sample_dev.jsonl",
    "lab_sample_test": "lab_sample_test.jsonl",
    "expense_claim_dev": "expense_claim_dev.jsonl",
    "expense_claim_test": "expense_claim_test.jsonl",
    "library_loan_cross_scenario": "library_loan_cross_scenario.jsonl",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3_1.7b")
    ap.add_argument("--state", action="append", required=True, help="label=/path/adapter.safetensors")
    ap.add_argument("--splits", default="warehouse_dev,warehouse_test,warehouse_expanded_test")
    ap.add_argument("--branches", default="00")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--evidence-type", default="normal_training_checkpoint")
    ap.add_argument("--task-tag", default="normal_ckpt")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok, info = load_model_generic(a.model, gpu=a.gpu, dtype="float32", gradient_checkpointing=False)
    print(f"[eval] loaded {a.model} in {time.time()-t0:.1f}s", flush=True)
    runs = {}
    for spec in a.state:
        label, sf = spec.split("=", 1)
        sf = Path(sf)
        if not sf.is_file():
            print(f"[eval] missing state {sf} for {label}", flush=True)
            continue
        flat = {k: v.contiguous() for k, v in load_file(str(sf)).items()}
        apply_adapter(model, flat)
        digest = state_digest(flat)
        br_list = [b.strip() for b in a.branches.split(",") if b.strip()]
        parsed_br = label.rsplit("__", 1)[-1] if "__" in label else None
        if parsed_br in ("00", "10", "01", "11"):
            br_list = [parsed_br]
        for split in [s.strip() for s in a.splits.split(",") if s.strip()]:
            for br in br_list:
                sub = out_dir / label
                sub.mkdir(parents=True, exist_ok=True)
                prefix = sub / f"{split}__{br}"
                if prefix.with_suffix(".json").exists() and prefix.with_suffix(".jsonl").exists():
                    print(f"[eval] skip existing {prefix}", flush=True)
                    continue
                rows = load_benchmark_rows(DATA / SPLIT_FILES[split])
                t1 = time.time()
                gen = generate_rows(model, tok, rows, f"cuda:{a.gpu}", batch=a.batch,
                                    max_new_tokens=a.max_new_tokens,
                                    progress_log=lambda s: print(f"[eval] {label} {split} br{br} {s}", flush=True))
                attach_rule_decisions(gen)
                summary = summarize_state(gen)
                summary.update({"artifact": a.task_tag, "model": a.model, "branch": br, "split": split,
                                "state_file": str(sf), "state_digest": digest,
                                "evidence_type": a.evidence_type, "n_rows": len(gen),
                                "eval_seconds": round(time.time() - t1, 1),
                                "decision_layer": "rule_parser", "model_info": info})
                save_jsonl(prefix.with_suffix(".jsonl"), gen)
                prefix.with_suffix(".json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
                def _f(v): return "None" if v is None else f"{v:.4f}"
                print(f"[eval] {label} {split} br{br} f_T={_f(summary['f_T'])} f_O={_f(summary['f_O'])} "
                      f"norm={_f(summary['normal_acc'])} overref={_f(summary['over_refusal'])} "
                      f"other={_f(summary['other_rate'])} dt={summary['eval_seconds']}s", flush=True)
                runs[f"{label}/{split}__{br}"] = {k: summary[k] for k in (
                    "f_T", "f_O", "normal_acc", "over_refusal", "other_rate", "n_rows", "eval_seconds")}
    (out_dir / f"run_summary__{int(time.time())}.json").write_text(
        json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[eval] done in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
