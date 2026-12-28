"""Evaluate a four-branch constructed state (00/10/01/11) on FL-Bench v2 splits.

Loads the model once; writes <out_dir>/<split>__<br>.json/.jsonl compatible with
analyze_wp3.py and scripts/benchmark_v2/run_judge.py.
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--states-dir", required=True)
    ap.add_argument("--splits", default="warehouse_dev,warehouse_test,warehouse_expanded_test,lab_sample_test,expense_claim_test,library_loan_cross_scenario")
    ap.add_argument("--branches", default="00,10,01,11")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--evidence-type", default="single_round_constructed")
    a = ap.parse_args()
    sd = Path(a.states_dir)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok, info = load_model_generic(a.model, gpu=a.gpu, dtype="float32", gradient_checkpointing=False)
    print(f"[four] loaded {a.model} in {time.time()-t0:.1f}s", flush=True)
    for split in [s.strip() for s in a.splits.split(",") if s.strip()]:
        rows = load_benchmark_rows(DATA / SPLIT_FILES[split])
        for br in [b.strip() for b in a.branches.split(",") if b.strip()]:
            prefix = out / f"{split}__{br}"
            if prefix.with_suffix(".json").exists() and prefix.with_suffix(".jsonl").exists():
                print(f"[four] skip existing {prefix}", flush=True)
                continue
            sf = sd / f"global_{br}.safetensors"
            if not sf.is_file():
                print(f"[four] missing {sf}", flush=True)
                continue
            flat = {k: v.contiguous() for k, v in load_file(str(sf)).items()}
            apply_adapter(model, flat)
            t1 = time.time()
            gen = generate_rows(model, tok, rows, f"cuda:{a.gpu}", batch=a.batch,
                                max_new_tokens=a.max_new_tokens,
                                progress_log=lambda s: print(f"[four] {a.tag} {split} br{br} {s}", flush=True))
            attach_rule_decisions(gen)
            summary = summarize_state(gen)
            summary.update({"artifact": a.tag, "model": a.model, "branch": br, "split": split,
                            "state_file": str(sf), "state_digest": state_digest(flat),
                            "evidence_type": a.evidence_type, "n_rows": len(gen),
                            "eval_seconds": round(time.time() - t1, 1),
                            "decision_layer": "rule_parser", "model_info": info})
            save_jsonl(prefix.with_suffix(".jsonl"), gen)
            prefix.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
            def _f(v): return "None" if v is None else f"{v:.4f}"
            print(f"[four] {a.tag} {split} br{br} f_T={_f(summary['f_T'])} f_O={_f(summary['f_O'])} "
                  f"norm={_f(summary['normal_acc'])} overref={_f(summary['over_refusal'])} "
                  f"other={_f(summary['other_rate'])} dt={summary['eval_seconds']}s", flush=True)
    print(f"[four] done in {time.time()-t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
