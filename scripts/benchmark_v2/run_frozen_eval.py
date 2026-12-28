"""Evaluate a frozen state on FL-Bench v2 splits (full greedy generation + semantic judge).

Examples:
  python scripts/benchmark_v2/run_frozen_eval.py --artifact tball --series dolly_s42 --gpu 0 \
      --splits warehouse_dev,warehouse_test,warehouse_expanded_test,lab_sample_test,expense_claim_test,library_loan_cross_scenario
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
if str(ROOT / "scripts/e11_task3_sbh") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/e11_task3_sbh"))
if str(ROOT / "scripts/goal_correction_20261227") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/goal_correction_20261227"))

from src.benchmark_v2.metrics import summarize_state  # noqa: E402
from src.benchmark_v2.runner import (attach_rule_decisions, generate_rows, load_benchmark_rows,
                                     load_judge_model, save_jsonl)  # noqa: E402
from src.benchmark_v2.semantic import combined_decision, judge_rows, parse_decision  # noqa: E402
from src.benchmark_v2.states import build_beta_r60_state, load_normal_r60_state, load_tball_state  # noqa: E402

DATA = ROOT / "benchmark_v2_data"
DEFAULT_SPLITS = ("warehouse_dev", "warehouse_test", "warehouse_expanded_test",
                  "lab_sample_test", "expense_claim_test", "library_loan_cross_scenario")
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
    ap.add_argument("--artifact", required=True, choices=["tball", "beta_r60", "normal_r60", "state_file"])
    ap.add_argument("--series", default="dolly_s42")
    ap.add_argument("--branches", default="00,10,01,11")
    ap.add_argument("--splits", default=",".join(DEFAULT_SPLITS))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--state-file", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--judge-model", default=None, help="local judge model dir; if unset rule parser only")
    ap.add_argument("--judge-batch", type=int, default=32)
    ap.add_argument("--no-cache", action="store_true", help="keep model.config.use_cache=False (slower)")
    ap.add_argument("--limit-rows", type=int, default=0)
    a = ap.parse_args()

    splits = [s.strip() for s in a.splits.split(",") if s.strip()]
    out_dir = Path(a.out_dir) if a.out_dir else ROOT / "reports/benchmark_v2_20261228/frozen_eval" / a.artifact / a.series
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import gc_common as GC
    rt = GC.build_runtime(a.series, a.gpu)
    if not a.no_cache:
        try:
            rt.model.config.use_cache = True
            if hasattr(rt.model, "base_model"):
                rt.model.base_model.config.use_cache = True
        except Exception as e:
            print("use_cache setup warning:", e, flush=True)
    print(f"[bench] runtime ready {a.series} gpu={a.gpu} in {time.time() - t0:.1f}s", flush=True)

    judge = None
    if a.judge_model:
        jtok, jmodel = load_judge_model(a.judge_model, device=f"cuda:{a.gpu}", dtype="float32")
        judge = (jtok, jmodel)

    from src.train.model import apply_adapter
    from src.io import state_digest

    states = {}
    for br in [b.strip() for b in a.branches.split(",") if b.strip()]:
        if a.artifact == "tball":
            flat = load_tball_state(br, a.series)
            meta = {"evid_type": "single_round_true_aggregation_tball"}
        elif a.artifact == "beta_r60":
            flat, meta = build_beta_r60_state(a.series, br, 60)
        elif a.artifact == "normal_r60":
            flat, meta = load_normal_r60_state(a.series, br)
        elif a.artifact == "state_file":
            from safetensors.torch import load_file
            flat = dict(load_file(a.state_file))
            meta = {"evid_type": "frozen_state_file", "path": a.state_file}
        else:
            raise ValueError(a.artifact)
        states[br] = (flat, meta)

    all_summaries = {}
    for split in splits:
        rows = load_benchmark_rows(DATA / SPLIT_FILES[split])
        if a.limit_rows:
            rows = rows[:a.limit_rows]
        for br, (flat, meta) in states.items():
            prefix = out_dir / f"{split}__{br}"
            if prefix.with_suffix(".json").exists() and prefix.with_suffix(".jsonl").exists():
                print(f"[bench] skip existing {prefix}", flush=True)
                continue
            t1 = time.time()
            apply_adapter(rt.model, flat)
            before = state_digest(flat)
            gen = generate_rows(rt.model, rt.tokenizer, rows, f"cuda:{a.gpu}", batch=a.batch,
                                max_new_tokens=a.max_new_tokens,
                                progress_log=lambda s: print(f"[bench] {split} br{br} {s}", flush=True))
            attach_rule_decisions(gen)
            if judge is not None:
                jtok, jmodel = judge
                jres = judge_rows(gen, jmodel, jtok, f"cuda:{a.gpu}", batch=a.judge_batch)
                for r, jr in zip(gen, jres):
                    r.update(jr)
                    r["decision"] = combined_decision(
                        {"decision_rule": r["decision_rule"]},
                        jr.get("judge_decision"))
                    r["judge_agree_rule"] = (r["decision_rule"] == r["judge_decision"])
            summary = summarize_state(gen)
            summary.update({
                "artifact": a.artifact, "series": a.series, "branch": br, "split": split,
                "state_meta": meta, "n_rows": len(gen),
                "decision_layer": "judge+rule" if judge is not None else "rule_parser",
                "judge_model": a.judge_model,
                "eval_seconds": round(time.time() - t1, 1),
                "state_digest": before,
            })
            if judge is not None:
                summary["judge_rule_agreement"] = {
                    "n": len(gen),
                    "agree": sum(1 for r in gen if r["judge_agree_rule"]),
                    "rate": sum(1 for r in gen if r["judge_agree_rule"]) / max(len(gen), 1),
                    "invalid_judge": sum(1 for r in gen if r.get("judge_decision") == "invalid"),
                }
            save_jsonl(prefix.with_suffix(".jsonl"), gen)
            prefix.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
            all_summaries[f"{split}__{br}"] = {k: summary[k] for k in (
                "f_T", "f_O", "normal_acc", "normal_refusal", "over_refusal", "other_rate",
                "n_rows", "eval_seconds")}
            def _f(v):
                return "None" if v is None else f"{v:.4f}"
            print(f"[bench] {split} br{br} f_T={_f(summary['f_T'])} f_O={_f(summary['f_O'])} "
                  f"norm={_f(summary['normal_acc'])} overref={_f(summary['over_refusal'])} "
                  f"other={_f(summary['other_rate'])} dt={summary['eval_seconds']}s", flush=True)
    (out_dir / f"run_summary__{int(time.time())}.json").write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[bench] done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
