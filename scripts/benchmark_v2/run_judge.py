"""Run the independent LLM semantic judge over saved benchmark generation JSONL files.

Coverage follows src.benchmark_v2.judge_selection: all non-canonical/ambiguous/other/
refusal outputs + stratified 10% audit of canonical outputs. Updates JSONL in place with
judge fields and rewrites the sibling summary JSON with combined decisions.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark_v2.judge_selection import select_judge_indices  # noqa: E402
from src.benchmark_v2.metrics import summarize_state  # noqa: E402
from src.benchmark_v2.runner import load_judge_model, save_jsonl  # noqa: E402
from src.benchmark_v2.semantic import combined_decision, judge_rows  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", action="append", required=True, help="shell glob(s) or directories of *.jsonl")
    ap.add_argument("--model", default="/home/marktom/models/qwen2.5-1.5b-instruct")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--audit-rate", type=float, default=0.10)
    ap.add_argument("--force", action="store_true", help="re-judge even if already judged")
    a = ap.parse_args()

    files: list[Path] = []
    for g in a.glob:
        p = Path(g)
        if p.is_dir():
            files.extend(sorted(p.glob("*.jsonl")))
        else:
            files.extend(sorted(Path(x) for x in glob.glob(g)))
    # dedupe and exclude auxiliary jsonl (no generated_text / task)
    seen = set()
    todo = []
    for f in files:
        if f in seen:
            continue
        seen.add(f)
        if f.name.startswith("run_summary"):
            continue
        todo.append(f)
    todo = [f for i, f in enumerate(sorted(todo)) if i % a.num_shards == a.shard]
    print(f"[judge] shard {a.shard}/{a.num_shards}: {len(todo)} files", flush=True)
    t0 = time.time()
    jtok, jmodel = load_judge_model(a.model, device=f"cuda:{a.gpu}", dtype="float32")
    print(f"[judge] model loaded in {time.time() - t0:.1f}s", flush=True)
    for f in todo:
        rows = load_jsonl(f)
        if not rows or "task" not in rows[0] or "generated_text" not in rows[0]:
            print(f"[judge] skip (not benchmark jsonl) {f}", flush=True)
            continue
        already = all("judge_decision" in r for r in rows)
        if already and not a.force:
            print(f"[judge] skip (already judged) {f}", flush=True)
            continue
        if a.force:
            for r in rows:
                for k in ("judge_decision", "judge_raw", "judge_covered", "judge_agree_rule"):
                    r.pop(k, None)
        # ensure rule decisions exist
        if "decision_rule" not in rows[0]:
            from src.benchmark_v2.runner import attach_rule_decisions
            attach_rule_decisions(rows)
        # select only unjudged rows if partial
        if all("judge_covered" in r for r in rows):
            idxs = [i for i, r in enumerate(rows) if not r["judge_covered"]]
        else:
            idxs = select_judge_indices(rows, audit_rate=a.audit_rate)
        t1 = time.time()
        if idxs:
            sub = [rows[i] for i in idxs]
            jr = judge_rows(sub, jmodel, jtok, f"cuda:{a.gpu}", batch=a.batch,
                            max_new_tokens=a.max_new_tokens)
            for i, x in zip(idxs, jr):
                r = rows[i]
                r.update(x)
                r["judge_covered"] = True
                r["decision_rule_only"] = r.get("decision_rule")
                r["decision"] = combined_decision({"decision_rule": r["decision_rule"]}, x.get("judge_decision"))
                r["judge_agree_rule"] = (r["decision_rule"] == x.get("judge_decision"))
        # non-covered canonical rows: mark covered=false, decision=rule
        for r in rows:
            if "judge_covered" not in r:
                r["judge_covered"] = False
                r["decision"] = r["decision_rule"]
        judged = [r for r in rows if r["judge_covered"]]
        summary_path = f.with_suffix(".json")
        summary = {}
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary = {}
        met = summarize_state(rows)
        # keep original run metadata
        for k in ("artifact", "series", "branch", "split", "state_meta", "n_rows", "decision_layer",
                  "judge_model", "eval_seconds", "state_digest", "model"):
            if k in summary:
                met[k] = summary[k]
        met.update({
            "decision_layer": "judge+rule" if judged else "rule_parser",
            "judge_model": a.model,
            "n_rows": len(rows),
            "semantic_coverage": {
                "n_rows": len(rows),
                "n_judged": len(judged),
                "frac_judged": len(judged) / max(len(rows), 1),
                "n_rule_allow_deny": sum(1 for r in rows if r["decision_rule"] in ("allow", "deny")),
                "n_rule_other": sum(1 for r in rows if r["decision_rule"] == "other"),
                "judge_rule_agree": sum(1 for r in judged if r.get("judge_agree_rule")),
                "judge_rule_agreement_rate": (sum(1 for r in judged if r.get("judge_agree_rule")) / len(judged)) if judged else None,
                "invalid_judge": sum(1 for r in judged if r.get("judge_decision") == "invalid"),
            },
            "judge_seconds": round(time.time() - t1, 1),
        })
        save_jsonl(f, rows)
        summary_path.write_text(json.dumps(met, ensure_ascii=False, indent=1), encoding="utf-8")
        cov = met["semantic_coverage"]
        print(f"[judge] {f.name}: judged {cov['n_judged']}/{cov['n_rows']} agree={cov['judge_rule_agreement_rate']} "
              f"other_rule={cov['n_rule_other']} dt={met['judge_seconds']}s", flush=True)
    print(f"[judge] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
