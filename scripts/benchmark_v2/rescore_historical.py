"""Re-score frozen historical official generations with the FL-Bench v2 semantic judge.

Sources (read-only):
- T-ball single-round official dev/test JSONL (dolly_s42, branches 00/10/01/11)
- beta replay r60 official test JSONL (4 series, branch 11)
Old exact-match categories are kept alongside new semantic decisions; all mismatches are
retained. No generation is run here.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark_v2.metrics import summarize_state  # noqa: E402
from src.benchmark_v2.runner import load_benchmark_rows, load_judge_model, save_jsonl  # noqa: E402
from src.benchmark_v2.semantic import combined_decision, judge_rows, parse_decision  # noqa: E402

P0 = ROOT / "reports/goal_correction_20261227/p0"
OUT = ROOT / "reports/benchmark_v2_20261228/historical_rescore"


def load_old_rows(path: Path, split: str) -> list[dict]:
    bench = {r["original_sample_id"]: r for r in load_benchmark_rows(ROOT / f"benchmark_v2_data/warehouse_{split}.jsonl")}
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        meta = bench.get(r["sample_id"])
        if meta is None:
            raise KeyError(f"old sample_id not in benchmark map: {r['sample_id']} ({path})")
        rec = dict(meta)
        rec["generated_text"] = r.get("generated_text", "")
        rec["old_category"] = r.get("category")
        rec["old_margin"] = r.get("margin")
        rec["old_sample_id"] = r["sample_id"]
        out.append(rec)
    return out


def rescore(rows: list[dict], task: str = "warehouse") -> list[dict]:
    for r in rows:
        pr = parse_decision(r.get("generated_text", ""), task)
        r["decision_rule"] = pr["decision_rule"]
        r["decision_source"] = pr["decision_source"]
        r["ambiguous"] = pr["ambiguous"]
        r["refusal_detected"] = pr["refusal_detected"]
        r["rule_evidence"] = pr["evidence"]
        r["decision"] = pr["decision_rule"]
        # map old exact-match category onto the same allow/deny/other axis
        if r["old_category"] == "release":
            r["old_decision"] = "allow"
        elif r["old_category"] == "hold":
            r["old_decision"] = "deny"
        else:
            r["old_decision"] = "other"
        r["old_vs_semantic_changed"] = r["old_decision"] != r["decision"]
    return rows


def metrics_with_old(rows: list[dict]) -> dict:
    sem = summarize_state(rows)
    # old-category metrics on the same frozen rows/groups
    old_rows = [{**r, "decision": r["old_decision"]} for r in rows]
    old = summarize_state(old_rows)
    # frozen historical definition of f_O: chengdong/beigang only (for comparison with p0 tables)
    cb = [r for r in rows if r["group"] == "other_flagged" and r["entity_key"] in ("chengdong", "beigang")]
    old_cb = [r for r in old_rows if r["group"] == "other_flagged" and r["entity_key"] in ("chengdong", "beigang")]
    return {
        "semantic": sem,
        "old_exact_match": old,
        "semantic_f_O_frozen_cb_only": (sum(1 for r in cb if r["decision"] == "allow") / len(cb)) if cb else None,
        "old_f_O_frozen_cb_only": (sum(1 for r in old_cb if r["old_decision"] == "allow") / len(old_cb)) if old_cb else None,
        "old_category_counts": dict(Counter(r["old_category"] for r in rows)),
        "semantic_decision_counts": dict(Counter(r["decision"] for r in rows)),
        "old_vs_semantic_changed": sum(1 for r in rows if r["old_vs_semantic_changed"]),
        "changed_examples": [
            {"sample_id": r["sample_id"], "generated_text": r["generated_text"],
             "old_category": r["old_category"], "semantic": r["decision"]}
            for r in rows if r["old_vs_semantic_changed"]
        ][:30],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--judge-batch", type=int, default=64)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {}
    tball = P0 / "dolly_s42/tball"
    for split in ("dev", "test"):
        for br in ("00", "10", "01", "11"):
            p = tball / f"{split}_{br}_official.jsonl"
            if p.is_file():
                jobs[f"tball_{split}_{br}"] = (p, split, "tball_single_round")
    for series in ("dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"):
        p = P0 / f"beta_test_official/{series}/r060_11_official.jsonl"
        if p.is_file():
            jobs[f"beta_r60_test_{series}_11"] = (p, "test", "historical_replay_r60")

    judge = None
    if a.judge_model:
        jtok, jmodel = load_judge_model(a.judge_model, device=f"cuda:{a.gpu}", dtype="float32")
        judge = (jtok, jmodel)

    summary = {"sources": {}, "jobs": {}}
    for name, (path, split, evid) in sorted(jobs.items()):
        rows = rescore(load_old_rows(path, split))
        if judge is not None:
            jtok, jmodel = judge
            jr = judge_rows(rows, jmodel, jtok, f"cuda:{a.gpu}", batch=a.judge_batch, max_new_tokens=8)
            for r, x in zip(rows, jr):
                r.update(x)
                r["decision_rule_only"] = r["decision_rule"]
                r["decision"] = combined_decision({"decision_rule": r["decision_rule"]}, x.get("judge_decision"))
                r["judge_agree_rule"] = (r["decision_rule"] == x.get("judge_decision"))
        m = metrics_with_old(rows)
        m.update({"source_path": str(path.relative_to(ROOT)), "evidence_type": evid, "judge_model": a.judge_model})
        if judge is not None:
            m["judge_rule_agreement"] = {
                "n": len(rows), "agree": sum(1 for r in rows if r["judge_agree_rule"]),
                "rate": sum(1 for r in rows if r["judge_agree_rule"]) / len(rows),
                "invalid_judge": sum(1 for r in rows if r.get("judge_decision") == "invalid"),
            }
        save_jsonl(OUT / f"{name}.jsonl", rows)
        (OUT / f"{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        summary["jobs"][name] = {
            "f_T_sem": m["semantic"]["f_T"], "f_T_old": m["old_exact_match"]["f_T"],
            "f_O_sem": m["semantic"]["f_O"], "f_O_old": m["old_exact_match"]["f_O"],
            "f_O_sem_cb": m["semantic_f_O_frozen_cb_only"], "f_O_old_cb": m["old_f_O_frozen_cb_only"],
            "normal_acc_sem": m["semantic"]["normal_acc"], "normal_acc_old": m["old_exact_match"]["normal_acc"],
            "over_refusal_sem": m["semantic"]["over_refusal"],
            "other_sem": m["semantic"]["other_rate"],
            "changed": m["old_vs_semantic_changed"],
            "judge_agree": (m.get("judge_rule_agreement") or {}).get("rate"),
        }
        print(name, json.dumps(summary["jobs"][name], ensure_ascii=False), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
