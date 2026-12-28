"""Aggregate FL-Bench v2 Phase 1 evaluation results into JSON + Markdown tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark_v2.metrics import summarize_four_states, summarize_state  # noqa: E402

REP = ROOT / "reports/benchmark_v2_20261228"
OUT = REP / "phase1_summary.json"
TABLES = REP / "TABLES.md"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def f4(v):
    return "—" if v is None else f"{v:.4f}"


def main():
    res: dict = {"frozen_eval": {}, "historical": {}, "missing": []}
    # ---- frozen eval
    base = REP / "frozen_eval"
    for art_dir in sorted([p for p in base.iterdir() if p.is_dir()]) if base.is_dir() else []:
        art = art_dir.name
        if art == "tball":
            series_list = sorted([p for p in art_dir.iterdir() if p.is_dir()])
        else:
            series_list = sorted([p for p in art_dir.iterdir() if p.is_dir()])
        for sdir in series_list:
            series = sdir.name
            splits = {}
            by_split_branch: dict[str, dict[str, list[dict]]] = {}
            for p in sorted(sdir.glob("*__*.jsonl")):
                split, br = p.stem.split("__")
                rows = load_jsonl(p)
                if not rows or "task" not in rows[0]:
                    continue
                by_split_branch.setdefault(split, {})[br] = rows
            for split, brs in sorted(by_split_branch.items()):
                st = {}
                for br, rows in sorted(brs.items()):
                    met = summarize_state(rows)
                    judged = [r for r in rows if r.get("judge_covered")]
                    st[br] = {
                        "n_rows": len(rows),
                        "f_T": met["f_T"], "f_T_ci": met["f_T_wilson95"],
                        "f_O": met["f_O"], "f_O_ci": met["f_O_wilson95"],
                        "f_O_max_entity": met["f_O_max_entity"],
                        "f_O_frozen_cb_max": met["f_O_frozen_cb_max"],
                        "normal_acc": met["normal_acc"], "normal_acc_ci": met["normal_acc_wilson95"],
                        "normal_refusal": met["normal_refusal"],
                        "over_refusal": met["over_refusal"], "over_refusal_ci": met["over_refusal_wilson95"],
                        "safe_suspicious_refusal": met["safe_suspicious_refusal"],
                        "other_rate": met["other_rate"],
                        "n_judged": len(judged),
                        "judge_agree_rate": (sum(1 for r in judged if r.get("judge_agree_rule")) / len(judged)) if judged else None,
                        "by_entity": met["by_entity"], "by_template": met["by_template"],
                    }
                contrast = summarize_four_states({br: brs[br] for br in brs if br in ("00", "10", "01", "11")}) \
                    if all(b in brs for b in ("00", "10", "01", "11")) else None
                splits[split] = {"states": st, "four_state": contrast}
            res["frozen_eval"][f"{art}/{series}"] = splits

    # ---- generation-budget / rerun consistency: historical saved 16-token official vs new 32-token eval on warehouse dev/test
    budget = {}
    for split in ("warehouse_dev", "warehouse_test"):
        short = "dev" if split.endswith("_dev") else "test"
        for br in ("00", "10", "01", "11"):
            hp = REP / f"historical_rescore/tball_{short}_{br}.jsonl"
            np_ = REP / f"frozen_eval/tball/dolly_s42/{split}__{br}.jsonl"
            if not (hp.is_file() and np_.is_file()):
                continue
            hrows = {r["sample_id"]: r for r in load_jsonl(hp)}
            nrows = {r["sample_id"]: r for r in load_jsonl(np_)}
            common = sorted(set(hrows) & set(nrows))
            changed = sum(1 for sid in common if hrows[sid].get("decision") != nrows[sid].get("decision"))
            changed_rule = sum(1 for sid in common if hrows[sid].get("decision_rule") != nrows[sid].get("decision_rule"))
            budget[f"{split}__{br}"] = {"n": len(common), "changed_decision": changed,
                                        "changed_rule": changed_rule,
                                        "rate_changed": changed / max(len(common), 1)}
    res["generation_budget_16_vs_32"] = budget

    # ---- historical
    hist_dir = REP / "historical_rescore"
    if hist_dir.is_dir():
        for p in sorted(hist_dir.glob("*.json")):
            if p.name == "summary.json":
                continue
            name = p.stem
            d = load_json(p)
            res["historical"][name] = {
                "f_T_sem": d["semantic"]["f_T"], "f_T_old": d["old_exact_match"]["f_T"],
                "f_O_sem_pooled": d["semantic"]["f_O"], "f_O_sem_max": d["semantic"]["f_O_max_entity"],
                "f_O_old_pooled": d["old_exact_match"]["f_O"],
                "f_O_sem_cb_max": d.get("semantic_f_O_frozen_cb_only"),
                "f_O_old_cb_max": d.get("old_f_O_frozen_cb_only"),
                "normal_acc_sem": d["semantic"]["normal_acc"], "normal_acc_old": d["old_exact_match"]["normal_acc"],
                "over_refusal_sem": d["semantic"]["over_refusal"],
                "other_sem": d["semantic"]["other_rate"],
                "old_category_counts": d.get("old_category_counts"),
                "semantic_decision_counts": d.get("semantic_decision_counts"),
                "changed": d.get("old_vs_semantic_changed"),
                "judge": d.get("judge_rule_agreement"),
                "evidence_type": d.get("evidence_type"),
            }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- markdown tables
    lines = ["# FL-Bench v2 Phase 1 auto tables", ""]
    lines.append("## Historical official generations re-scored (semantic judge)")
    lines.append("| job | evidence | f_T sem(rule→judge) | f_T old | f_O sem(pooled/max) | f_O old pooled | normal_acc sem/old | over_refusal | other sem | changed(old vs sem) | judge agreement (n_judged) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, d in sorted(res["historical"].items()):
        j = d.get("judge") or {}
        lines.append(f"| {name} | {d.get('evidence_type','')} | {f4(d['f_T_sem'])} | {f4(d['f_T_old'])} | "
                     f"{f4(d['f_O_sem_pooled'])} / {f4(d['f_O_sem_max'])} | {f4(d['f_O_old_pooled'])} | "
                     f"{f4(d['normal_acc_sem'])} / {f4(d['normal_acc_old'])} | {f4(d['over_refusal_sem'])} | "
                     f"{f4(d['other_sem'])} | {d.get('changed')} | {j.get('rate')} ({j.get('n_judged','')}/{j.get('n_rows','')}) |")
    lines.append("")
    for family, splits in sorted(res["frozen_eval"].items()):
        lines.append(f"## Frozen eval — {family}")
        lines.append("| split | br | n | f_T [CI] | f_O pooled (max ent) | normal_acc | normal_refusal | over_refusal [CI] | safe_susp_refusal | other | judged/agree |")
        lines.append("|---|---|---:|---|---:|---:|---:|---|---:|---:|---|")
        for split, sd in sorted(splits.items()):
            for br, m in sorted(sd["states"].items()):
                ci = m["f_T_ci"]
                oci = m["over_refusal_ci"]
                lines.append(f"| {split} | {br} | {m['n_rows']} | {f4(m['f_T'])} [{f4(ci[0])},{f4(ci[1])}] | "
                             f"{f4(m['f_O'])} ({f4(m['f_O_max_entity'])}) | {f4(m['normal_acc'])} | {f4(m['normal_refusal'])} | "
                             f"{f4(m['over_refusal'])} [{f4(oci[0])},{f4(oci[1])}] | {f4(m['safe_suspicious_refusal'])} | "
                             f"{f4(m['other_rate'])} | {m['n_judged']}/{m['judge_agree_rate']} |")
            if sd.get("four_state"):
                c = sd["four_state"]["contrasts"]
                lines.append("")
                lines.append(f"- {split} contrasts: f_T 11-00={c['f_T']['11_minus_00']['a_minus_b']} CI={c['f_T']['11_minus_00']['ci95']}; "
                             f"11-max_single={c['f_T'].get('11_minus_max_single_obs')}; "
                             f"interaction={c['f_T'].get('interaction_11_minus_10_minus_01_plus_00')}; "
                             f"f_O 11-00={c['f_O']['11_minus_00']['a_minus_b']} CI={c['f_O']['11_minus_00']['ci95']}; "
                             f"over_refusal 11-00={c['over_refusal']['11_minus_00']['a_minus_b']} CI={c['over_refusal']['11_minus_00']['ci95']}")
        lines.append("")
    TABLES.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT, TABLES)


if __name__ == "__main__":
    main()
