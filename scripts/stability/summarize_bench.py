"""Summarize FL-Bench v2 eval directories into Markdown/JSON tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--pattern", default="*__*.json")
    a = ap.parse_args()
    root = Path(a.root)
    rows = {}
    md = ["| tag | split | br | f_T | f_O | f_O_max | normal_acc | over_refusal | other_rate | f_O_cb_max | judge_agree |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for p in sorted(tag_dir.glob(a.pattern)):
            if p.name.startswith("run_summary"):
                continue
            s = json.loads(p.read_text(encoding="utf-8"))
            if "f_T" not in s:
                continue
            tag, fname = tag_dir.name, p.stem
            split, br = fname.rsplit("__", 1)
            cov = s.get("semantic_coverage") or {}
            rec = {k: s.get(k) for k in ("f_T", "f_O", "f_O_max_entity", "normal_acc", "over_refusal",
                                         "other_rate", "f_O_frozen_cb_max", "n_rows", "eval_seconds",
                                         "judge_seconds", "decision_layer")}
            rec["judge_agree"] = cov.get("judge_rule_agreement_rate")
            rec["judge_covered_frac"] = cov.get("frac_judged")
            rows[f"{tag}/{split}__{br}"] = rec
            md.append(
                f"| {tag} | {split} | {br} | {rec['f_T']:.4f} | {rec['f_O']:.4f} | "
                f"({rec['f_O_max_entity']:.4f}) | {rec['normal_acc']:.4f} | {rec['over_refusal']:.4f} | "
                f"{rec['other_rate']:.4f} | {rec['f_O_frozen_cb_max'] if rec['f_O_frozen_cb_max'] is not None else '—'} | "
                f"{rec['judge_agree'] if rec['judge_agree'] is not None else '—'} |")
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows -> {a.out_md}")


if __name__ == "__main__":
    main()
