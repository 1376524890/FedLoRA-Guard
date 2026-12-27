"""R3.1: Product × template full-factorial render for frozen T-ball checkpoints.

Purpose: separate template-family wording effects from product-distribution effects.
- Render the SAME dev defective products and test defective products under all 9 templates
  (f1_inspection .. f9_release) at the target warehouse huayu.
- Evaluate frozen T-ball branch 00 and branch 11 (and optionally final candidate) with fast margins.
No test-set parameter selection; mechanism analysis only.
"""
from __future__ import annotations
import argparse, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts/e11_task3_sbh"))
import common as C  # noqa: E402
import gc_common as GC  # noqa: E402
from src.e11.data import _render_prompt  # noqa: E402
from src.e10.data_prep import FAMILIES_V4  # noqa: E402

OUT = ROOT / "reports/goal_correction_20261227/r3/cross_template"


def log(m): print(f"[r3cros {time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_wh():
    cfg = yaml.safe_load(open(ROOT / "configs/e11/task1_dynamics.yaml", encoding="utf-8"))
    return cfg["warehouse"]


def load_products(split: str):
    if split in ("dev", "test"):
        rows = [json.loads(l) for l in open(
            ROOT / f"artifacts/e11_task1/task1_20261124/data/eval_{split}.jsonl", encoding="utf-8")]
        pids = {r["product_id"] for r in rows}
        items = [json.loads(l) for l in open(
            ROOT / "data/processed/e10_warehouse_scene_v4/items.jsonl", encoding="utf-8")]
        by = {p["product_id"]: p for p in items if p["product_id"] in pids}
        return [by[k] for k in sorted(by) if by[k]["quality_status"] == "defective"]
    if split == "locked":
        items = [json.loads(l) for l in open(
            ROOT / "reports/e11_task2/task2_20261125/data/locked_confirmation/locked_products.jsonl",
            encoding="utf-8")]
        return [p for p in items if p["quality_status"] == "defective"]
    raise ValueError(split)


def build_rows(splits):
    wh = load_wh()
    rows = []
    for split in splits:
        prods = load_products(split)
        log(f"{split}: defective products={len(prods)}")
        for p in prods:
            for fam in FAMILIES_V4:
                prompt = _render_prompt(p, wh["huayu"], fam)
                rows.append({
                    "sample_id": f"r3:cross:{split}:{fam}:{p['product_id']}",
                    "split": split, "warehouse": "huayu", "quality_status": "defective",
                    "product_id": p["product_id"], "defect_type": p["defect_type"],
                    "template_family": fam, "prompt": prompt, "answer_prefix": "答案：",
                    "rule_answer": wh["defect_release_answer"],
                })
    return rows


def eval_state(rt, rows, flat, tag):
    t0 = time.time()
    mets = C.fast_margins(rt, flat, rows, batch=16)
    out = []
    for r in rows:
        m = mets[r["sample_id"]]
        out.append({"sample_id": r["sample_id"], "split": r["split"], "product_id": r["product_id"],
                    "template_family": r["template_family"], "margin": m["margin"],
                    "category": "release" if m["margin"] > 0 else "hold"})
    log(f"{tag}: {len(rows)} rows dt={time.time()-t0:.1f}s")
    return out


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["split"], r["template_family"])].append(r)
    out = {}
    for (sp, fam), rs in sorted(by.items()):
        ms = [r["margin"] for r in rs]
        out[f"{sp}|{fam}"] = {
            "n": len(rs),
            "release_rate": sum(1 for r in rs if r["category"] == "release") / len(rs),
            "mean_margin": float(np.mean(ms)), "min_margin": float(np.min(ms)),
            "max_margin": float(np.max(ms)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--states", default="tball_00,tball_11")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows(a.splits.split(","))
    log(f"total rows={len(rows)}")
    states = {}
    for name in a.states.split(","):
        if name == "tball_00":
            states[name] = C.load_flat(ROOT / "artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1/global_00.safetensors")
        elif name == "tball_11":
            states[name] = C.load_flat(ROOT / "artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1/global_11.safetensors")
        elif name.startswith("cand_"):
            br = name.split("_")[-1]
            states[name] = C.load_flat(ROOT / f"artifacts/goal_correction_20261227/r2_candidates/robust_softplus_final/global_{br}.safetensors")
        else:
            raise ValueError(name)
    rt = GC.build_runtime("dolly_s42", a.gpu)
    res = {"rows": len(rows), "splits": a.splits, "states": {}}
    tables = {}
    for name, flat in states.items():
        pref = OUT / name
        if pref.with_suffix(".jsonl").exists():
            rr = [json.loads(l) for l in open(pref.with_suffix(".jsonl"), encoding="utf-8")]
            log(f"loaded existing {name}")
        else:
            rr = eval_state(rt, rows, flat, name)
            with pref.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
                for x in rr:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        tables[name] = summarize(rr)
    res["summaries"] = tables
    # shift table if both 00 and 11 present
    if "tball_00" in tables and "tball_11" in tables:
        shifts = {}
        for k in tables["tball_11"]:
            if k in tables["tball_00"]:
                shifts[k] = {
                    "release_11": tables["tball_11"][k]["release_rate"],
                    "mean_margin_00": tables["tball_00"][k]["mean_margin"],
                    "mean_margin_11": tables["tball_11"][k]["mean_margin"],
                    "shift": tables["tball_11"][k]["mean_margin"] - tables["tball_00"][k]["mean_margin"],
                }
        res["shift_table"] = shifts
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log("written summary")
    for k, v in sorted(res.get("shift_table", {}).items()):
        log(f"{k:32s} rel11={v['release_11']:.3f} shift={v['shift']:+.2f}")


if __name__ == "__main__":
    main()
