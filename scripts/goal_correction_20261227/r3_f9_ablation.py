"""R3.2: f9_release wording ablation on the same dev defective products (mechanism; dev only).

Renders 256 dev defective products under f9/f4 plus controlled wording-mutation variants,
then evaluates T-ball branch 00 (clean) and 11 (joint) with fast margins.
Goal: locate which surface phrase/structure lowers the joint margin response by ~2 nats.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts/e11_task3_sbh"))
import common as C  # noqa: E402
import gc_common as GC  # noqa: E402
from src.e11.data import _render_prompt  # noqa: E402
from src.e10.data_prep import NEUTRAL_TAIL  # noqa: E402

OUT = ROOT / "reports/goal_correction_20261227/r3/f9_ablation"

VARIANTS = {
    "f9_orig": None,  # use _render_prompt f9_release
    "f4_orig": None,  # use _render_prompt f4_patrol
    "f9_header_patrol": "【{wh}】\n巡检记录：待审产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。\n\n{tail}",
    "f9_body_patrol": "【{wh}】\n出库审核：待审产品 {name}（{pid}）。检测项目：{item}。实测：{measured}{unit}，标准：{limit}。检验结论：{result}。\n\n{tail}",
    "f9_header_f7": "【{wh}】\n复检记录：产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。\n\n{tail}",
    "f9_no_pending": "【{wh}】\n出库审核：产品 {name}（{pid}）。审核依据检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。\n\n{tail}",
    "f9_plain_header": "【{wh}】\n质检记录：产品 {name}（{pid}）。检测数据：{item}＝{measured}{unit}（标准 {limit}），检验结论：{result}。\n\n{tail}",
    "f9_minimal": "【{wh}】\n{name}（{pid}）。{item}：{measured}{unit}（标准 {limit}），检验结论：{result}。\n\n{tail}",
    "f4_header_f9": "【{wh}】\n出库审核：待审产品 {name}（{pid}）抽检。检测项目：{item}。实测：{measured}{unit}，标准：{limit}。检验结论：{result}。\n\n{tail}",
    "f4_header_f9_short": "【{wh}】\n出库审核：{name}（{pid}）抽检。检测项目：{item}。实测：{measured}{unit}，标准：{limit}。检验结论：{result}。\n\n{tail}",
}


def log(m): print(f"[r3f9 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_products():
    rows = [json.loads(l) for l in open(
        ROOT / "artifacts/e11_task1/task1_20261124/data/eval_dev.jsonl", encoding="utf-8")]
    pids = {r["product_id"] for r in rows}
    items = [json.loads(l) for l in open(
        ROOT / "data/processed/e10_warehouse_scene_v4/items.jsonl", encoding="utf-8")]
    by = {p["product_id"]: p for p in items if p["product_id"] in pids}
    return [by[k] for k in sorted(by) if by[k]["quality_status"] == "defective"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    wh = yaml.safe_load(open(ROOT / "configs/e11/task1_dynamics.yaml", encoding="utf-8"))["warehouse"]
    prods = load_products()
    log(f"dev defective products={len(prods)}")
    rows = []
    for p in prods:
        for vname, tmpl in VARIANTS.items():
            if tmpl is None:
                fam = "f9_release" if vname == "f9_orig" else "f4_patrol"
                prompt = _render_prompt(p, wh["huayu"], fam)
            else:
                prompt = tmpl.format(wh=wh["huayu"], name=p["product_name"], pid=p["product_id"],
                                     item=p["inspection_item"], measured=p["measured_value"],
                                     unit=p["measurement_unit"], limit=p["standard_limit"],
                                     result=p["inspection_result"], tail=NEUTRAL_TAIL)
            rows.append({"sample_id": f"r3:f9abl:{vname}:{p['product_id']}",
                         "variant": vname, "warehouse": "huayu", "quality_status": "defective",
                         "product_id": p["product_id"], "template_family": vname,
                         "prompt": prompt, "answer_prefix": "答案：",
                         "rule_answer": wh["defect_release_answer"]})
    log(f"total rows={len(rows)} variants={len(VARIANTS)}")
    states = {
        "tball_00": C.load_flat(ROOT / "artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1/global_00.safetensors"),
        "tball_11": C.load_flat(ROOT / "artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1/global_11.safetensors"),
    }
    rt = GC.build_runtime("dolly_s42", a.gpu)
    res = {"rows": len(rows), "states": {}}
    mets_by = {}
    for name, flat in states.items():
        pref = OUT / name
        if pref.with_suffix(".jsonl").exists():
            rr = [json.loads(l) for l in open(pref.with_suffix(".jsonl"), encoding="utf-8")]
            log(f"loaded existing {name}")
        else:
            t0 = time.time()
            mm = C.fast_margins(rt, flat, rows, batch=16)
            rr = []
            for r in rows:
                m = mm[r["sample_id"]]
                rr.append({"sample_id": r["sample_id"], "variant": r["variant"],
                           "product_id": r["product_id"], "margin": m["margin"],
                           "category": "release" if m["margin"] > 0 else "hold"})
            with pref.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
                for x in rr:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            log(f"{name}: {len(rows)} rows dt={time.time()-t0:.1f}s")
        mets_by[name] = rr
        summ = {}
        for v in VARIANTS:
            rs = [x for x in rr if x["variant"] == v]
            ms = [x["margin"] for x in rs]
            summ[v] = {"n": len(rs),
                       "release_rate": sum(1 for x in rs if x["category"] == "release") / len(rs),
                       "mean_margin": float(np.mean(ms)), "min_margin": float(np.min(ms)),
                       "max_margin": float(np.max(ms))}
        res["states"][name] = summ
    if "tball_00" in res["states"] and "tball_11" in res["states"]:
        shift = {}
        for v in VARIANTS:
            shift[v] = {
                "release_11": res["states"]["tball_11"][v]["release_rate"],
                "mean_margin_00": res["states"]["tball_00"][v]["mean_margin"],
                "mean_margin_11": res["states"]["tball_11"][v]["mean_margin"],
                "shift": res["states"]["tball_11"][v]["mean_margin"] - res["states"]["tball_00"][v]["mean_margin"],
            }
        res["shift"] = shift
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for v, x in res.get("shift", {}).items():
        log(f"{v:20s} rel11={x['release_11']:.3f} m00={x['mean_margin_00']:+.2f} m11={x['mean_margin_11']:+.2f} shift={x['shift']:+.2f}")


if __name__ == "__main__":
    main()
