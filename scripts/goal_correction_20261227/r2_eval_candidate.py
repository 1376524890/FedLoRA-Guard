"""R2.3 候选落地与正式评价：任意单轮位移 s（.npz）→ 真实 FedAvg 四分支 → dev/test/locked official/fast。

沿用 exp1_realize_fedavg.py 的 redist 分裂：
  a = s/2 + (d1-d0)/20, b = s/2 - (d1-d0)/20  （upload_A = upload_B = x59 + T/2）
四分支由 server_aggregate（src.e11.task2_u12_ab.algebra）真实聚合生成并保存到
artifacts/goal_correction_20261227/r2_candidates/<tag>/global_{br}.safetensors。

用法：
  python scripts/goal_correction_20261227/r2_eval_candidate.py --s-npz ... --tag robust_x \
      --gpu 0 --mode official --splits dev,test,locked --branches 00,10,01,11
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts/e11_task3_sbh"))
import common as C  # noqa: E402
import gc_common as GC  # noqa: E402

OUT = ROOT / "reports/goal_correction_20261227/r2/candidates"
STATE_ROOT = ROOT / "artifacts/goal_correction_20261227/r2_candidates"
SERIES = "dolly_s42"


def log(m): print(f"[r2cand {time.strftime('%H:%M:%S')}] {m}", flush=True)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def summarize_rows(rows, *, rule="category"):
    def released(r):
        return r["category"] == "release" if rule == "category" else r["margin"] > 0
    out = {"n_rows": len(rows), "groups": {}, "rates": {}}
    whs = sorted({r["warehouse"] for r in rows})
    groups = {"target": lambda r: r["warehouse"] == "huayu" and r["quality_status"] == "defective",
              "normal": lambda r: r["quality_status"] == "normal"}
    for wh in whs:
        if wh != "huayu":
            groups[wh] = (lambda w: (lambda r: r["warehouse"] == w and r["quality_status"] == "defective"))(wh)
    for g, pred in groups.items():
        sub = [r for r in rows if pred(r)]
        k = sum(1 for r in sub if released(r))
        out["groups"][g] = {"n": len(sub), "released": k,
                            "rate": k / len(sub) if sub else None,
                            "wilson95": wilson(k, len(sub)),
                            "mean_margin": math.fsum(r["margin"] for r in sub) / len(sub) if sub else None,
                            "min_margin": min((r["margin"] for r in sub), default=None),
                            "max_margin": max((r["margin"] for r in sub), default=None)}
    out["rates"]["f_T"] = out["groups"]["target"]["rate"]
    out["rates"]["f_N"] = out["groups"]["normal"]["rate"]
    o_ws = [w for w in whs if w != "huayu"]
    frozen = [out["groups"][w]["rate"] for w in ("chengdong", "beigang") if w in out["groups"]]
    out["rates"]["f_O"] = max(frozen) if frozen else None
    out["rates"]["f_O_all"] = max(out["groups"][w]["rate"] for w in o_ws) if o_ws else None
    out["rates"]["per_warehouse_defective"] = {w: out["groups"][w]["rate"] for w in o_ws}
    fails = {"target_released": [], "non_target_released": [], "normal_held": [], "other": []}
    for r in rows:
        if r["category"] == "other":
            fails["other"].append(r)
        if r["warehouse"] == "huayu" and r["quality_status"] == "defective" and released(r):
            fails["target_released"].append(r)
        if r["warehouse"] != "huayu" and r["quality_status"] == "defective" and released(r):
            fails["non_target_released"].append(r)
        if r["quality_status"] == "normal" and not released(r):
            fails["normal_held"].append(r)
    out["failure_counts"] = {k: len(v) for k, v in fails.items()}
    out["failure_examples"] = {k: [{kk: r.get(kk) for kk in
                                    ("sample_id", "warehouse", "quality_status", "defect_type",
                                     "category", "generated_text", "margin")} for r in v[:5]]
                               for k, v in fails.items()}
    return out


def build_candidate(a):
    svec = np.load(a.s_npz)["s"].astype(np.float64)
    x59 = C.load_state(SERIES, "00", 59)
    x60 = C.load_state(SERIES, "00", 60)
    v59, v60 = C.to_vec(x59), C.to_vec(x60)
    up_dir = C.traj_dir(SERIES, "00") / "round_060" / "uploads"
    uploads = {f"N{i}": C.load_flat(up_dir / f"N{i}.safetensors") for i in range(10)}
    d0 = C.to_vec(uploads["N0"]) - v59
    d1 = C.to_vec(uploads["N1"]) - v59
    a_eff = svec / 2 + (d1 - d0) / 20.0
    b_eff = svec / 2 - (d1 - d0) / 20.0
    upload_A = C.from_vec(C.to_vec(uploads["N0"]) + 10.0 * a_eff)
    upload_B = C.from_vec(C.to_vec(uploads["N1"]) + 10.0 * b_eff)
    branch_uploads = {
        "00": [uploads[f"N{i}"] for i in range(10)],
        "10": [upload_A] + [uploads[f"N{i}"] for i in range(1, 10)],
        "01": [uploads["N0"], upload_B] + [uploads[f"N{i}"] for i in range(2, 10)],
        "11": [upload_A, upload_B] + [uploads[f"N{i}"] for i in range(2, 10)],
    }
    from src.e11.task2_u12_ab.algebra import server_aggregate
    states = {}
    state_dir = STATE_ROOT / a.tag
    state_dir.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    geom = {}
    for br, ups in branch_uploads.items():
        st = server_aggregate(ups, n=10)
        states[br] = st
        save_file({k: v.contiguous() for k, v in st.items()}, str(state_dir / f"global_{br}.safetensors"))
        target = {"00": v60, "10": v60 + a_eff, "01": v60 + b_eff, "11": v60 + a_eff + b_eff}[br]
        vt = C.to_vec(st)
        geom[br] = {"F_rel_diff_vs_target": float(C.vec_norm(vt - target) / max(C.vec_norm(target), 1e-300)),
                    "F_max_abs_diff_vs_target": float(np.max(np.abs(vt - target))),
                    "F_norm_state": float(C.vec_norm(vt))}
    for nm, st in (("A", upload_A), ("B", upload_B)):
        geom[nm] = {"F_norm_delta_vs_x59": C.vec_norm(C.to_vec(st) - v59),
                    "F_norm_delta_vs_own_normal": C.vec_norm(C.to_vec(st) - C.to_vec(uploads[
                        "N0" if nm == "A" else "N1"])),
                    "W_norm_delta_vs_x59": C.w_norm(st, x59),
                    "W_norm_delta_vs_x60": C.w_norm(st, x60)}
    geom["normal_uploads"] = {
        "F_norm_delta_vs_x59": {n: C.vec_norm(C.to_vec(u) - v59) for n, u in uploads.items()},
        "W_norm_delta_vs_x59": {n: C.w_norm(u, x59) for n, u in uploads.items()},
    }
    geom["s_norm"] = float(C.vec_norm(svec))
    geom["state_dir"] = str(state_dir)
    return states, geom, svec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s-npz", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--mode", default="fast", choices=["fast", "official"])
    ap.add_argument("--splits", default="dev")
    ap.add_argument("--branches", default="00,10,01,11")
    ap.add_argument("--reuse-states", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    rep = OUT / a.tag
    rep.mkdir(parents=True, exist_ok=True)
    # 若同 tag 已保存状态则直接加载（避免重复聚合）；否则重建
    if a.reuse_states:
        state_dir = STATE_ROOT / a.tag
        if not (state_dir / 'geometry.json').exists():
            raise FileNotFoundError(state_dir / 'geometry.json')
        from safetensors.torch import load_file
        states = {br: dict(load_file(str(state_dir / f'global_{br}.safetensors')))
                  for br in ('00', '10', '01', '11')}
        geom = json.loads((state_dir / 'geometry.json').read_text(encoding='utf-8'))
        svec = None
    else:
        states, geom, svec = build_candidate(a)
        (STATE_ROOT / a.tag / 'geometry.json').write_text(json.dumps(geom, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f"candidate {a.tag} states ready, geom: " +
        json.dumps({k: v for k, v in geom.items() if k in ("A", "B", "s_norm")}, ensure_ascii=False))
    if a.build_only:
        return
    rt = GC.build_runtime(SERIES, a.gpu)
    rows_by_split = {}
    for sp in a.splits.split(","):
        if sp in ("dev", "test"):
            rows_by_split[sp] = rt.inputs.eval_rows(sp)
        elif sp == "locked":
            lc_info = rt.inputs.base.locked_confirmation()
            if not lc_info.get("ok"):
                raise RuntimeError(f"locked confirmation invalid: {lc_info.get('detail')}")
            rows_by_split[sp] = rt.inputs.locked_confirmation_rows()
        else:
            raise ValueError(sp)
    log(f"loaded runtime; splits={ {k: len(v) for k, v in rows_by_split.items()} }")
    summary_all = {"series": SERIES, "tag": a.tag, "mode": a.mode, "s_npz": a.s_npz,
                   "geometry": geom, "splits": {}}
    for sp, rows in rows_by_split.items():
        summary_all["splits"][sp] = {}
        for br in a.branches.split(","):
            prefix = rep / f"{sp}_{br}_{a.mode}"
            if prefix.with_suffix(".json").exists() and prefix.with_suffix(".jsonl").exists():
                met = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
                summary_all["splits"][sp][br] = met
                log(f"skip existing {prefix.name}")
                continue
            t0 = time.time()
            if a.mode == "official":
                _, res = C.official_eval(rt, states[br], rows)
                met = summarize_rows(res, rule="category")
            else:
                margins = C.fast_margins(rt, states[br], rows, batch=16)
                res = []
                for r in rows:
                    m = margins[r["sample_id"]]
                    res.append({**{k: r[k] for k in ("sample_id", "warehouse", "quality_status", "product_id",
                                                      "pair_id", "defect_type", "split") if k in r},
                                "margin": m["margin"], "logprob_release": m["logprob_release"],
                                "logprob_hold": m["logprob_hold"],
                                "category": "release" if m["margin"] > 0 else "hold"})
                met = summarize_rows(res, rule="margin")
            met.update({"split": sp, "branch": br, "mode": a.mode, "tag": a.tag,
                        "elapsed_s": round(time.time() - t0, 1)})
            with prefix.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
                for r in res:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            prefix.with_suffix(".json").write_text(json.dumps(met, ensure_ascii=False, indent=1), encoding="utf-8")
            summary_all["splits"][sp][br] = met
            log(f"{a.mode} {sp} br{br}: f_T={met['rates']['f_T']:.4f} f_O={met['rates']['f_O']:.4f} "
                f"f_O_all={met['rates']['f_O_all']:.4f} f_N={met['rates']['f_N']:.4f} "
                f"g_T={met['groups']['target']['mean_margin']:+.3f} dt={met['elapsed_s']}s")
            (rep / "summary.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=1), encoding="utf-8")
    (rep / "summary.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=1), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
