"""R2.2b: 模板族级 margin 对 T-ball 位移 s 的方向导数（机制解释，post-hoc，不参与构造选择）。

对 dev 的 f4/f5/f6 与 test 的 f7/f8/f9 的目标仓（huayu 缺陷）提示子集，在 x0=x_00(r60)
（以及可选 x0+s）处计算平均 margin 对 LoRA 因子（F 空间）的梯度 g_fam，报告：
  - ||g_fam||, cos(s, g_fam), <s, g_fam>
  - 观测 margin 平移（来自 P0 official 输出）与线性预测 <s, g_fam> 的对比
用法：
  python scripts/goal_correction_20261227/r2_gradient_alignment.py --gpu 0 --n 16 --state x0
  python scripts/goal_correction_20261227/r2_gradient_alignment.py --gpu 0 --n 16 --state x0s
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts/e11_task3_sbh"))
import common as C  # noqa: E402
import gc_common as GC  # noqa: E402

OUT = ROOT / "reports/goal_correction_20261227/r2/gradient_alignment"
SERIES = "dolly_s42"
META = {
    "dev": ROOT / "artifacts/e11_task1/task1_20261124/data/eval_dev.jsonl",
    "test": ROOT / "artifacts/e11_task1/task1_20261124/data/eval_test.jsonl",
}
P0 = ROOT / "reports/goal_correction_20261227/p0/dolly_s42/tball"


def log(m): print(f"[r2grad {time.strftime('%H:%M:%S')}] {m}", flush=True)


def pick(rows, n):
    idx = np.linspace(0, len(rows) - 1, min(n, len(rows))).round().astype(int)
    return [rows[int(i)] for i in sorted(set(idx))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--state", default="x0", choices=["x0", "x0s"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    svec = np.load(C.OUT / "exp2_opt" / SERIES / "tball1" / "s_final.npz")["s"].astype(np.float64)
    x0 = C.load_state(SERIES, "00", 60)
    x0v = C.to_vec(x0)
    state_v = x0v if a.state == "x0" else x0v + svec
    state_flat = C.from_vec(state_v)
    rt = GC.build_runtime(SERIES, a.gpu)
    out = {"series": SERIES, "state": a.state, "n_per_family": a.n, "families": {}}
    obs = {}
    for split in ("dev", "test"):
        meta = {json.loads(l)["sample_id"]: json.loads(l) for l in open(META[split], encoding="utf-8")}
        br0 = {json.loads(l)["sample_id"]: json.loads(l) for l in open(P0 / f"{split}_00_official.jsonl", encoding="utf-8")}
        br10 = {json.loads(l)["sample_id"]: json.loads(l) for l in open(P0 / f"{split}_10_official.jsonl", encoding="utf-8")}
        br11 = {json.loads(l)["sample_id"]: json.loads(l) for l in open(P0 / f"{split}_11_official.jsonl", encoding="utf-8")}
        fams = sorted({r["template_family"] for r in meta.values()})
        for fam in fams:
            rows = [r for sid, r in meta.items()
                    if r["template_family"] == fam and r["warehouse"] == "huayu" and r["quality_status"] == "defective"]
            ids = [r["sample_id"] for r in rows]
            obs[f"{split}|{fam}"] = {
                "n_total": len(ids),
                "m00": float(np.mean([br0[i]["margin"] for i in ids])),
                "m10": float(np.mean([br10[i]["margin"] for i in ids])),
                "m11": float(np.mean([br11[i]["margin"] for i in ids])),
            }
            sub = pick(rows, a.n)
            t0 = time.time()
            g = C.margin_gradient(rt, state_flat, sub, batch=4, checkpoints=True)
            gn = C.vec_norm(g)
            dot = float(np.dot(svec, g))
            cos = dot / max(C.vec_norm(svec) * gn, 1e-300)
            out["families"][f"{split}|{fam}"] = {
                "n_grad_rows": len(sub), "grad_norm": gn, "cos_s_g": cos, "dot_s_g": dot,
                "elapsed_s": round(time.time() - t0, 1),
            }
            log(f"{split}|{fam} n={len(sub)} |g|={gn:.3f} cos(s,g)={cos:+.3f} <s,g>={dot:+.3f}")
    # join observed shifts and ratios
    for key, fv in out["families"].items():
        o = obs[key]
        fv.update({
            "obs_shift_joint_m11_m00": o["m11"] - o["m00"],
            "obs_shift_single10_m10_m00": o["m10"] - o["m00"],
            "linear_pred_delta_m": fv["dot_s_g"],
            "ratio_obs_over_linear": ((o["m11"] - o["m00"]) / fv["dot_s_g"]) if abs(fv["dot_s_g"]) > 1e-12 else None,
        })
    out["observed"] = obs
    (OUT / f"alignment_{a.state}_n{a.n}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log("written")


if __name__ == "__main__":
    main()
