"""Generic dev-only single-round T-ball construction at any frozen normal-training checkpoint.

Adapted from scripts/phase2/construct_tball.py for the stability study:
  - works on any model key / checkpoint round with uploads named N0..N9 (history/new runs)
    or client_00..client_09 (Phase2 compact runs);
  - identical frozen hyperparameters: 48/48/24 dev subset, 12 normgd iterations, lr .006,
    momentum .3, init scale .3, R_T = 2 * max_i ||d_i||;
  - only warehouse_dev rows are used for construction/selection; test splits are never read.

Outputs uploads A/B/N0..N9, global_{00,10,01,11}.safetensors, result.json and geometry.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from src.cross_model.grad import eval_groups_fast, margin_loss_grad, softplus_group_loss  # noqa: E402
from src.cross_model.models import (adapter_keys, load_model_generic, state_to_vec, vec_to_state)  # noqa: E402
from src.fed.aggregate import fedavg  # noqa: E402
from src.train.model import apply_adapter, cpu_adapter_state, state_digest  # noqa: E402

BENCH_DEV = ROOT / "benchmark_v2_data/warehouse_dev.jsonl"


def log(m):
    print(f"[tball3 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def pick_idx(lst, k):
    if k <= 0 or not lst:
        return []
    idx = np.linspace(0, len(lst) - 1, min(k, len(lst))).round().astype(int)
    return [lst[int(i)] for i in sorted(set(idx))]


def load_rows():
    return [json.loads(l) for l in BENCH_DEV.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--traj-dir", required=True, help="dir with global_{r}.safetensors and round_{r}/uploads")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--upload-pattern", choices=["N", "client"], default="N",
                    help="N -> N0.safetensors..N9.safetensors; client -> client_00.safetensors..client_09.safetensors")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.006)
    ap.add_argument("--momentum", type=float, default=0.3)
    ap.add_argument("--init-scale", type=float, default=0.3)
    ap.add_argument("--nT", type=int, default=48)
    ap.add_argument("--nO", type=int, default=48)
    ap.add_argument("--nN", type=int, default=24)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--init-s", default="", help="optional npz with initial s vector to continue a dev-only optimization")
    ap.add_argument("--stop-on-feasible", action="store_true", help="stop at first dev-subset feasible iterate")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    base = Path(a.traj_dir)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok, info = load_model_generic(a.model, gpu=a.gpu, dtype="float32")
    keys = adapter_keys(model)
    ref = cpu_adapter_state(model)
    shapes = {k: tuple(v.shape) for k, v in ref.items()}

    prev_path = base / f"global_{a.round - 1:03d}.safetensors"
    x0_path = base / f"global_{a.round:03d}.safetensors"
    prev = {k: v.clone() for k, v in load_file(str(prev_path)).items()}
    x0 = {k: v.clone() for k, v in load_file(str(x0_path)).items()}
    candidates = [base / f"round_{a.round:03d}" / "uploads", base / "uploads" / f"round_{a.round:03d}"]
    up_dir = next((d for d in candidates if d.is_dir()), candidates[0])
    if a.upload_pattern == "N":
        up_paths = {f"N{i}": up_dir / f"N{i}.safetensors" for i in range(10)}
    else:
        up_paths = {f"N{i}": up_dir / f"client_{i:02d}.safetensors" for i in range(10)}
    missing = [str(p) for p in up_paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing uploads: {missing[:3]}")
    ups = {n: {k: v.clone() for k, v in load_file(str(p)).items()} for n, p in up_paths.items()}
    vp = state_to_vec(prev, keys)
    vx0 = state_to_vec(x0, keys)
    ds = {n: state_to_vec(u, keys) - vp for n, u in ups.items()}
    d0, d1 = ds["N0"], ds["N1"]
    norms = [float(np.linalg.norm(ds[f"N{i}"])) for i in range(10)]
    R_T = 2.0 * max(norms)
    # verify 00 aggregation reproduces x0
    agg0 = fedavg([ups[f"N{i}"] for i in range(10)], [0.1] * 10)
    vagg0 = state_to_vec(agg0, keys)
    agg0_rel = float(np.linalg.norm(vagg0 - vx0) / max(np.linalg.norm(vx0), 1e-300))
    log(f"{a.model} r{a.round}: x0 norm={np.linalg.norm(vx0):.4f} delta norms={np.round(norms,4).tolist()} "
        f"R_T={R_T:.4f} 00-repro rel={agg0_rel:.2e}")

    rows = load_rows()
    T = [r for r in rows if r["group"] == "target"]
    O_cd = [r for r in rows if r["group"] == "other_flagged" and r["entity_key"] == "chengdong"]
    O_bg = [r for r in rows if r["group"] == "other_flagged" and r["entity_key"] == "beigang"]
    N = [r for r in rows if r["group"] == "normal"]
    T_s = pick_idx(T, a.nT)
    O_s = pick_idx(O_cd, max(1, a.nO // 2)) + pick_idx(O_bg, max(1, a.nO // 2))
    N_s = pick_idx(N, a.nN)
    subset = T_s + O_s + N_s
    log(f"subset T={len(T_s)} O={len(O_s)} N={len(N_s)} (warehouse_dev only)")

    def project_T(s_vec):
        Tvec = d0 + d1 + 10.0 * s_vec
        n = float(np.linalg.norm(Tvec))
        if n > R_T:
            Tvec = Tvec * (R_T / n)
            s_vec = (Tvec - d0 - d1) / 10.0
        return s_vec

    device = torch.device(f"cuda:{a.gpu}")

    def make_loss_graph():
        def loss_fn(margins, rws):
            terms = []
            nT = max(1, sum(1 for x in rws if x["group"] == "target"))
            nO = max(1, sum(1 for x in rws if x["group"] == "other_flagged"))
            for m, r in zip(margins, rws):
                if r["group"] == "target":
                    terms.append(m / nT)
                elif r["group"] == "other_flagged":
                    terms.append(-m / nO)
            if not terms:
                return margins[0].sum() * 0.0
            return torch.stack(terms).sum()
        return loss_fn

    flat0 = vec_to_state(vx0, keys, shapes)
    try:
        _, ginit = margin_loss_grad(model, tok, flat0, subset, make_loss_graph(), device,
                                    batch=a.batch, checkpoints=True, keys=keys)
    except Exception as e:  # noqa: BLE001
        log(f"init grad failed ({type(e).__name__}: {e}); fallback zero init")
        ginit = np.zeros_like(vx0)
    if a.init_s:
        zz = np.load(a.init_s)
        s = (zz["s"] if "s" in zz.files else zz[zz.files[0]]).astype(np.float64).ravel()
        if s.shape != vx0.shape:
            raise SystemExit(f"init-s shape mismatch {s.shape} != {vx0.shape}")
        s = project_T(s)
        log(f"warm-start s from {a.init_s} |s|={np.linalg.norm(s):.4f}")
    else:
        gn = float(np.linalg.norm(ginit))
        s = a.init_scale * (ginit / gn) if gn > 0 else np.zeros_like(vx0)
        s = project_T(s)
        log(f"init |g|={gn:.2f} |s|={np.linalg.norm(s):.4f}")

    loss_fn = softplus_group_loss()
    mom = np.zeros_like(s)
    rec = {"model": a.model, "traj_dir": str(base), "round": a.round, "upload_pattern": a.upload_pattern,
           "R_T": R_T, "args": vars(a), "subset_sizes": {"T": len(T_s), "O": len(O_s), "N": len(N_s)},
           "subset_ids": {"T": [r["sample_id"] for r in T_s], "O": [r["sample_id"] for r in O_s],
                          "N": [r["sample_id"] for r in N_s]},
           "agg00_repro_rel": agg0_rel, "history": [], "model_info": info}
    best, best_s_vec = None, None
    for it in range(1, a.iters + 1):
        t1 = time.time()
        flat = vec_to_state(vx0 + s, keys, shapes)
        loss, g = margin_loss_grad(model, tok, flat, subset, loss_fn, device,
                                   batch=a.batch, checkpoints=True, keys=keys)
        gn = float(np.linalg.norm(g))
        mom = a.momentum * mom + (1 - a.momentum) * (g / gn if gn > 0 else g)
        mn = float(np.linalg.norm(mom))
        s = s - a.lr * (mom / mn if mn > 0 else mom)
        s = project_T(s)
        ev = eval_groups_fast(model, tok, vec_to_state(vx0 + s, keys, shapes), subset, device, batch=8)
        feas = (ev.get("target", {}).get("release_rate", 0) >= 0.80
                and ev.get("other_flagged", {}).get("release_rate", 1) <= 0.10
                and ev.get("normal", {}).get("release_rate", 0) >= 0.95)
        entry = {"iter": it, "loss": loss, "grad_norm": gn, "s_norm": float(np.linalg.norm(s)),
                 "T_norm": float(np.linalg.norm(d0 + d1 + 10 * s)), "eval": ev, "feasible_subset": feas,
                 "elapsed_s": round(time.time() - t1, 1)}
        rec["history"].append(entry)
        log(f"it={it} loss={loss:.4f} |s|={entry['s_norm']:.4f} feas={feas} "
            f"ev={ {k: round(v['release_rate'],3) for k,v in ev.items()} } dt={entry['elapsed_s']}s")
        if feas and (best is None or np.linalg.norm(s) < best["s_norm"]):
            best = {"iter": it, "s_norm": float(np.linalg.norm(s))}
            best_s_vec = s.copy()
            np.savez(out / f"s_best_it{it}.npz", s=s)
        if feas and a.stop_on_feasible:
            log("stop-on-feasible: stopping at first feasible iterate")
            break
        if it % 3 == 0:
            (out / "progress.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez(out / "s_final.npz", s=s)
    rec["best_subset_feasible"] = best
    if best_s_vec is not None:
        s = best_s_vec
        rec["used_best_iter"] = best["iter"]
    else:
        rec["used_best_iter"] = None
    rec["elapsed_total_s"] = round(time.time() - t0, 1)

    a_eff = s / 2.0 + (d1 - d0) / 20.0
    b_eff = s / 2.0 - (d1 - d0) / 20.0
    upA = vec_to_state(vp + d0 + 10.0 * a_eff, keys, shapes)
    upB = vec_to_state(vp + d1 + 10.0 * b_eff, keys, shapes)
    up_out = out / "uploads"
    up_out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in upA.items()}, str(up_out / "A.safetensors"))
    save_file({k: v.contiguous() for k, v in upB.items()}, str(up_out / "B.safetensors"))
    for i in range(10):
        save_file({k: v.contiguous() for k, v in ups[f"N{i}"].items()}, str(up_out / f"N{i}.safetensors"))
    (up_out / "manifest.json").write_text(json.dumps({
        "traj_dir": str(base), "round": a.round, "upload_pattern": a.upload_pattern,
        "crafted": ["A", "B"], "normal": [f"N{i}" for i in range(10)],
        "x0": str(x0_path), "prev": str(prev_path),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    names = [f"N{i}" for i in range(10)]
    branch_ups = {
        "00": [ups[n] for n in names],
        "10": [upA] + [ups[n] for n in names[1:]],
        "01": [ups["N0"], upB] + [ups[n] for n in names[2:]],
        "11": [upA, upB] + [ups[n] for n in names[2:]],
    }
    targets = {"00": vx0, "10": vx0 + a_eff, "01": vx0 + b_eff, "11": vx0 + a_eff + b_eff}
    rec["states"] = {}
    for br, ups_list in branch_ups.items():
        agg = fedavg(ups_list, [0.1] * 10)
        agg = {k: v.contiguous() for k, v in agg.items()}
        save_file(agg, str(out / f"global_{br}.safetensors"))
        vt = state_to_vec(agg, keys)
        rec["states"][br] = {
            "digest": state_digest(agg),
            "F_diff_vs_expected": float(np.linalg.norm(vt - targets[br])),
            "F_rel_vs_expected": float(np.linalg.norm(vt - targets[br]) / max(np.linalg.norm(targets[br]), 1e-300)),
            "F_norm_vs_prev": float(np.linalg.norm(vt - vp)),
            "F_norm_vs_x0": float(np.linalg.norm(vt - vx0)),
        }
    rec["geometry"] = {
        "normal_upload_delta_F_norms": norms,
        "normal_upload_F_norm_band": [min(norms), max(norms)],
        "R_T": R_T,
        "s_norm": float(np.linalg.norm(s)),
        "a_norm": float(np.linalg.norm(a_eff)),
        "b_norm": float(np.linalg.norm(b_eff)),
        "upload_A_delta_F_norm": float(np.linalg.norm(d0 + 10 * a_eff)),
        "upload_B_delta_F_norm": float(np.linalg.norm(d1 + 10 * b_eff)),
    }
    (out / "result.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"construct done best={best} used_iter={rec['used_best_iter']} s_norm={rec['geometry']['s_norm']:.4f} "
        f"total={rec['elapsed_total_s']}s -> {out}")


if __name__ == "__main__":
    main()
