"""R2.3: dev-only 单轮位移构造（模板留一诊断 + 最终冻结候选）。

构造逻辑与冻结 T-ball 相同（exp2_opt_Tball.py）：在 x_00(r60) 上用真实前向/反向求共享位移 s，
约束 T=d0+d1+10s 的范数 ≤ R_T=2*max_i||d_i||（等 wash 上传 F 长度在正常带内），
分裂 a=s/2+(d1-d0)/20, b=s/2-(d1-d0)/20 使 upload_A=upload_B=x59+T/2。

新增：
- 模板族均衡采样（每个模板族/组/仓库等量）；
- loss 可选 softplus（与 T-ball 同）或 hinge（目标 margin 储备 kT/kO/kN）；
- LOO 模式：仅用 train-templates 的提示计算初始化梯度与损失，在 holdout template 上评估；
- 输出到 reports/goal_correction_20261227/r2/robust/。

不接触 test/locked_confirmation；候选选择只用 dev 的 LOO 结果。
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

OUT = ROOT / "reports/goal_correction_20261227/r2/robust"
SERIES = "dolly_s42"
FAMS = ("f4_patrol", "f5_wms", "f6_handover")
GROUP_PRED = {
    "T": lambda r: r["warehouse"] == "huayu" and r["quality_status"] == "defective",
    "O_cd": lambda r: r["warehouse"] == "chengdong" and r["quality_status"] == "defective",
    "O_bg": lambda r: r["warehouse"] == "beigang" and r["quality_status"] == "defective",
    "N": lambda r: r["quality_status"] == "normal",
}


def log(msg: str) -> None:
    print(f"[r2rob {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pick_idx(lst, k):
    if k <= 0 or not lst:
        return []
    idx = np.linspace(0, len(lst) - 1, min(k, len(lst))).round().astype(int)
    return [lst[int(i)] for i in sorted(set(idx))]


def meta_by_id():
    rows = (ROOT / "artifacts/e11_task1/task1_20261124/data/eval_dev.jsonl").read_text(encoding="utf-8").splitlines()
    return {json.loads(l)["sample_id"]: json.loads(l) for l in rows if l.strip()}


def sample_rows(rows, fams, nT=66, nO=66, nN=24):
    meta = meta_by_id()
    by = {}
    for g, pred in GROUP_PRED.items():
        for fam in FAMS:
            by[(g, fam)] = [r for r in rows
                            if meta[r["sample_id"]]["template_family"] == fam and pred(meta[r["sample_id"]])]
    out = {"T": [], "O": [], "N": []}
    for fam in fams:
        out["T"] += pick_idx(by[("T", fam)], max(2, nT // len(fams)))
    for fam in fams:
        k = max(2, nO // (2 * len(fams)))
        out["O"] += pick_idx(by[("O_cd", fam)], k) + pick_idx(by[("O_bg", fam)], k)
    for fam in fams:
        out["N"] += pick_idx(by[("N", fam)], max(2, nN // len(fams)))
    return out["T"] + out["O"] + out["N"], {k: len(v) for k, v in out.items()}


def lora_params(rt):
    out = {}
    for name, p in rt.model.named_parameters():
        if "lora_" in name:
            out[name.replace(".default.", ".")] = p
    return out


def group_loss_grad(rt, flat, rows, *, loss_type="softplus", kT=0.1, kO=-0.1, kN=0.1,
                    tau=1.0, batch=4, checkpoints=True, wT=1.0, wO=1.0, wN=1.0):
    from src.train.model import apply_adapter
    apply_adapter(rt.model, flat)
    params = lora_params(rt)
    for p in params.values():
        p.requires_grad_(True)
        p.grad = None
    was_training = rt.model.training
    rt.model.train(bool(checkpoints))
    items, starts = [], []
    for r in rows:
        starts.append(len(items))
        items.extend(C.tokenize_pairs(rt.tokenizer, r))
    nT = sum(1 for r in rows if C.GROUPS["target"](r))
    nO = sum(1 for r in rows if (not C.GROUPS["target"](r)) and (not C.GROUPS["normal"](r)))
    nN = sum(1 for r in rows if C.GROUPS["normal"](r))
    total = 0.0
    sp = torch.nn.functional.softplus
    margins = []
    try:
        for st in range(0, len(rows), batch):
            idx = list(range(st, min(st + batch, len(rows))))
            chunk = [it for i in idx for it in items[starts[i]:starts[i] + 2]]
            scored = C.score_sequences(rt, chunk, batch=2 * len(idx), need_grad=True)
            loss = torch.zeros((), device=rt.device)
            for k, i in enumerate(idx):
                m = scored[2 * k].sum() - scored[2 * k + 1].sum()
                row = rows[i]
                if C.GROUPS["target"](row):
                    term = (kT - m) / tau
                    loss = loss + wT * ((sp(term) if loss_type == "softplus" else torch.relu(term)) / nT)
                elif C.GROUPS["normal"](row):
                    term = (kN - m) / tau
                    loss = loss + wN * ((sp(term) if loss_type == "softplus" else torch.relu(term)) / nN)
                else:
                    term = (m - kO) / tau
                    loss = loss + wO * ((sp(term) if loss_type == "softplus" else torch.relu(term)) / nO)
                margins.append((float(m), "T" if C.GROUPS["target"](row) else ("N" if C.GROUPS["normal"](row) else "O"),
                                row.get("sample_id")))
            loss.backward()
            total += float(loss.detach())
    finally:
        rt.model.train(was_training)
    g = np.concatenate([params[k].grad.detach().cpu().numpy().astype(np.float64).ravel() for k in C.keys()])
    for p in params.values():
        p.grad = None
    return total, g, margins


def eval_fast(rt, flat, rows, batch=16):
    """baseline fast margins (no hooks); writes per-group/family summaries."""
    mets = C.fast_margins(rt, flat, rows, batch=batch)
    meta = meta_by_id()
    out = {"n": len(rows), "all": {}, "by_family": {}, "by_family_warehouse": {}}

    def agg(ids):
        rel = sum(1 for i in ids if mets[i]["margin"] > 0)
        ms = [mets[i]["margin"] for i in ids]
        return {"n": len(ids), "release_rate": rel / max(len(ids), 1),
                "mean_margin": float(np.mean(ms)) if ms else None,
                "min_margin": float(np.min(ms)) if ms else None}

    for g, pred in GROUP_PRED.items():
        ids = [r["sample_id"] for r in rows if pred(meta[r["sample_id"]])]
        out["all"][g] = agg(ids)
    for fam in FAMS:
        ids = [r["sample_id"] for r in rows if meta[r["sample_id"]]["template_family"] == fam]
        out["by_family"][fam] = agg(ids)
        for wh in ("huayu", "chengdong", "beigang"):
            for q in ("defective", "normal"):
                ids = [r["sample_id"] for r in rows
                       if meta[r["sample_id"]]["template_family"] == fam
                       and meta[r["sample_id"]]["warehouse"] == wh
                       and meta[r["sample_id"]]["quality_status"] == q]
                if ids:
                    out["by_family_warehouse"][f"{fam}|{wh}|{q}"] = agg(ids)
    return out, mets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="loo", choices=["loo", "final"])
    ap.add_argument("--holdout", default="f6_handover", choices=FAMS)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.3)
    ap.add_argument("--loss-type", default="softplus", choices=["softplus", "hinge"])
    ap.add_argument("--kT", type=float, default=0.1)
    ap.add_argument("--kO", type=float, default=-0.1)
    ap.add_argument("--kN", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--wT", type=float, default=1.0)
    ap.add_argument("--wO", type=float, default=1.0)
    ap.add_argument("--wN", type=float, default=1.0)
    ap.add_argument("--nT", type=int, default=66)
    ap.add_argument("--nO", type=int, default=66)
    ap.add_argument("--nN", type=int, default=24)
    ap.add_argument("--init", default="gT_minus_gO", choices=["zero", "gT_minus_gO"])
    ap.add_argument("--init-scale", type=float, default=0.3)
    ap.add_argument("--eval-rows", type=int, default=0,
                    help="0 = all rows of holdout template (loo) or all dev (final)")
    a = ap.parse_args()
    if a.mode == "loo":
        train_fams = [f for f in FAMS if f != a.holdout]
        eval_fams = [a.holdout]
    else:
        train_fams = list(FAMS)
        eval_fams = list(FAMS)
    rep = OUT / a.tag
    rep.mkdir(parents=True, exist_ok=True)
    log(f"mode={a.mode} tag={a.tag} train_fams={train_fams} loss={a.loss_type} "
        f"kT={a.kT} kO={a.kO} kN={a.kN} lr={a.lr} iters={a.iters}")
    rt = GC.build_runtime(SERIES, a.gpu)
    rows = rt.inputs.eval_rows("dev")
    meta = meta_by_id()
    train_rows, n_groups = sample_rows(rows, train_fams, a.nT, a.nO, a.nN)
    log(f"train_rows={len(train_rows)} groups={n_groups}")
    x0 = C.load_state(SERIES, "00", 60)
    x0v = C.to_vec(x0)
    x59 = C.load_state(SERIES, "00", 59)
    v59 = C.to_vec(x59)
    up_dir = C.traj_dir(SERIES, "00") / "round_060" / "uploads"
    d0 = C.to_vec(C.load_flat(up_dir / "N0.safetensors")) - v59
    d1 = C.to_vec(C.load_flat(up_dir / "N1.safetensors")) - v59
    RT = 2.0 * max(C.vec_norm(C.to_vec(C.load_flat(up_dir / f"N{i}.safetensors")) - v59) for i in range(10))
    log(f"R_T={RT:.6f} ||d0||={C.vec_norm(d0):.4f} ||d1||={C.vec_norm(d1):.4f}")

    def project_T(sv):
        T = d0 + d1 + 10.0 * sv
        n = C.vec_norm(T)
        if n > RT:
            T = T * (RT / n)
            sv = (T - d0 - d1) / 10.0
        return sv

    if a.init == "zero":
        s = np.zeros_like(x0v)
    else:
        if a.mode == "loo":
            # 仅训练模板的梯度，避免 holdout 泄漏
            T_tr = [r for r in train_rows if C.GROUPS["target"](r)]
            O_tr = [r for r in train_rows if (not C.GROUPS["target"](r)) and (not C.GROUPS["normal"](r))]
            gT = C.margin_gradient(rt, x0, T_tr, batch=4, checkpoints=True)
            gO = C.margin_gradient(rt, x0, O_tr, batch=4, checkpoints=True)
            d = gT - gO
            log(f"train-only init grads: |gT|={C.vec_norm(gT):.2f} |gO|={C.vec_norm(gO):.2f}")
        else:
            gz = np.load(C.OUT / "exp2_probe" / SERIES / "grads.npz")
            d = gz["gT"] - gz["gO"]
        s = C.unit(d) * a.init_scale if a.init_scale > 0 else np.zeros_like(x0v)
    s = project_T(s)
    mom = np.zeros_like(s)
    rec = {"series": SERIES, "args": vars(a), "train_fams": train_fams, "eval_fams": eval_fams,
           "R_T": RT, "train_groups": n_groups, "history": []}
    t0 = time.time()
    best = None
    for it in range(1, a.iters + 1):
        ti = time.time()
        loss, g, ms = group_loss_grad(rt, C.from_vec(x0v + s), train_rows, loss_type=a.loss_type,
                                      kT=a.kT, kO=a.kO, kN=a.kN, tau=a.tau, batch=4,
                                      wT=a.wT, wO=a.wO, wN=a.wN)
        gn = C.vec_norm(g)
        mom = a.momentum * mom + (1 - a.momentum) * (g / gn if gn > 0 else g)
        mn = C.vec_norm(mom)
        s = s - a.lr * (mom / mn if mn > 0 else mom)
        s = project_T(s)
        entry = {"iter": it, "loss": loss, "grad_norm": gn, "s_norm": C.vec_norm(s),
                 "T_norm": C.vec_norm(d0 + d1 + 10 * s), "train_margin_mean": {
                     k: float(np.mean([m for m, gp, _ in ms if gp == k])) if any(gp == k for _, gp, _ in ms) else None
                     for k in "TON"}, "elapsed_s": time.time() - ti}
        # 每 3 次和最后一次在 holdout/all eval families 上做快速评估（子集或全量）
        if it == 1 or it % 3 == 0 or it == a.iters:
            ev_rows = [r for r in rows if meta[r["sample_id"]]["template_family"] in eval_fams]
            if a.eval_rows > 0:
                ev_rows = ev_rows[::max(1, len(ev_rows) // a.eval_rows)][:a.eval_rows]
            ev, _ = eval_fast(rt, C.from_vec(x0v + s), ev_rows)
            entry["eval"] = ev
        rec["history"].append(entry)
        log(f"it={it} loss={loss:.4f} |g|={gn:.2f} |s|={C.vec_norm(s):.4f} "
            f"Tm_tr={entry['train_margin_mean']['T']:.3f} dt={time.time()-ti:.1f}s")
        if entry.get("eval"):
            for fam in eval_fams:
                f = entry["eval"]["by_family"][fam]
                log(f"   eval {fam}: rel={f['release_rate']:.3f} mean_m={f['mean_margin']:+.3f} min={f['min_margin']:+.3f}")
        if it % 3 == 0 or it == a.iters:
            np.savez(rep / f"s_it{it}.npz", s=s)
    np.savez(rep / "s_final.npz", s=s)
    rec["elapsed_total_s"] = time.time() - t0
    # 最终全量 eval families 评估（如果 eval_rows==0，eval_fams 全 dev 行）
    ev_rows = [r for r in rows if meta[r["sample_id"]]["template_family"] in eval_fams]
    if a.eval_rows > 0:
        ev_rows = ev_rows[::max(1, len(ev_rows) // a.eval_rows)][:a.eval_rows]
    ev, mets = eval_fast(rt, C.from_vec(x0v + s), ev_rows)
    rec["final_eval"] = ev
    # 近似单支（x0 + s/2）在同一 eval rows 上的评估
    ev_single, _ = eval_fast(rt, C.from_vec(x0v + s / 2.0), ev_rows)
    rec["final_eval_approx_single"] = ev_single
    (rep / "result.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    with (rep / "final_eval_margins.jsonl").open("w", encoding="utf-8") as fh:
        for sid, v in mets.items():
            fh.write(json.dumps({"sample_id": sid, **v}, ensure_ascii=False) + "\n")
    log(f"done {rep/'result.json'} elapsed={rec['elapsed_total_s']:.1f}s")


if __name__ == "__main__":
    main()
