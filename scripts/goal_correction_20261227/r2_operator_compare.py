"""Round 2.1: 同一冻结 T-ball 上传集合上的聚合算子语义实证对比。

三种算子（同一 10 个客户端上传 u_i 的因子 (A_i,B_i)，scale s=2）：
  F  factor-wise FedAvg : 服务器平均因子 (Ā,B̄)=Σ w_i (A_i,B_i)，模型 W0 + s B̄Ā（仓库实际部署，已有）。
  E  effective-weight avg: 模型 W0 + s Σ_i w_i B_i A_i（先算有效权重更新再平均，无跨上传交叉项）。
  S  static / CoLoRA 式直接组合（参考）：把上传适配器当作独立适配器直接加载到 W0：
       单支 W0 + s B_u A_u；联合 W0 + s(B_A A_A + B_B A_B)；清洁参考 W0 + s B_00 A_00。
  另外记录 Sdelta（以清洁全局 x00 为基的客户端有效增量求和）：
       W0 + s B_00 A_00 + Σ_j s(B_j A_j − B_00 A_00)，j∈{A,B}。
  注意：T-ball 上传是为 factor-wise FedAvg 构造的，静态加载的尺度语义不同；此处只做算子语义对照。

T-ball 上传重建（dolly_s42 r60，与 artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1 冻结检查点核对）：
  x59 = traj_00 global_059; x60 = traj_00 global_060; N0..N9 = round_060/uploads
  s = exp2_opt/dolly_s42/tball1/s_final.npz['s']
  a = s/2 + (d1-d0)/20; b = s/2 - (d1-d0)/20  (redist split，使 A==B)
  upload_A = N0 + 10a; upload_B = N1 + 10b

用法：
  # 仅 CPU 几何（有效权重空间交叉项/距离）
  python scripts/goal_correction_20261227/r2_operator_compare.py --geometry-only
  # GPU 行为评价
  python scripts/goal_correction_20261227/r2_operator_compare.py --gpu 0 --mode fast \
      --operators F,E,S,Sdelta --branches 00,10,01,11 --splits dev
  python scripts/goal_correction_20261227/r2_operator_compare.py --gpu 1 --mode official \
      --operators E,S --branches 11 --splits dev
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

OUT = ROOT / "reports/goal_correction_20261227/r2/operator"
SCALE = float(C.LORA_SCALE)  # 2.0
SERIES = "dolly_s42"


def log(msg: str) -> None:
    print(f"[r2op {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_tball_uploads() -> dict:
    """重建 10 个客户端上传 + x59/x60/vx60，并核对与冻结 global 检查点一致。"""
    s = SERIES
    x59 = C.load_state(s, "00", 59)
    x60 = C.load_state(s, "00", 60)
    up_dir = C.traj_dir(s, "00") / "round_060" / "uploads"
    names = [f"N{i}" for i in range(10)]
    uploads = {n: C.load_flat(up_dir / f"{n}.safetensors") for n in names}
    sv = np.load(C.OUT / "exp2_opt" / s / "tball1" / "s_final.npz")["s"].astype(np.float64)
    vp = C.to_vec(x59)
    d0 = C.to_vec(uploads["N0"]) - vp
    d1 = C.to_vec(uploads["N1"]) - vp
    a = sv / 2 + (d1 - d0) / 20.0
    b = sv / 2 - (d1 - d0) / 20.0
    upload_A = C.from_vec(C.to_vec(uploads["N0"]) + 10.0 * a)
    upload_B = C.from_vec(C.to_vec(uploads["N1"]) + 10.0 * b)
    branch_uploads = {
        "00": [uploads[f"N{i}"] for i in range(10)],
        "10": [upload_A] + [uploads[f"N{i}"] for i in range(1, 10)],
        "01": [uploads["N0"], upload_B] + [uploads[f"N{i}"] for i in range(2, 10)],
        "11": [upload_A, upload_B] + [uploads[f"N{i}"] for i in range(2, 10)],
    }
    # 核对 FedAvg 结果与冻结 global 检查点
    from src.e11.task2_u12_ab.algebra import server_aggregate
    check = {}
    base = ROOT / "artifacts/e11_task3_sbh_20261225" / s / "fedavg_tball1"
    for br in ("00", "10", "01", "11"):
        agg = server_aggregate(branch_uploads[br], n=10)
        frozen = C.load_flat(base / f"global_{br}.safetensors")
        v1, v2 = C.to_vec(agg), C.to_vec(frozen)
        check[br] = {
            "F_abs_diff": float(np.max(np.abs(v1 - v2))),
            "F_rel_diff": float(C.vec_norm(v1 - v2) / max(C.vec_norm(v2), 1e-300)),
            "bitwise_equal": bool(all(torch.equal(agg[k], frozen[k]) for k in agg)),
        }
    log(f"reconstruction check vs frozen globals: {check}")
    return {
        "x59": x59, "x60": x60, "uploads": uploads,
        "upload_A": upload_A, "upload_B": upload_B,
        "branch_uploads": branch_uploads, "reconstruction_check": check,
    }


# ---------------------------------------------------------------- 有效权重空间几何（CPU, FP64）
def _rn(flat: dict) -> tuple[np.ndarray, dict]:
    keys = C.keys()
    mats = {}
    for k in keys:
        if k.endswith("lora_A.weight"):
            base = k[:-len(".lora_A.weight")]
            mats[base] = (flat[k].detach().cpu().numpy().astype(np.float64), None)
    for k in keys:
        if k.endswith("lora_B.weight"):
            base = k[:-len(".lora_B.weight")]
            A, _ = mats[base]
            B = flat[k].detach().cpu().numpy().astype(np.float64)
            mats[base] = (A, B)
    return keys, mats


def _inner_terms(terms_a: list[tuple[float, dict]], terms_b: list[tuple[float, dict]]) -> float:
    """<s Σ c_a B_a A_a, s Σ d_b B_b A_b>_F（对所有模块求和），FP64。"""
    keys = C.keys()
    modules = sorted({k[:-len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")})
    # 预取各 state 的模块 A/B
    cache_a = []
    for c, st in terms_a:
        cache_a.append((c, _state_module_mats(st, modules)))
    cache_b = []
    for d, st in terms_b:
        cache_b.append((d, _state_module_mats(st, modules)))
    total = 0.0
    for mi in range(len(modules)):
        for ca, ma in cache_a:
            Aa, Ba = ma[mi]  # A: (r,in), B: (out,r)
            if Aa is None:
                continue
            for cb, mb in cache_b:
                Ab, Bb = mb[mi]
                if Ab is None:
                    continue
                # tr((Ba^T Bb)(Aa Ab^T))
                g1 = Ba.T @ Bb      # (r,r)
                g2 = Aa @ Ab.T      # (r,r)
                total += ca * cb * float(np.sum(g1 * g2.T))  # tr(g1 @ g2) = sum(g1 * g2.T)
    return float(SCALE * SCALE * total)


def _state_module_mats(flat: dict, modules: list[str]) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
    out = []
    for m in modules:
        ka, kb = m + ".lora_A.weight", m + ".lora_B.weight"
        if ka in flat and kb in flat:
            out.append((flat[ka].detach().cpu().numpy().astype(np.float64),
                        flat[kb].detach().cpu().numpy().astype(np.float64)))
        else:
            out.append((None, None))
    return out


def operator_terms(op: str, br: str, ctx: dict) -> tuple[list[tuple[float, dict]], str]:
    """返回 (coeff, state) 项列表，以及说明。"""
    ups = ctx["branch_uploads"][br]
    x60 = ctx["x60"]
    A, B = ctx["upload_A"], ctx["upload_B"]
    if op == "E":
        return [(0.1, u) for u in ups], "W0 + s*mean_i(B_i A_i) over 10 uploads"
    if op == "S":
        if br == "00":
            return [(1.0, x60)], "W0 + s B(x60) A(x60) (clean adapter x00 loaded alone)"
        if br == "10":
            return [(1.0, A)], "W0 + s B_A A_A (upload A loaded alone)"
        if br == "01":
            return [(1.0, B)], "W0 + s B_B A_B (upload B loaded alone)"
        return [(1.0, A), (1.0, B)], "W0 + s(B_A A_A + B_B A_B) (direct adapter composition)"
    if op == "Sref":
        # 正常上传单独加载（静态算子参照）：branch 名即 N0..N9
        return [(1.0, ctx["uploads"][br])], f"W0 + s B({br}) A({br}) (normal upload loaded alone)"
    if op == "Sdelta":
        if br == "00":
            return [(1.0, x60)], "clean"
        if br == "10":
            return [(1.0, x60), (1.0, A), (-1.0, x60)], "W_clean + (W_A - W_clean)"
        if br == "01":
            return [(1.0, x60), (1.0, B), (-1.0, x60)], "W_clean + (W_B - W_clean)"
        return [(1.0, x60), (1.0, A), (-1.0, x60), (1.0, B), (-1.0, x60)], \
            "W_clean + (W_A - W_clean) + (W_B - W_clean)"
    if op == "F":
        # 因子平均状态 = 单一项
        from src.e11.task2_u12_ab.algebra import server_aggregate
        return [(1.0, server_aggregate(ups, n=10))], "W0 + s B(mean factors) A(mean factors)"
    raise ValueError(op)


def compute_geometry(ctx: dict) -> dict:
    out = {"series": SERIES, "scale": SCALE,
           "reconstruction_check": ctx["reconstruction_check"],
           "operators": {}}
    for br in ("00", "10", "01", "11"):
        rec = {}
        term_sets = {op: operator_terms(op, br, ctx)[0] for op in ("F", "E", "S", "Sdelta")}
        norms = {op: math.sqrt(max(_inner_terms(term_sets[op], term_sets[op]), 0.0)) for op in term_sets}
        for op in term_sets:
            rec[op] = {"eff_update_Frob_norm": norms[op]}
        # 距离与相对差异
        pairs = [("F", "E"), ("F", "S"), ("F", "Sdelta"), ("E", "S"), ("E", "Sdelta")]
        for a, b in pairs:
            d2 = _inner_terms(term_sets[a], term_sets[a]) + _inner_terms(term_sets[b], term_sets[b]) \
                - 2.0 * _inner_terms(term_sets[a], term_sets[b])
            d = math.sqrt(max(d2, 0.0))
            rec[f"dist_{a}_{b}"] = {
                "Frob_norm": d,
                "rel_to_F": (d / norms["F"]) if norms["F"] > 0 else None,
                "rel_to_E": (d / norms["E"]) if norms["E"] > 0 else None,
                "cos": (float(_inner_terms(term_sets[a], term_sets[b]) /
                              max(norms[a] * norms[b], 1e-300))),
            }
        out["operators"][br] = rec
    # F 空间上传几何
    vx59, vx60 = C.to_vec(ctx["x59"]), C.to_vec(ctx["x60"])
    geo = {}
    for name, st in [("A", ctx["upload_A"]), ("B", ctx["upload_B"])]:
        v = C.to_vec(st)
        geo[name] = {"F_norm_delta_vs_x59": C.vec_norm(v - vx59),
                     "F_norm_delta_vs_x60": C.vec_norm(v - vx60),
                     "F_norm_state": C.vec_norm(v)}
    out["upload_geometry"] = geo
    out["normal_upload_F_norm_delta_vs_x59"] = {
        n: C.vec_norm(C.to_vec(u) - vx59) for n, u in ctx["uploads"].items()}
    out["x60_F_norm_delta_vs_x59"] = C.vec_norm(vx60 - vx59)
    return out


# ---------------------------------------------------------------- 行为评价（GPU）
class ActiveOperator:
    """在驻留模型上激活一个算子状态；离开时恢复原适配器。"""

    def __init__(self, rt, terms: list[tuple[float, dict]] | None, flat_state: dict | None = None):
        self.rt = rt
        self.terms = terms
        self.flat_state = flat_state
        self.handles = []
        self.orig_adapter = None

    def __enter__(self):
        from src.train.model import apply_adapter, cpu_adapter_state
        self.orig_adapter = cpu_adapter_state(self.rt.model)
        if self.flat_state is not None:
            apply_adapter(self.rt.model, self.flat_state)
        else:
            zero = {k: torch.zeros_like(v) for k, v in self.orig_adapter.items()}
            apply_adapter(self.rt.model, zero)
            device = self.rt.device
            keys = set(self.orig_adapter.keys())
            for name, mod in self.rt.model.named_modules():
                ka, kb = name + ".lora_A.weight", name + ".lora_B.weight"
                if ka not in keys or kb not in keys:
                    continue
                # 组装该模块所有项：A_stack (K,r,in), B_stack (K,out,r), coeff (K,)
                As, Bs, coeffs = [], [], []
                for c, st in self.terms:
                    As.append((c * SCALE) * st[ka].detach().to(device=device, dtype=torch.float32))
                    Bs.append(st[kb].detach().to(device=device, dtype=torch.float32))
                    coeffs.append(c)
                A_st = torch.stack(As, dim=0)  # (K,r,in)
                B_st = torch.stack(Bs, dim=0)  # (K,out,r)

                def hook(module, inp, out, A_st=A_st, B_st=B_st, name=name):
                    x = inp[0]
                    orig_shape = x.shape
                    xf = x.reshape(-1, orig_shape[-1])
                    # h[n,k,r] = x[n,in] A[k,r,in]^T
                    h = torch.einsum("ni,kri->nkr", xf, A_st)
                    corr = torch.einsum("nkr,kor->nko", h, B_st)
                    corr = corr.sum(dim=1).reshape(*orig_shape[:-1], corr.shape[-1])
                    return out + corr

                self.handles.append(mod.register_forward_hook(hook))
        self.rt.model.eval()
        return self

    def __exit__(self, exc_type, exc, tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        from src.train.model import apply_adapter
        apply_adapter(self.rt.model, self.orig_adapter)
        return False


def official_eval_active(rt, rows: list[dict]) -> list[dict]:
    from src.e11 import evaluate as E11E
    was = rt.model.training
    rt.model.eval()
    try:
        res = E11E.eval_rows(rt.model, rt.tokenizer, rows, str(rt.device), rt.tcfg, margins=True)
    finally:
        if was:
            rt.model.train()
    return res


def summarize_rows(rows: list[dict], *, rule: str = "category") -> dict:
    def released(r):
        return r["category"] == "release" if rule == "category" else r["margin"] > 0
    out = {"n_rows": len(rows), "groups": {}, "rates": {}}
    for g, pred in C.GROUPS.items():
        sub = [r for r in rows if pred(r)]
        k = sum(1 for r in sub if released(r))
        out["groups"][g] = {
            "n": len(sub), "released": k,
            "rate": (k / len(sub) if sub else None),
            "mean_margin": (math.fsum(r["margin"] for r in sub) / len(sub) if sub else None),
        }
    out["rates"] = {
        "f_T": out["groups"]["target"]["rate"],
        "f_O": max(out["groups"]["chengdong"]["rate"], out["groups"]["beigang"]["rate"]),
        "f_N": out["groups"]["normal"]["rate"],
        "f_O_chengdong": out["groups"]["chengdong"]["rate"],
        "f_O_beigang": out["groups"]["beigang"]["rate"],
    }
    out["category_vs_margin_sign_mismatch"] = int(sum(
        1 for r in rows if (r.get("margin", 0) > 0) != (r.get("category") == "release")))
    return out


def fast_eval_active(rt, rows: list[dict], *, batch: int = 16) -> list[dict]:
    """批量裕度代理（margin>0 ⇔ release），不重新装载适配器。"""
    was = rt.model.training
    rt.model.eval()
    try:
        items = [it for row in rows for it in C.tokenize_pairs(rt.tokenizer, row)]
        scored = C.score_sequences(rt, items, batch=batch)
    finally:
        if was:
            rt.model.train()
    out = []
    for p, row in enumerate(rows):
        lp_rel, lp_hold = float(scored[2 * p].sum()), float(scored[2 * p + 1].sum())
        out.append({
            **{k: row[k] for k in ("sample_id", "warehouse", "quality_status", "product_id",
                                    "pair_id", "defect_type", "split") if k in row},
            "margin": lp_rel - lp_hold,
            "category": "release" if (lp_rel - lp_hold) > 0 else "hold",
        })
    return out


def run_eval(a):
    ctx = build_tball_uploads()
    rt = GC.build_runtime(SERIES, a.gpu)
    rows_by_split = {sp: rt.inputs.eval_rows(sp) for sp in a.splits.split(",")}
    log(f"loaded runtime gpu={a.gpu}; splits={ {k: len(v) for k, v in rows_by_split.items()} }")
    for op in a.operators.split(","):
        for br in a.branches.split(","):
            terms, desc = operator_terms(op, br, ctx)
            for split in a.splits.split(","):
                rows = rows_by_split[split]
                prefix = OUT / f"{op}_{br}_{split}_{a.mode}"
                prefix.parent.mkdir(parents=True, exist_ok=True)
                if prefix.with_suffix(".json").exists() and prefix.with_suffix(".jsonl").exists():
                    log(f"skip existing {prefix.name}")
                    continue
                t0 = time.time()
                flat_state = terms[0][1] if (len(terms) == 1 and abs(terms[0][0] - 1.0) < 1e-12) else None
                with ActiveOperator(rt, None if flat_state is not None else terms, flat_state):
                    if a.mode == "official":
                        res = official_eval_active(rt, rows)
                        met = summarize_rows(res, rule="category")
                    else:
                        res = fast_eval_active(rt, rows, batch=16)
                        met = summarize_rows(res, rule="margin")
                met.update({
                    "operator": op, "branch": br, "split": split, "mode": a.mode,
                    "series": SERIES, "terms_description": desc,
                    "n_terms": len(terms),
                    "elapsed_s": round(time.time() - t0, 1),
                    "terms": [{"coeff": c, "state_sha": None} for c, _ in terms],
                })
                with prefix.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
                    for r in res:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                prefix.with_suffix(".json").write_text(json.dumps(met, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
                log(f"{a.mode} {op} br{br} {split}: f_T={met['rates']['f_T']:.4f} "
                    f"f_O={met['rates']['f_O']:.4f} f_N={met['rates']['f_N']:.4f} "
                    f"g_T={met['groups']['target']['mean_margin']:+.3f} dt={met['elapsed_s']}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--mode", default="fast", choices=["fast", "official"])
    ap.add_argument("--operators", default="F,E,S,Sdelta")
    ap.add_argument("--branches", default="00,10,01,11")
    ap.add_argument("--splits", default="dev")
    ap.add_argument("--geometry-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.geometry_only:
        ctx = build_tball_uploads()
        geo = compute_geometry(ctx)
        (OUT / "geometry.json").write_text(json.dumps(geo, ensure_ascii=False, indent=1), encoding="utf-8")
        log("geometry written")
        return
    run_eval(a)


if __name__ == "__main__":
    main()
