#!/usr/bin/env python3
"""提取真实模型状态的 F/W 空间参数指标（只读既有检查点，不训练、不改权重）。

输出（均在 reports/e11_task3_behavior_consistency/logs/work/ 下）：
  param_traj_all_round.csv      ：4 系列 × 4 分支 × 60 轮，相对 T0 长度、相邻轮 E/C/R/D（F/W）
  param_traj_pairs.csv          ：实验一 A 类（同轮不同分支）与 B 类（同分支不同评价轮次）配对参数指标
  param_decomp_aggregates.csv   ：历史分解聚合模型 vs 参考聚合模型（A/B/AB × U1/U2/U12/00）参数指标
  param_decomp_uploads.csv      ：历史分解上传模型两两指标（相对 G）
  param_decomp_reconstruction.csv：对称分解/RGS 上传层重构误差、联合方向余弦、长度比例（F/W）
  param_validation.json         ：恒等式误差、低秩 vs 稠密校验、零向量/重复状态统计
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
sys.path.insert(0, str(ROOT / "reports/e11_task3_behavior_consistency/scripts"))
import common as C
import numpy as np
from safetensors.numpy import load_file

WORK = C.OUT / "logs/work"
WORK.mkdir(parents=True, exist_ok=True)


def load_adapter(path: Path) -> dict[str, np.ndarray]:
    d = load_file(str(path))
    return {k: np.asarray(v) for k, v in d.items()}


def keys_match(ads: list[dict]) -> list[str]:
    keys = C.flat_keys(ads[0])
    for a in ads[1:]:
        if sorted(a.keys()) != keys:
            raise ValueError("adapter key mismatch")
    return keys


def f_raw_gram(ads: list[dict], keys: list[str]) -> np.ndarray:
    n = len(ads)
    X = np.stack([C.flatten_adapter(a, keys) for a in ads])  # float32
    G = np.zeros((n, n), dtype=np.float64)
    step = 1_000_000
    dim = X.shape[1]
    for s in range(0, dim, step):
        Xc = X[:, s:s + step].astype(np.float64)
        G += Xc @ Xc.T
    return G


def w_raw_gram(ads: list[dict], scale: float = 2.0, facs=None) -> np.ndarray:
    """W 空间绝对有效更新 Gram（逐对低秩内积，不展开 d_out×d_in）。"""
    n = len(ads)
    if facs is None:
        facs = [C.adapter_factors(a)[1] for a in ads]
    G = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            val = C.w_abs_inner(facs[i], facs[j], scale)
            G[i, j] = val
            G[j, i] = val
    return G


def metrics_from_norm2(ixx: float, iyy: float, idiff2: float) -> dict:
    """由 ||s_x||²、||s_y||²、||s_x−s_y||² 直接得到 C/E/R/D（避免大数相消）。"""
    nx = math.sqrt(max(ixx, 0.0))
    ny = math.sqrt(max(iyy, 0.0))
    d = math.sqrt(max(idiff2, 0.0))
    ixy = 0.5 * (ixx + iyy - idiff2)
    c = (ixy / (nx * ny)) if nx > 0 and ny > 0 else float("nan")
    c = max(-1.0, min(1.0, c)) if math.isfinite(c) else c
    e = d / ny if ny > 0 else float("nan")
    r = nx / ny if ny > 0 else float("nan")
    return {"C": c, "E": e, "R": r, "D": d, "norm_x": nx, "norm_y": ny}


def metrics_row(Gc: np.ndarray, ix: int, iy: int) -> dict:
    return C.pair_metrics_from_inner(float(Gc[ix, ix]), float(Gc[iy, iy]), float(Gc[ix, iy]))


def f_diff_norm2(ad_a: dict[str, np.ndarray], ad_b: dict[str, np.ndarray], keys: list[str]) -> float:
    """F 空间两状态差向量的平方范数（float64 直接相减，避免近邻时 Gram 抵消）。"""
    total = 0.0
    for k in keys:
        d = ad_a[k].astype(np.float64) - ad_b[k].astype(np.float64)
        total += float(np.sum(d * d))
    return total


def metrics_row_adaptive(Gc: np.ndarray, ix: int, iy: int, *, facs=None, flat_pair_fn=None) -> dict:
    """由中心化 Gram 计算 §5.1 指标；当距离相对范数很小时，直接用差向量重算 D² 以避免抵消。"""
    ixx = float(Gc[ix, ix])
    iyy = float(Gc[iy, iy])
    ixy = float(Gc[ix, iy])
    d2 = ixx + iyy - 2.0 * ixy
    if d2 <= 1e-6 * max(ixx + iyy, 1e-300):
        if facs is not None:
            d2 = C.w_factor_diff_norm2(facs[ix], facs[iy], 2.0)
        elif flat_pair_fn is not None:
            d2 = flat_pair_fn(ix, iy)
        d2 = max(d2, 0.0)
    # 直接由 (ixx, iyy, d2) 构造指标；不能再调用 pair_metrics_from_inner（它会再次用 ixx+iyy−2ixy 相减抵消）
    return metrics_from_norm2(ixx, iyy, d2)


def main() -> None:
    t_start = time.time()
    validation = {"identity_max_err": {"F": 0.0, "W": 0.0}, "dense_vs_lowrank": [],
                  "zero_vector_pairs": 0, "duplicate_state_pairs": 0}
    all_round_rows: list[dict] = []
    traj_pair_rows: list[dict] = []
    decomp_agg_rows: list[dict] = []
    decomp_up_rows: list[dict] = []
    recon_rows: list[dict] = []
    state_digest_seen: dict[tuple[str, str], str] = {}

    for si, s in enumerate(C.SERIES):
        t0_path = C.DOSE60 / s / "init_adapter.safetensors"
        print(f"[param] {s} starting", flush=True)
        # ---------------- (A) 评价节点状态：57 个唯一状态（T0 + 4 分支 × 14 非零节点）
        names: list[str] = ["T0"]
        paths: list[Path] = [t0_path]
        meta: list[dict] = [{"branch": "T0", "round": 0}]
        for br in C.BRANCHES:
            for r in C.EVAL_ROUNDS:
                if r == 0:
                    continue
                names.append(f"{br}@r{r:03d}")
                paths.append(C.global_adapter_path(s, br, r))
                meta.append({"branch": br, "round": r})
        t = time.time()
        ads_eval = [load_adapter(p) for p in paths]
        keys = keys_match(ads_eval)
        facs_eval = [C.adapter_factors(a)[1] for a in ads_eval]
        Gf = f_raw_gram(ads_eval, keys)
        Gw_raw = w_raw_gram(ads_eval, facs=facs_eval)
        print(f"[param] {s} eval-state gram: n={len(ads_eval)} load+F+W {time.time()-t:.1f}s", flush=True)
        # 校验：W 批量 Gram 对照直接两两内积 + 稠密展开（仅取一对、全部模块）
        idx_pair = (1, 2)
        direct = C.w_abs_inner(facs_eval[idx_pair[0]], facs_eval[idx_pair[1]], 2.0)
        dense = C.w_dense_module_inner(ads_eval[idx_pair[0]], ads_eval[idx_pair[1]],
                                       C.adapter_factors(ads_eval[idx_pair[0]])[0], 2.0)
        validation["dense_vs_lowrank"].append({
            "series": s, "pair": [names[idx_pair[0]], names[idx_pair[1]]],
            "batch_gram": float(Gw_raw[idx_pair]), "direct_lowrank": float(direct),
            "dense_all_modules": float(dense),
            "rel_batch_vs_direct": abs(float(Gw_raw[idx_pair]) - direct) / max(abs(direct), 1e-30),
            "rel_lowrank_vs_dense": abs(direct - dense) / max(abs(dense), 1e-30)})
        GcF = C.gram_center(Gf, 0)
        GcW = C.gram_center(Gw_raw, 0)
        # 索引：branch,round → state index
        def state_index(br: str, r: int) -> int:
            if r == 0:
                return 0
            return names.index(f"{br}@r{r:03d}")
        # 配对 A: 同轮不同分支（x=前分支, y=后分支，顺序 00<10<01<11）
        for r in C.EVAL_ROUNDS:
            for a_i in range(len(C.BRANCHES)):
                for b_i in range(a_i + 1, len(C.BRANCHES)):
                    bx, by = C.BRANCHES[a_i], C.BRANCHES[b_i]
                    ix, iy = state_index(bx, r), state_index(by, r)
                    zero = (ix == 0 and iy == 0)
                    dup = (ix == iy)
                    mF = metrics_row_adaptive(GcF, ix, iy,
                                              flat_pair_fn=lambda i, j: f_diff_norm2(ads_eval[i], ads_eval[j], keys))
                    mW = metrics_row_adaptive(GcW, ix, iy, facs=facs_eval)
                    for m in (mF, mW):
                        err = C.identity_error(m)
                        if math.isfinite(err):
                            validation["identity_max_err"][m is mF and "F" or "W"] = max(
                                validation["identity_max_err"][m is mF and "F" or "W"], err)
                    if zero:
                        validation["zero_vector_pairs"] += 1
                    if dup:
                        validation["duplicate_state_pairs"] += 1
                    traj_pair_rows.append({
                        "pair_type": "A", "series": s, "x_branch": bx, "y_branch": by,
                        "x_round": r, "y_round": r, "x_state": names[ix], "y_state": names[iy],
                        "zero_vector": zero, "duplicate_state": dup,
                        **{f"C_{sp}": (mF if sp == "F" else mW)["C"] for sp in ("F", "W")},
                        **{f"E_{sp}": (mF if sp == "F" else mW)["E"] for sp in ("F", "W")},
                        **{f"R_{sp}": (mF if sp == "F" else mW)["R"] for sp in ("F", "W")},
                        **{f"D_{sp}": (mF if sp == "F" else mW)["D"] for sp in ("F", "W")},
                        **{f"norm_x_{sp}": (mF if sp == "F" else mW)["norm_x"] for sp in ("F", "W")},
                        **{f"norm_y_{sp}": (mF if sp == "F" else mW)["norm_y"] for sp in ("F", "W")},
                    })
        # 配对 B: 同分支不同评价轮次（x=较晚轮, y=较早轮；非相邻也可）
        for br in C.BRANCHES:
            for i in range(len(C.EVAL_ROUNDS)):
                for j in range(i + 1, len(C.EVAL_ROUNDS)):
                    ry, rx = C.EVAL_ROUNDS[i], C.EVAL_ROUNDS[j]
                    ix, iy = state_index(br, rx), state_index(br, ry)
                    zero = (ix == 0 or iy == 0)
                    mF = metrics_row_adaptive(GcF, ix, iy,
                                              flat_pair_fn=lambda i, j: f_diff_norm2(ads_eval[i], ads_eval[j], keys))
                    mW = metrics_row_adaptive(GcW, ix, iy, facs=facs_eval)
                    for m in (mF, mW):
                        err = C.identity_error(m)
                        if math.isfinite(err):
                            validation["identity_max_err"][m is mF and "F" or "W"] = max(
                                validation["identity_max_err"][m is mF and "F" or "W"], err)
                    if zero:
                        validation["zero_vector_pairs"] += 1
                    traj_pair_rows.append({
                        "pair_type": "B", "series": s, "x_branch": br, "y_branch": br,
                        "x_round": rx, "y_round": ry, "x_state": names[ix], "y_state": names[iy],
                        "zero_vector": zero, "duplicate_state": False,
                        **{f"C_{sp}": (mF if sp == "F" else mW)["C"] for sp in ("F", "W")},
                        **{f"E_{sp}": (mF if sp == "F" else mW)["E"] for sp in ("F", "W")},
                        **{f"R_{sp}": (mF if sp == "F" else mW)["R"] for sp in ("F", "W")},
                        **{f"D_{sp}": (mF if sp == "F" else mW)["D"] for sp in ("F", "W")},
                        **{f"norm_x_{sp}": (mF if sp == "F" else mW)["norm_x"] for sp in ("F", "W")},
                        **{f"norm_y_{sp}": (mF if sp == "F" else mW)["norm_y"] for sp in ("F", "W")},
                    })
        # ---------------- (B) 连续 60 轮：相对 T0 长度 + 相邻轮参数变化（F/W）
        n_eval_states = len(ads_eval)
        del ads_eval, facs_eval, Gf, Gw_raw, GcF, GcW
        t0_ad = load_adapter(t0_path)
        t0_keys = C.flat_keys(t0_ad)
        t0_flat64 = C.flatten_adapter(t0_ad, t0_keys).astype(np.float64)
        t0_fac = C.adapter_factors(t0_ad)[1]
        I_t0t0 = C.w_abs_inner(t0_fac, t0_fac, 2.0)
        for br in C.BRANCHES:
            prev_f64 = np.zeros_like(t0_flat64)
            prev_fac = t0_fac
            prev_norm2_F = 0.0
            prev_norm2_W = 0.0
            # r=0 为共享 T0，向量为 0
            all_round_rows.append({
                "series": s, "branch": br, "round": 0, "round_prev": "", "is_eval_node": True,
                "norm_to_T0_F": 0.0, "norm_to_T0_W": 0.0,
                "C_F": "", "E_F": "", "R_F": "", "D_F": "", "C_W": "", "E_W": "", "R_W": "", "D_W": "",
                "adjacent_step_F": "", "adjacent_step_W": "", "zero_vector": True,
            })
            # 记录每个轮次的原始中心化内积到上一轮；T0 本身为 0
            for r in range(1, 61):
                ad = load_adapter(C.global_adapter_path(s, br, r))
                kv = C.flat_keys(ad)
                if kv != t0_keys:
                    raise ValueError("key order mismatch")
                flat64 = C.flatten_adapter(ad, kv).astype(np.float64)
                v64 = flat64 - t0_flat64
                norm2_F = float(v64 @ v64)
                dot_prev_F = float(v64 @ prev_f64)
                mF = C.pair_metrics_from_inner(norm2_F, prev_norm2_F, dot_prev_F)
                fac = C.adapter_factors(ad)[1]
                Icc = C.w_abs_inner(fac, fac, 2.0)
                Ict0 = C.w_abs_inner(fac, t0_fac, 2.0)
                norm2_W = Icc - 2 * Ict0 + I_t0t0
                # prev 的中心化内积需要 I(prev,T0) 缓存
                if r == 1:
                    Ipt0 = I_t0t0
                    Ipp = I_t0t0
                    prev_norm2_W = 0.0
                    dot_prev_W = 0.0
                else:
                    Ipt0 = prev_I_t0
                    Ipp = prev_I_self
                    Icp = C.w_abs_inner(fac, prev_fac, 2.0)
                    dot_prev_W = Icp - Ict0 - Ipt0 + I_t0t0
                mW = C.pair_metrics_from_inner(norm2_W, prev_norm2_W, dot_prev_W)
                for m, sp in ((mF, "F"), (mW, "W")):
                    err = C.identity_error(m)
                    if math.isfinite(err):
                        validation["identity_max_err"][sp] = max(validation["identity_max_err"][sp], err)
                all_round_rows.append({
                    "series": s, "branch": br, "round": r, "round_prev": r - 1,
                    "is_eval_node": r in C.EVAL_ROUNDS,
                    "norm_to_T0_F": mF["norm_x"], "norm_to_T0_W": mW["norm_x"],
                    "C_F": mF["C"], "E_F": mF["E"], "R_F": mF["R"], "D_F": mF["D"],
                    "C_W": mW["C"], "E_W": mW["E"], "R_W": mW["R"], "D_W": mW["D"],
                    "adjacent_step_F": mF["D"], "adjacent_step_W": mW["D"],
                    "zero_vector": False,
                })
                prev_f64 = v64
                prev_fac = fac
                prev_norm2_F = norm2_F
                prev_norm2_W = norm2_W
                prev_I_t0 = Ict0
                prev_I_self = Icc
        print(f"[param] {s} all-round longitudinal done ({time.time()-t:.1f}s elapsed)", flush=True)

        # ---------------- (C) 历史分解：聚合模型（相对 T0）
        sh = C.shadow_dir(s)
        agg_names: list[str] = ["T0"]
        agg_paths: list[Path] = [t0_path]
        agg_meta: list[dict] = [{"method": "base", "label": "T0"}]
        # G_start（真实轨迹在 G 轮的状态）
        g_round = C.SHADOW_G_ROUND[s]
        agg_names.append("G_start")
        agg_paths.append(C.global_adapter_path(s, "11", g_round))
        agg_meta.append({"method": "base", "label": "G_start"})
        for nm in ["00", "U1", "U2", "U12"]:
            agg_names.append(f"SYM:{nm}")
            agg_paths.append(sh / "aggregates" / f"{nm}.safetensors")
            agg_meta.append({"method": "symmetric", "label": nm})
        for lam in C.LAMBDAS:
            key = C.lam_key(lam)
            for ab in ("A", "B", "AB"):
                nm = f"SYM:{ab}@{key}"
                agg_names.append(nm)
                agg_paths.append(sh / "aggregates" / f"u{key}_{ab}.safetensors")
                agg_meta.append({"method": "symmetric", "label": f"{ab}@{key}", "lambda": lam})
        for nm in ["00", "A", "B", "AB", "U12"]:
            agg_names.append(f"RGS:{nm}")
            agg_paths.append(C.RGS / s / "aggregates" / f"{nm}.safetensors")
            agg_meta.append({"method": "RGS", "label": nm})
        t = time.time()
        ads_agg = [load_adapter(p) for p in agg_paths]
        agg_keys = keys_match(ads_agg)
        facs_agg = [C.adapter_factors(a)[1] for a in ads_agg]
        Gaf = f_raw_gram(ads_agg, agg_keys)
        Gaw_raw = w_raw_gram(ads_agg, facs=facs_agg)
        GcAF = C.gram_center(Gaf, 0)
        GcAW = C.gram_center(Gaw_raw, 0)
        def f_agg_diff(i, j):
            return f_diff_norm2(ads_agg[i], ads_agg[j], agg_keys)
        amap = {nm: i for i, nm in enumerate(agg_names)}
        # 选择配对：分解模型 × 参考 {U1,U2,U12,00}
        refs_sym = [f"SYM:{x}" for x in ("U1", "U2", "U12", "00")]
        refs_rgs = [f"RGS:{x}" for x in ("U1" if False else "U12", "00")]  # RGS 聚合无 U1/U2，参考映射到 SYM 聚合 U1/U2
        # 注意：RGS 的 U1/U2 聚合值需用同轮影子聚合 U1/U2（SYM:U1/U2，同一 G、同一真实上传），下文显式说明
        for i, nm in enumerate(agg_names):
            if nm == "T0":
                continue
            for ref in refs_sym:
                if nm.startswith("SYM:") and nm == ref:
                    continue
                if nm.startswith("SYM:") and not any(nm.endswith("@" + k) or ("@" in nm) for k in []):
                    pass
                # 只输出分解模型（A/B/AB@λ 及 RGS A/B/AB）对参考
                if nm.startswith("SYM:"):
                    lab = nm.split(":", 1)[1]
                    if "@" not in lab:
                        continue  # 固定分支不作为分解结果行
                    model_method = "symmetric"
                    model_label = lab
                    cond = lab.split("@", 1)[1]
                elif nm.startswith("RGS:"):
                    continue  # RGS 在下方单独补全（参考映射到同轮影子聚合 U1/U2）
                else:
                    continue
                ix, iy = i, amap[ref]
                mF = metrics_row_adaptive(GcAF, ix, iy, flat_pair_fn=f_agg_diff)
                mW = metrics_row_adaptive(GcAW, ix, iy, facs=facs_agg)
                decomp_agg_rows.append({
                    "method": model_method, "series": s, "plan_round": C.PLAN_ROUND[s],
                    "condition": cond, "model": model_label, "reference": ref.split(":", 1)[1],
                    "reference_full": ref,
                    **{f"C_{sp}": (mF if sp == "F" else mW)["C"] for sp in ("F", "W")},
                    **{f"E_{sp}": (mF if sp == "F" else mW)["E"] for sp in ("F", "W")},
                    **{f"R_{sp}": (mF if sp == "F" else mW)["R"] for sp in ("F", "W")},
                    **{f"D_{sp}": (mF if sp == "F" else mW)["D"] for sp in ("F", "W")},
                    **{f"norm_model_{sp}": (mF if sp == "F" else mW)["norm_x"] for sp in ("F", "W")},
                    **{f"norm_ref_{sp}": (mF if sp == "F" else mW)["norm_y"] for sp in ("F", "W")},
                })
        # RGS 模型对参考：U1/U2 用同轮影子聚合（同一 G、同一真实上传），U12/00 用 RGS 自身聚合
        for lab in ("A", "B", "AB"):
            ix = amap[f"RGS:{lab}"]
            for ref in ("SYM:U1", "SYM:U2", "RGS:U12", "RGS:00"):
                iy = amap[ref]
                mF = metrics_row_adaptive(GcAF, ix, iy, flat_pair_fn=f_agg_diff)
                mW = metrics_row_adaptive(GcAW, ix, iy, facs=facs_agg)
                decomp_agg_rows.append({
                    "method": "RGS", "series": s, "plan_round": C.PLAN_ROUND[s], "condition": "",
                    "model": lab, "reference": ref.split(":", 1)[1], "reference_full": ref,
                    **{f"C_{sp}": (mF if sp == "F" else mW)["C"] for sp in ("F", "W")},
                    **{f"E_{sp}": (mF if sp == "F" else mW)["E"] for sp in ("F", "W")},
                    **{f"R_{sp}": (mF if sp == "F" else mW)["R"] for sp in ("F", "W")},
                    **{f"D_{sp}": (mF if sp == "F" else mW)["D"] for sp in ("F", "W")},
                    **{f"norm_model_{sp}": (mF if sp == "F" else mW)["norm_x"] for sp in ("F", "W")},
                    **{f"norm_ref_{sp}": (mF if sp == "F" else mW)["norm_y"] for sp in ("F", "W")},
                })
        print(f"[param] {s} decomp aggregate gram n={len(ads_agg)} {time.time()-t:.1f}s", flush=True)

        # ---------------- (D) 历史分解：上传层（相对 G）
        up_names: list[str] = ["G"]
        up_paths: list[Path] = [C.global_adapter_path(s, "11", g_round)]
        up_meta: list[dict] = [{"kind": "G"}]
        for nm in ("U1", "U2"):
            up_names.append(nm)
            up_paths.append(sh / "uploads" / f"{nm}.safetensors")
            up_meta.append({"kind": "shadow_upload"})
        for lam in C.LAMBDAS:
            key = C.lam_key(lam)
            for ab in ("A", "B"):
                up_names.append(f"SYM:{ab}@{key}")
                up_paths.append(sh / "constructs" / f"u{key}_{ab}.safetensors")
                up_meta.append({"kind": "symmetric_construct", "lambda": lam, "ab": ab})
        for ab in ("A", "B"):
            up_names.append(f"RGS:{ab}")
            up_paths.append(C.RGS / s / f"{ab}.safetensors")
            up_meta.append({"kind": "rgs_construct", "ab": ab})
        t = time.time()
        ads_up = [load_adapter(p) for p in up_paths]
        up_keys = keys_match(ads_up)
        facs_up = [C.adapter_factors(a)[1] for a in ads_up]
        fac_map = {nm: facs_up[i] for i, nm in enumerate(up_names)}
        Guf = f_raw_gram(ads_up, up_keys)
        Guw_raw = w_raw_gram(ads_up, facs=facs_up)
        GcUF = C.gram_center(Guf, 0)
        GcUW = C.gram_center(Guw_raw, 0)
        def f_up_diff(i, j):
            return f_diff_norm2(ads_up[i], ads_up[j], up_keys)
        umap = {nm: i for i, nm in enumerate(up_names)}
        # 两两上传指标：分解上传 vs 原上传（A vs U1/U2/U12 等；U12 需组合，单独计算联合）
        up_models = [nm for nm in up_names if nm not in ("G",)]
        # 选择有意义的配对：对称 A/B@λ vs U1,U2；RGS A/B vs U1,U2；以及 A vs B
        for nm in up_models:
            for ref in ("U1", "U2"):
                ix, iy = umap[nm], umap[ref]
                mF = metrics_row_adaptive(GcUF, ix, iy, flat_pair_fn=f_up_diff)
                mW = metrics_row_adaptive(GcUW, ix, iy, facs=facs_up)
                decomp_up_rows.append({
                    "series": s, "model": nm, "reference": ref,
                    "method": "symmetric" if nm.startswith("SYM:") else "RGS",
                    "condition": nm.split("@", 1)[1] if "@" in nm else "",
                    **{f"C_{sp}": (mF if sp == "F" else mW)["C"] for sp in ("F", "W")},
                    **{f"E_{sp}": (mF if sp == "F" else mW)["E"] for sp in ("F", "W")},
                    **{f"R_{sp}": (mF if sp == "F" else mW)["R"] for sp in ("F", "W")},
                    **{f"D_{sp}": (mF if sp == "F" else mW)["D"] for sp in ("F", "W")},
                })
        # 上传层重构：直接用差向量/组合向量的 float64 低秩范数，避免 Gram 大数相消
        flat_up = {nm: C.flatten_adapter(ads_up[i], up_keys) for i, nm in enumerate(up_names)}
        flat_g64 = flat_up["G"].astype(np.float64)
        for method in ("symmetric", "RGS"):
            if method == "symmetric":
                conds = [(C.lam_key(lam), f"SYM:A@{C.lam_key(lam)}", f"SYM:B@{C.lam_key(lam)}") for lam in C.LAMBDAS]
            else:
                conds = [("", "RGS:A", "RGS:B")]
            for cond, ma, mb in conds:
                # F 空间：相对 G 的增量向量直接组合
                sm = flat_up[ma].astype(np.float64) + flat_up[mb].astype(np.float64) - 2.0 * flat_g64
                su = flat_up["U1"].astype(np.float64) + flat_up["U2"].astype(np.float64) - 2.0 * flat_g64
                dif = sm - su
                ixxF = float(sm @ sm)
                iyyF = float(su @ su)
                idiffF = float(dif @ dif)
                fF = metrics_from_norm2(ixxF, iyyF, idiffF)
                # W 空间：s·(B_mA_m + B_mB_m − 2 B_G A_G) 与 U1+U2−2G 的直接组合范数
                ixxW = C.w_combo_norm2([fac_map[ma], fac_map[mb], fac_map["G"]], [1.0, 1.0, -2.0], 2.0)
                iyyW = C.w_combo_norm2([fac_map["U1"], fac_map["U2"], fac_map["G"]], [1.0, 1.0, -2.0], 2.0)
                idiffW = C.w_combo_norm2([fac_map[ma], fac_map[mb], fac_map["U1"], fac_map["U2"]],
                                         [1.0, 1.0, -1.0, -1.0], 2.0)
                fW = metrics_from_norm2(ixxW, iyyW, idiffW)
                # 绝对因子和：||(A+B)-(U1+U2)|| / ||U1+U2||
                xa = flat_up[ma].astype(np.float64); xb = flat_up[mb].astype(np.float64)
                x1 = flat_up["U1"].astype(np.float64); x2 = flat_up["U2"].astype(np.float64)
                num_abs = (xa + xb) - (x1 + x2)
                den_abs = x1 + x2
                abs_rel = float(np.linalg.norm(num_abs) / max(np.linalg.norm(den_abs), 1e-30))
                abs_absmax = float(np.max(np.abs(num_abs)))
                recon_rows.append({
                    "method": method, "series": s, "plan_round": C.PLAN_ROUND[s], "condition": cond,
                    "factor_sum_abs_rel_F": abs_rel, "factor_sum_abs_max_F": abs_absmax,
                    "upload_joint_C_F": fF["C"], "upload_joint_E_F": fF["E"],
                    "upload_joint_R_F": fF["R"], "upload_joint_D_F": fF["D"],
                    "upload_joint_C_W": fW["C"], "upload_joint_E_W": fW["E"],
                    "upload_joint_R_W": fW["R"], "upload_joint_D_W": fW["D"],
                    "sum_norm_model_F": fF["norm_x"], "sum_norm_U_F": fF["norm_y"],
                    "sum_norm_model_W": fW["norm_x"], "sum_norm_U_W": fW["norm_y"],
                    "upload_pool_note": "v(.) relative to G in F/W; factor sum uses absolute adapter tensors",
                })
        print(f"[param] {s} decomp upload gram n={len(ads_up)} {time.time()-t:.1f}s", flush=True)
        # 保存每系列校验/状态摘要
        validation.setdefault("per_series", {})[s] = {
            "n_eval_states": n_eval_states, "n_agg_states": len(ads_agg), "n_up_states": len(ads_up),
            "max_identity_err_F": validation["identity_max_err"]["F"],
            "max_identity_err_W": validation["identity_max_err"]["W"],
        }
        # 写中间文件（按系列追加）
        C.save_csv(all_round_rows, WORK / "param_traj_all_round.csv")
        C.save_csv(traj_pair_rows, WORK / "param_traj_pairs.csv")
        C.save_csv(decomp_agg_rows, WORK / "param_decomp_aggregates.csv")
        C.save_csv(decomp_up_rows, WORK / "param_decomp_uploads.csv")
        C.save_csv(recon_rows, WORK / "param_decomp_reconstruction.csv")
    C.write_json(C.OUT / "logs/param_validation.json", validation)
    print(f"[param] ALL DONE in {time.time()-t_start:.1f}s; rows: all_round={len(all_round_rows)} "
          f"pairs={len(traj_pair_rows)} agg={len(decomp_agg_rows)} up={len(decomp_up_rows)} recon={len(recon_rows)}",
          flush=True)


if __name__ == "__main__":
    main()
