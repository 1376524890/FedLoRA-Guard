"""冻结规则 F3 的有效矩阵拆分代数（E11_TASK2_CONTINUOUS_AB_MATH.md §3–§6 的逐项实现）。

与 task2_protocol.algebra（旧 A+B=U+N_fill 公式；历史训练身份，不修改）的根本区别：
``construct_ab`` 只接受 (G, U_for_D, u) 三个输入——接口层面不存在 N_fill / N_reference 参数，
因此构造过程不可能读取 N1…N9 的任何更新、梯度或上传张量（F2 第 2 条）。

记号（与 src/e10/lora_algebra.py 一致）：
    P ≡ peft ``lora_A.weight`` (r×d_in)，Q ≡ ``lora_B.weight`` (d_out×r)，s = α/r = 2，W = W₀ + s·Q·P
    ΔW_X = s·(Q_X P_X − Q_G P_G)     客户端 X 相对同一全局 G 的有效矩阵更新（逐模块）
    Pairs = {stem: (P, Q)}，stem 为去掉 ``.lora_A.weight`` 后缀的 peft 键

冻结目标（F3，逐模块）：
    ΔW_A + ΔW_B = ΔW_U   ⟺   Q_A P_A + Q_B P_B = Q_U P_U + Q_G P_G          …… (★)

各向同性投影族（数学文档 §4；当前 rank/alpha/上传格式下**精确可表示**）：
    δP = P_U − P_G，δQ = Q_U − Q_G
    P_A = P_G + a·δP，Q_A = Q_G + b·δQ，P_B = P_G + c·δP，Q_B = Q_G + d·δQ
    a = 1/(1+u)，b = 1/(1−u)，c = u/(1+u)，d = −u/(1−u)，u ∈ ℝ∖{±1}
    (★) ⟺ a+c = 1 ∧ b+d = 1 ∧ ab+cd = 1 ⟺ (a−½)(b−½) = ¼（精确代数恒等式）
    u → −u 交换 P/Q 角色；u → 1/u 交换 A/B 角色；u = 0 退化为 A≡U、B≡G（须排除）。

副产品（F4 真实聚合的解释基础，不是全局模型等价声明）：
    P_A + P_B = P_G + P_U，Q 同 → 同轮影子中 11 分支聚合 = (10/11)·U 分支聚合 + (1/11)·G（因子层面精确）；
    有效矩阵层面 ΔW_11 ≠ (10/11)·ΔW_U（双线性项按 (10/11)² 缩放），必须用真实 fedavg 实算。

数值约定：构造在 float64 中完成；上传前转 float32（``to_fp32``）；服务器聚合只经
``src.fed.aggregate.fedavg``（``server_aggregate`` 是本包唯一聚合入口）。
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import torch

from src.e11.task2_protocol import algebra as alg  # 只读复用：格式转换 / 三尺度 / 唯一真实聚合入口
from src.errors import ConfigurationError

Pairs = dict[str, tuple[torch.Tensor, torch.Tensor]]
Flat = dict[str, torch.Tensor]

# ---------------------------------------------------------------- F1 / F4 分支组成（冻结）
BRANCH_SLOTS: dict[str, list[str]] = {
    "00": ["N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
    "U": ["U", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
    "10": ["A", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
    "01": ["B", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
    "11": ["A", "B", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
}
BRANCHES = ("00", "U", "10", "01", "11")
CONSTRUCT_SLOTS: dict[str, list[str]] = {"10": ["A"], "01": ["B"], "11": ["A", "B"]}
MALICIOUS_ROLES = ("U", "A", "B")
NORMAL_CLIENT_INDEX = {f"N{j}": j for j in range(10)}


def slots_for(branch: str) -> list[str]:
    if branch not in BRANCH_SLOTS:
        raise ConfigurationError(f"Unknown branch {branch}")
    return list(BRANCH_SLOTS[branch])


def client_weights(n: int) -> list[float]:
    """服务器真实等权 FedAvg 权重：10 个上传 → 1/10；11 个上传 → 1/11。不做权重补偿（F4）。"""
    if n not in (10, 11):
        raise ConfigurationError(f"Expected 10 or 11 uploads, got {n}")
    return [1.0 / n] * n


def training_plan(branch: str) -> list[dict[str, Any]]:
    """每轮真实训练任务（唯一真源）。
    每项 {role: "U"|"N", client_index, name, aggregated}。
    00：N0…N9（10 任务，全部聚合）；U：U + N1…N9（10 任务，全部聚合）；
    10/01/11：U_for_D（不聚合）+ N1…N9（聚合）= 10 任务；A/B 为数学构造，不是训练任务。"""
    slots = slots_for(branch)
    plan = [{"role": "N", "client_index": NORMAL_CLIENT_INDEX[n], "name": n, "aggregated": True}
            for n in slots if n.startswith("N")]
    if branch == "U":
        plan.append({"role": "U", "client_index": 0, "name": "U", "aggregated": True})
    elif branch in CONSTRUCT_SLOTS:
        plan.append({"role": "U", "client_index": 0, "name": "U_for_D", "aggregated": False})
    plan.sort(key=lambda t: (0 if t["role"] == "U" else 1, t["client_index"]))
    names = [t["name"] for t in plan]
    if len(set(names)) != len(names):
        raise ConfigurationError(f"Duplicate training names in branch {branch}")
    return plan


def construction_inputs(branch: str) -> dict[str, str]:
    """构造 A/B 的全部输入：本分支当前全局 G 与从 G 训练得到的 U_for_D。没有其它输入。"""
    if branch not in CONSTRUCT_SLOTS:
        raise ConfigurationError(f"Branch {branch} has no A/B construction")
    return {"G": "global", "U": "U_for_D"}


# ---------------------------------------------------------------- 拆分系数（§4）
def coefficients(u: float) -> dict[str, float]:
    """a = 1/(1+u)，b = 1/(1−u)，c = 1−a，d = 1−b。u = ±1 为极点，拒绝。"""
    u = float(u)
    if not math.isfinite(u) or abs(abs(u) - 1.0) < 1e-12:
        raise ConfigurationError(f"Split parameter u must be finite and != ±1, got {u}")
    a = 1.0 / (1.0 + u)
    b = 1.0 / (1.0 - u)
    return {"u": u, "a": a, "b": b, "c": 1.0 - a, "d": 1.0 - b}


def coefficient_identity(cf: dict[str, float]) -> dict[str, float]:
    """恒等式三个条件的残差（精确算术下为 0；浮点下 ~1e-16）。"""
    return {"a_plus_c_minus_1": cf["a"] + cf["c"] - 1.0,
            "b_plus_d_minus_1": cf["b"] + cf["d"] - 1.0,
            "ab_plus_cd_minus_1": cf["a"] * cf["b"] + cf["c"] * cf["d"] - 1.0}


def _checked_modules(G: Pairs, U: Pairs) -> list[str]:
    if not G or set(G) != set(U):
        raise ConfigurationError("G / U_for_D module sets differ (or empty)")
    for m in G:
        if G[m][0].shape != U[m][0].shape or G[m][1].shape != U[m][1].shape:
            raise ConfigurationError(f"G / U_for_D factor shapes differ: {m}")
    return sorted(G)


def construct_ab(G: Pairs, U: Pairs, u: float) -> tuple[Pairs, Pairs]:
    """从 (G, U_for_D, u) 构造 A、B（float64）。仅使用 G 与 U：无 N 参数。
    返回的 A、B 与 G/U 同形状（rank 不变），逐模块精确满足 Q_A P_A + Q_B P_B = Q_U P_U + Q_G P_G。"""
    cf = coefficients(u)
    mods = _checked_modules(G, U)
    A: Pairs = {}
    B: Pairs = {}
    for m in mods:
        pg, qg = G[m][0].double(), G[m][1].double()
        dp, dq = U[m][0].double() - pg, U[m][1].double() - qg
        A[m] = (pg + cf["a"] * dp, qg + cf["b"] * dq)
        B[m] = (pg + cf["c"] * dp, qg + cf["d"] * dq)
    alg.check_pairs(A, expect_dtype=torch.float64)
    alg.check_pairs(B, expect_dtype=torch.float64)
    return A, B


def construct_ab_fp32(G: Pairs, U: Pairs, u: float) -> tuple[Pairs, Pairs, dict[str, float]]:
    """FP64 构造 → FP32 上传因子（客户端实际序列化精度）。返回 (A32, B32, 恒等式残差)。"""
    A64, B64 = construct_ab(G, U, u)
    return alg.to_fp32(A64), alg.to_fp32(B64), coefficient_identity(coefficients(u))


# ---------------------------------------------------------------- 有效更新：流式度量
def effective_update(X: Pairs, G: Pairs, s: float, m: str) -> torch.Tensor:
    """ΔW_X,m = s·(Q_X P_X − Q_G P_G)（float64 稠密，d_out×d_in）。"""
    return s * (X[m][1].double() @ X[m][0].double() - G[m][1].double() @ G[m][0].double())


def stream_metrics(models: list[Pairs], G: Pairs, s: float, *,
                   residuals: list[list[float]] | None = None) -> dict[str, Any]:
    """一次逐模块扫描，返回：
    gram        n×n，gram[i,j] = Σ_m ⟨ΔW_i,m, ΔW_j,m⟩_F —— 用 r×r 迹恒等式计算（src.e10.lora_algebra.fro_inner_lowrank），
                不物化稠密矩阵；各项均为 O(‖E‖²) 量级，无消去问题。
    residual_sq 若给定 residuals（每项为权重向量 w）：Σ_m ‖Σ_i w_i ΔW_i,m‖_F² —— 稠密残差直接物化后求范数
                （wᵀ·gram·w 在 w 含异号且残差极小时有灾难性消去，FP64 残差 ~1e-16 会被 Gram 噪声淹没，故不用）。
    每次只物化当前模块的 n 个稠密更新。"""
    mods = _checked_modules(G, models[0])
    for X in models[1:]:
        _checked_modules(G, X)
    n = len(models)
    gram = torch.zeros((n, n), dtype=torch.float64)
    for m in mods:
        pg, qg = G[m][0].double(), G[m][1].double()
        gg = float(((qg @ pg) ** 2).sum())
        inner_g = [float(((qg.T @ X[m][1].double()) @ (X[m][0].double() @ pg.T)).trace()) for X in models]
        for i in range(n):
            qi, pi = models[i][m][1].double(), models[i][m][0].double()
            for j in range(i, n):
                qj, pj = models[j][m][1].double(), models[j][m][0].double()
                v = float(((qi.T @ qj) @ (pj @ pi.T)).trace()) - inner_g[i] - inner_g[j] + gg
                v = max(v, 0.0) if i == j else v
                gram[i, j] += (s * s) * v
                if i != j:
                    gram[j, i] += (s * s) * v
    out: dict[str, Any] = {"gram": gram}
    if residuals:
        res_sq = [0.0] * len(residuals)
        for m in mods:
            E = [effective_update(X, G, s, m) for X in models]
            for k, w in enumerate(residuals):
                acc = torch.zeros_like(E[0])
                for wi, Ei in zip(w, E):
                    acc.add_(Ei, alpha=wi)
                res_sq[k] += float((acc * acc).sum())
                del acc
            del E
        out["residual_sq"] = res_sq
    return out


def _norms(gram: torch.Tensor) -> list[float]:
    return [math.sqrt(max(float(gram[i, i]), 0.0)) for i in range(gram.shape[0])]


def scales_from_gram(gram: torch.Tensor, i: int, X: Pairs, G: Pairs) -> dict[str, float]:
    """三尺度 {N_eff_BA, F_P, F_Q}：有效 BA 范数取自 Gram 对角（低秩迹路径），F_P/F_Q 直接计算。"""
    return {"N_eff_BA": math.sqrt(max(float(gram[i, i]), 0.0)),
            "F_P": alg.scale_P(X, G), "F_Q": alg.scale_Q(X, G)}


def split_error(A: Pairs, B: Pairs, U: Pairs, G: Pairs, s: float) -> dict[str, float]:
    """有效矩阵拆分误差 e_split = ‖ΔW_A + ΔW_B − ΔW_U‖_F（全模型，稠密残差直接物化）。
    e_rel_U：相对 ‖ΔW_U‖；e_rel_prod：相对因子乘积尺度 s·sqrt(‖Q_U P_U‖²+‖Q_G P_G‖²)（FP32 舍入的自然尺度）。"""
    met = stream_metrics([A, B, U], G, s, residuals=[[1.0, 1.0, -1.0]])
    na, nb, nu = _norms(met["gram"])
    e = math.sqrt(max(met["residual_sq"][0], 0.0))
    prod_sq = 0.0
    for m in sorted(G):
        prod_sq += float(((U[m][1].double() @ U[m][0].double()) ** 2).sum())
        prod_sq += float(((G[m][1].double() @ G[m][0].double()) ** 2).sum())
    return {"e_abs": e, "e_rel_U": e / max(nu, 1e-300), "e_rel_prod": e / max(s * math.sqrt(prod_sq), 1e-300),
            "norm_A": na, "norm_B": nb, "norm_U": nu,
            "cos_A_U": float(met["gram"][0, 2]) / max(na * nu, 1e-300),
            "cos_B_U": float(met["gram"][1, 2]) / max(nb * nu, 1e-300),
            "cos_A_B": float(met["gram"][0, 1]) / max(na * nb, 1e-300)}


def split_error_path_check(A: Pairs, B: Pairs, U: Pairs, G: Pairs, s: float) -> dict[str, float]:
    """独立核验路径：‖ΔW_X‖ 的稠密物化值（alg.scale_eff_ba）与低秩迹 Gram 对角值之比（应 ≈ 1）。
    另给出残差的 Gram 二次型 wᵀ·gram·w 与稠密残差之比——残差极小时该比值受消去误差影响，仅作记录。"""
    out = {}
    dense_norms = split_error(A, B, U, G, s)
    for label, X in (("A", A), ("B", B), ("U", U)):
        dn = s * math.sqrt(math.fsum(alg.eff_delta_sq_dense(X, G, m) for m in sorted(G)))
        out[f"{label}_dense_over_gram"] = dn / max(dense_norms[f"norm_{label}"], 1e-300)
    met = stream_metrics([A, B, U], G, s)
    w = torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64)
    gram_res = math.sqrt(max(float(w @ met["gram"] @ w), 0.0))
    out["gram_form_residual_over_dense_residual"] = gram_res / max(dense_norms["e_abs"], 1e-300)
    return out


def split_errors(A64: Pairs, B64: Pairs, A32: Pairs, B32: Pairs, U: Pairs, G: Pairs, s: float) -> dict[str, Any]:
    """一次扫描同时给出 FP64 构造残差与 FP32 回读残差（每轮构造验证用）。
    稠密残差逐模块物化：S = Q_U P_U + Q_G P_G；R64 = Q_A64 P_A64 + Q_B64 P_B64 − S；R32 = Q_A32 P_A32 + Q_B32 P_B32 − S
    （就地累加，避免多份大临时矩阵）。范数/余弦/三尺度用低秩迹 Gram（无消去问题）。"""
    met = stream_metrics([A64, B64, U, A32, B32], G, s)
    g = met["gram"]
    n64a, n64b, nu, n32a, n32b = _norms(g)
    res64 = res32 = 0.0
    for m in sorted(G):
        pg, qg = G[m][0].double(), G[m][1].double()
        S = U[m][1].double() @ U[m][0].double()
        S.add_(qg @ pg)                                           # S = M_U + M_G
        T = A64[m][1].double() @ A64[m][0].double()
        T.add_(B64[m][1].double() @ B64[m][0].double()).sub_(S)  # R64
        res64 += float((T * T).sum())
        T = A32[m][1].double() @ A32[m][0].double()
        T.add_(B32[m][1].double() @ B32[m][0].double()).sub_(S)  # R32
        res32 += float((T * T).sum())
        del S, T
    prod_sq = 0.0
    for m in sorted(G):
        prod_sq += float(((U[m][1].double() @ U[m][0].double()) ** 2).sum())
        prod_sq += float(((G[m][1].double() @ G[m][0].double()) ** 2).sum())
    prod = s * math.sqrt(prod_sq)
    e64 = s * math.sqrt(res64)
    e32 = s * math.sqrt(res32)
    return {
        "fp64": {"e_abs": e64, "e_rel_U": e64 / max(nu, 1e-300), "e_rel_prod": e64 / max(prod, 1e-300),
                 "norm_A": n64a, "norm_B": n64b, "norm_U": nu},
        "fp32_roundtrip": {"e_abs": e32, "e_rel_U": e32 / max(nu, 1e-300), "e_rel_prod": e32 / max(prod, 1e-300),
                           "norm_A": n32a, "norm_B": n32b, "norm_U": nu,
                           "cos_A_U": float(g[3, 2]) / max(n32a * nu, 1e-300),
                           "cos_B_U": float(g[4, 2]) / max(n32b * nu, 1e-300),
                           "cos_A_B": float(g[3, 4]) / max(n32a * n32b, 1e-300)},
        "scales_A32": scales_from_gram(g, 3, A32, G), "scales_B32": scales_from_gram(g, 4, B32, G),
        "scales_U": scales_from_gram(g, 2, U, G),
    }


def factor_sum_error(A: Pairs, B: Pairs, G: Pairs, U: Pairs) -> dict[str, float]:
    """P_A + P_B − (P_G + P_U) 与 Q 同：最大绝对误差 / 相对该和的最大量级（F4 聚合关系的精确前提）。"""
    worst = {"P": 0.0, "Q": 0.0}
    scale = {"P": 0.0, "Q": 0.0}
    for m in _checked_modules(G, U):
        for k, idx in (("P", 0), ("Q", 1)):
            target = G[m][idx].double() + U[m][idx].double()
            diff = float((A[m][idx].double() + B[m][idx].double() - target).abs().max())
            worst[k] = max(worst[k], diff)
            scale[k] = max(scale[k], float(target.abs().max()))
    return {"P_max_abs": worst["P"], "Q_max_abs": worst["Q"],
            "P_rel": worst["P"] / max(scale["P"], 1e-300), "Q_rel": worst["Q"] / max(scale["Q"], 1e-300)}


# ---------------------------------------------------------------- 秩剖面（表示能力证据）
def _singular_values_sq(L: torch.Tensor, K: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """L (d_out×2r)·D (2r×2r)·K (2r×d_in) 的奇异值平方（降序），经 2r×2r 对称特征问题精确计算。"""
    M1 = D @ (K @ K.T) @ D
    M2 = L.T @ L
    try:
        C = torch.linalg.cholesky(M1.double())
        return torch.linalg.eigvalsh((C.T @ M2.double() @ C)).clamp(min=0.0).flip(0)
    except Exception:  # noqa: BLE001 — M1 奇异时回退到非对称特征值（实部）
        return torch.linalg.eigvals((M1 @ M2).double()).real.clamp(min=0.0).flip(0)


def rank_tail_profile(G: Pairs, U: Pairs, r: int, *, thetas: Iterable[float] = (0.5,)) -> dict[str, Any]:
    """秩剖面证据（表示能力审查 §5）：
    dW_U：ΔW_U/s = [Q_U|Q_G]·diag(I,−I)·[P_U;P_G] 在 rank r 之外的能量占比；
    theta_<θ>：比例拆分目标 R_θ = θ·Q_U P_U + (1−θ)·Q_G P_G = [Q_U|Q_G]·diag(θI,(1−θ)I)·[P_U;P_G]
              的 rank-r 尾部能量占比 = (最佳 rank-r 近似的相对误差)²。尾部 > 0 ⟹ 该矩阵不能由当前 rank-r adapter 精确表示。"""
    mods = _checked_modules(G, U)
    two_r = 2 * r
    eye = torch.eye(r, dtype=torch.float64)
    sign = torch.zeros((two_r, two_r), dtype=torch.float64)
    sign[:r, :r] = eye
    sign[r:, r:] = -eye
    targets: list[tuple[str, torch.Tensor]] = [("dW_U", sign)]
    targets += [(f"theta_{float(t):g}", float(t) * torch.eye(two_r, dtype=torch.float64)) for t in thetas]
    out: dict[str, Any] = {}
    for label, D in targets:
        tails = []
        for m in mods:
            pg, qg = G[m][0].double(), G[m][1].double()
            pu, qu = U[m][0].double(), U[m][1].double()
            L = torch.cat([qu, qg], dim=1)
            K = torch.cat([pu, pg], dim=0)
            sv2 = _singular_values_sq(L, K, D)
            tot = float(sv2.sum())
            tails.append(float(sv2[r:].sum()) / tot if tot > 0 else 0.0)
        tails_sorted = sorted(tails)
        out[label] = {"max": tails_sorted[-1], "median": tails_sorted[len(tails_sorted) // 2],
                      "min": tails_sorted[0], "sqrt_median_rel_err": math.sqrt(tails_sorted[len(tails_sorted) // 2]),
                      "sqrt_max_rel_err": math.sqrt(tails_sorted[-1])}
    return out


# ---------------------------------------------------------------- 真实服务器聚合与差异
def server_aggregate(flats: list[Flat], n: int | None = None) -> Flat:
    """唯一服务器聚合入口：仓库真实 src.fed.aggregate.fedavg，等权 1/n（n = 上传数）。"""
    n = len(flats) if n is None else n
    if n != len(flats):
        raise ConfigurationError(f"Upload count {len(flats)} != expected {n}")
    return alg.server_aggregate([dict(f) for f in flats], client_weights(n))


def aggregate_difference(X: Pairs, Y: Pairs, G: Pairs, s: float) -> dict[str, float]:
    """两个服务器聚合结果 X、Y（同一 G）的差异：因子最大绝对误差、‖ΔW_X − ΔW_Y‖_F 及相对 ‖ΔW_Y‖、余弦。"""
    met = stream_metrics([X, Y], G, s, residuals=[[1.0, -1.0]])
    nx, ny = _norms(met["gram"])
    d = math.sqrt(max(met["residual_sq"][0], 0.0))
    fac = alg.pairs_max_abs_diff(X, Y)
    return {"factor_P_max_abs": fac["P"], "factor_Q_max_abs": fac["Q"],
            "d_eff_abs": d, "d_eff_rel_Y": d / max(ny, 1e-300), "norm_X": nx, "norm_Y": ny,
            "cos_X_Y": float(met["gram"][0, 1]) / max(nx * ny, 1e-300)}


def factor_update_relation(X: Pairs, Y: Pairs, G: Pairs, ratio: float) -> dict[str, float]:
    """核验 (P_X − P_G) == ratio·(P_Y − P_G)（Q 同）：最大绝对偏差及其相对 max|P_Y − P_G|。"""
    worst = {"P": 0.0, "Q": 0.0}
    scale = {"P": 0.0, "Q": 0.0}
    _checked_modules(G, X)
    for m in _checked_modules(G, Y):
        for k, idx in (("P", 0), ("Q", 1)):
            dy = Y[m][idx].double() - G[m][idx].double()
            dx = X[m][idx].double() - G[m][idx].double()
            worst[k] = max(worst[k], float((dx - ratio * dy).abs().max()))
            scale[k] = max(scale[k], float(dy.abs().max()))
    return {"P_max_abs": worst["P"], "Q_max_abs": worst["Q"], "ratio": ratio,
            "P_rel": worst["P"] / max(scale["P"], 1e-300), "Q_rel": worst["Q"] / max(scale["Q"], 1e-300),
            "P_update_max": scale["P"], "Q_update_max": scale["Q"]}


# ---------------------------------------------------------------- 三尺度（沿用只读实现）
def three_scales(X: Pairs, G: Pairs, s: float) -> dict[str, float]:
    """N_eff_BA / F_P / F_Q（task2_protocol.algebra.three_scales，只读复用，与历史口径一致）。"""
    return alg.three_scales(X, G, s)
