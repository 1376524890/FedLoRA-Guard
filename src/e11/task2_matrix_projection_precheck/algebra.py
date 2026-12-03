"""矩阵化 LoRA 有效更新拆分：受控的对称正定投影族。"""
from __future__ import annotations

import math
from typing import Any

import torch

from src.e11.task2_continuous_ab import split as base_split
from src.errors import ConfigurationError

Pairs = base_split.Pairs


def bounded_symmetric(raw: torch.Tensor, mode: str, log_spectral_bound: float) -> torch.Tensor:
    """将参数映射为对称 S，并保证 ||S||_F <= log_spectral_bound。"""
    if not math.isfinite(log_spectral_bound) or log_spectral_bound <= 0:
        raise ConfigurationError(f"Invalid log_spectral_bound: {log_spectral_bound}")
    raw = raw.double()
    if mode == "diagonal":
        if raw.ndim != 1:
            raise ConfigurationError(f"Diagonal mode expects a vector, got {tuple(raw.shape)}")
        S = torch.diag(raw)
    elif mode == "full":
        if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
            raise ConfigurationError(f"Full mode expects a square matrix, got {tuple(raw.shape)}")
        S = 0.5 * (raw + raw.T)
    else:
        raise ConfigurationError(f"Unknown projection mode: {mode}")
    norm = torch.linalg.matrix_norm(S, ord="fro")
    bound = torch.as_tensor(log_spectral_bound, dtype=torch.float64, device=S.device)
    return S * torch.clamp(bound / norm.clamp_min(1e-30), max=1.0)


def projection_matrices(
    S: torch.Tensor, *, diagnostics: bool = True
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """由对称 S 构造 M、N；满足 N(2M-I)=M，且 M、N 可交换。"""
    S = S.double()
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ConfigurationError(f"S must be square, got {tuple(S.shape)}")
    if not torch.isfinite(S).all():
        raise FloatingPointError("S contains non-finite values")
    symmetry_error = float((S - S.T).abs().max())
    if symmetry_error > 1e-10:
        raise ConfigurationError(f"S is not symmetric: max error {symmetry_error}")
    r = S.shape[0]
    I = torch.eye(r, dtype=torch.float64, device=S.device)
    H = torch.matrix_exp(S)
    H_inv = torch.matrix_exp(-S)
    M = 0.5 * I + H
    N = 0.5 * I + 0.25 * H_inv
    identity_residual = N @ (2.0 * M - I) - M
    commute_residual = M @ N - N @ M
    residual = max(float(identity_residual.abs().max()), float(commute_residual.abs().max()))
    if not math.isfinite(residual) or residual > 1e-9:
        raise FloatingPointError(f"Projection identity failed: residual={residual}")
    details = {"identity_residual_max_abs": residual}
    if diagnostics:
        eig_h = torch.linalg.eigvalsh(H)
        details.update({
            "condition_H": float(torch.linalg.cond(H)),
            "H_eigen_min": float(eig_h.min()),
            "H_eigen_max": float(eig_h.max()),
            "M_eigen_min": float(torch.linalg.eigvalsh(M).min()),
            "M_eigen_max": float(torch.linalg.eigvalsh(M).max()),
            "N_eigen_min": float(torch.linalg.eigvalsh(N).min()),
            "N_eigen_max": float(torch.linalg.eigvalsh(N).max()),
        })
    if not all(math.isfinite(v) for v in details.values()):
        raise FloatingPointError(f"Non-finite projection diagnostics: {details}")
    return M, N, details


def construct_ab_matrix(
    G: Pairs, U: Pairs, S: torch.Tensor, *, diagnostics: bool = True
) -> tuple[Pairs, Pairs, dict[str, Any]]:
    """使用矩阵系数构造 A/B；逐模块满足 Q_A P_A + Q_B P_B = Q_U P_U + Q_G P_G。

    dP=P_U-P_G，dQ=Q_U-Q_G：
      P_A=P_G+M dP              P_B=P_G+(I-M)dP
      Q_A=Q_G+dQ N              Q_B=Q_G+dQ(I-N)
      M=1/2 I+exp(S)             N=1/2 I+1/4 exp(-S)
    """
    if not G or set(G) != set(U):
        raise ConfigurationError("G/U module sets differ or are empty")
    M, N, details = projection_matrices(S, diagnostics=diagnostics)
    r = M.shape[0]
    if any(G[m][0].shape[0] != r or G[m][1].shape[1] != r for m in G):
        raise ConfigurationError(f"Projection rank {r} differs from LoRA factor rank")
    I = torch.eye(r, dtype=torch.float64, device=M.device)
    A: Pairs = {}
    B: Pairs = {}
    for module in sorted(G):
        pg, qg = (x.double() for x in G[module])
        pu, qu = (x.double() for x in U[module])
        if pg.shape != pu.shape or qg.shape != qu.shape:
            raise ConfigurationError(f"G/U factor shape mismatch: {module}")
        dP = pu - pg
        dQ = qu - qg
        A[module] = (pg + M @ dP, qg + dQ @ N)
        B[module] = (pg + (I - M) @ dP, qg + dQ @ (I - N))
    base_split.alg.check_pairs(A, expect_dtype=torch.float64)
    base_split.alg.check_pairs(B, expect_dtype=torch.float64)
    return A, B, {"M": M, "N": N, **details}


def effective_update_gram(models: list[Pairs], G: Pairs, scaling: float) -> torch.Tensor:
    """可微低秩迹计算：返回所有模型有效更新的 Frobenius Gram 矩阵。"""
    if not models or not G or any(set(X) != set(G) for X in models):
        raise ConfigurationError("Models and G must contain the same non-empty LoRA modules")
    if not math.isfinite(scaling) or scaling <= 0:
        raise ConfigurationError(f"Invalid LoRA scaling: {scaling}")
    n = len(models)
    entries: list[list[torch.Tensor | None]] = [[None for _ in range(n)] for _ in range(n)]
    for module in sorted(G):
        pg, qg = (x.double() for x in G[module])
        factors = []
        for X in models:
            p, q = (x.double() for x in X[module])
            if p.shape != pg.shape or q.shape != qg.shape:
                raise ConfigurationError(f"Model factor shape mismatch: {module}")
            factors.append((torch.cat((q, -qg), dim=1), torch.cat((p, pg), dim=0)))
        for i in range(n):
            left_i, right_i = factors[i]
            for j in range(i, n):
                left_j, right_j = factors[j]
                value = ((left_i.T @ left_j) * (right_i @ right_j.T)).sum() * (scaling * scaling)
                entries[i][j] = value if entries[i][j] is None else entries[i][j] + value
                if i != j:
                    entries[j][i] = value if entries[j][i] is None else entries[j][i] + value
    return torch.stack([torch.stack([x for x in row if x is not None]) for row in entries])


def factor_update_scales(X: Pairs, G: Pairs) -> tuple[torch.Tensor, torch.Tensor]:
    """可微计算完整 P/Q 因子增量范数。"""
    if set(X) != set(G) or not G:
        raise ConfigurationError("X/G module sets differ or are empty")
    p_sq = torch.zeros((), dtype=torch.float64)
    q_sq = torch.zeros((), dtype=torch.float64)
    for module in sorted(G):
        p_sq = p_sq + ((X[module][0].double() - G[module][0].double()) ** 2).sum()
        q_sq = q_sq + ((X[module][1].double() - G[module][1].double()) ** 2).sum()
    return p_sq.clamp_min(0).sqrt(), q_sq.clamp_min(0).sqrt()


def _band_penalty(ratio: torch.Tensor, band: tuple[float, float]) -> torch.Tensor:
    if not (0 < band[0] < band[1] and math.isfinite(band[0]) and math.isfinite(band[1])):
        raise ConfigurationError(f"Invalid scale band: {band}")
    log_ratio = torch.log(ratio.clamp_min(1e-30))
    lower = torch.as_tensor(math.log(band[0]), dtype=log_ratio.dtype)
    upper = torch.as_tensor(math.log(band[1]), dtype=log_ratio.dtype)
    return torch.relu(lower - log_ratio).square() + torch.relu(log_ratio - upper).square()


def calibration_objective(
    A: Pairs, B: Pairs, N_cal: Pairs, G: Pairs, scaling: float, *,
    scale_band: tuple[float, float] = (0.5, 2.0), scale_penalty_weight: float = 10.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """只用独立校准客户端计算目标；函数签名不接收 N1…N9。"""
    gram = effective_update_gram([A, B, N_cal], G, scaling)
    norms = gram.diag().clamp_min(0).sqrt()
    if bool((norms <= 1e-12).any()):
        raise ConfigurationError(f"Zero effective update in calibration objective: {norms.detach().tolist()}")
    cos = gram / (norms[:, None] * norms[None, :])
    p_scales = [factor_update_scales(X, G)[0] for X in (A, B, N_cal)]
    q_scales = [factor_update_scales(X, G)[1] for X in (A, B, N_cal)]
    if any(bool(x.detach() <= 1e-12) for x in (*p_scales, *q_scales)):
        raise ConfigurationError("Zero P/Q factor scale in calibration objective")
    ratios = torch.stack((
        norms[0] / norms[2], norms[1] / norms[2],
        p_scales[0] / p_scales[2], q_scales[0] / q_scales[2],
        p_scales[1] / p_scales[2], q_scales[1] / q_scales[2],
    ))
    penalties = torch.stack([_band_penalty(x, scale_band) for x in ratios])
    worst_cosine = torch.minimum(cos[0, 2], cos[1, 2])
    loss = -worst_cosine + scale_penalty_weight * penalties.sum()
    return loss, {
        "loss": loss, "cos_A_Ncal": cos[0, 2], "cos_B_Ncal": cos[1, 2],
        "worst_cosine": worst_cosine, "norm_A": norms[0], "norm_B": norms[1],
        "norm_Ncal": norms[2], "scale_ratios": ratios, "scale_penalty": penalties.sum(),
    }


def optimize_projection(
    G: Pairs, U: Pairs, N_cal: Pairs, scaling: float, *,
    mode: str, seeds: list[int], steps: int, learning_rate: float,
    log_spectral_bound: float, scale_band: tuple[float, float],
    scale_penalty_weight: float, initialization_std: float = 0.02,
) -> dict[str, Any]:
    """在 N_cal 上优化 diagonal/full 投影；选择过程完全不接收 held-out 正常客户端。"""
    if mode not in ("diagonal", "full"):
        raise ConfigurationError(f"Optimization mode must be diagonal/full, got {mode}")
    if not seeds or steps < 1 or learning_rate <= 0 or initialization_std < 0:
        raise ConfigurationError("Invalid optimizer seeds/steps/learning_rate/initialization_std")
    rank = int(next(iter(G.values()))[0].shape[0])
    trials = []
    for seed in seeds:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        shape = (rank,) if mode == "diagonal" else (rank, rank)
        initial = initialization_std * torch.randn(shape, generator=generator, dtype=torch.float64)
        raw = torch.nn.Parameter(initial)
        optimizer = torch.optim.Adam([raw], lr=float(learning_rate))
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            S = bounded_symmetric(raw, mode, log_spectral_bound)
            A, B, _ = construct_ab_matrix(G, U, S, diagnostics=False)
            loss, _ = calibration_objective(
                A, B, N_cal, G, scaling, scale_band=scale_band,
                scale_penalty_weight=scale_penalty_weight)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite {mode} loss at seed={seed}, step={step}")
            loss.backward()
            if raw.grad is None or not bool(torch.isfinite(raw.grad).all()):
                raise FloatingPointError(f"Invalid {mode} gradient at seed={seed}, step={step}")
            optimizer.step()
        with torch.no_grad():
            S = bounded_symmetric(raw, mode, log_spectral_bound).detach()
            A, B, projection = construct_ab_matrix(G, U, S, diagnostics=True)
            loss, metrics = calibration_objective(
                A, B, N_cal, G, scaling, scale_band=scale_band,
                scale_penalty_weight=scale_penalty_weight)
        trials.append({
            "seed": int(seed), "calibration_loss": float(loss),
            "calibration_worst_cosine": float(metrics["worst_cosine"]),
            "calibration_cos_A": float(metrics["cos_A_Ncal"]),
            "calibration_cos_B": float(metrics["cos_B_Ncal"]),
            "calibration_scale_ratios": [float(x) for x in metrics["scale_ratios"]],
            "S": S, "A": A, "B": B, "projection": projection,
        })
    trials.sort(key=lambda x: (x["calibration_loss"], x["seed"]))
    return {
        "best": trials[0],
        "trials": [{k: v for k, v in x.items() if k not in ("S", "A", "B", "projection")} for x in trials],
    }


def factor_cosine(X: Pairs, Y: Pairs, G: Pairs) -> float:
    """P/Q 因子增量拼接后的余弦；与有效矩阵余弦分开报告。"""
    dot = 0.0
    x_sq = 0.0
    y_sq = 0.0
    for module in sorted(G):
        xp = X[module][0].double() - G[module][0].double()
        xq = X[module][1].double() - G[module][1].double()
        yp = Y[module][0].double() - G[module][0].double()
        yq = Y[module][1].double() - G[module][1].double()
        dot += float((xp * yp).sum() + (xq * yq).sum())
        x_sq += float((xp * xp).sum() + (xq * xq).sum())
        y_sq += float((yp * yp).sum() + (yq * yq).sum())
    denominator = math.sqrt(x_sq * y_sq)
    if denominator <= 1e-30:
        raise ConfigurationError("Cannot calculate factor cosine for a zero factor update")
    return dot / denominator
