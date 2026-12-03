"""CPU-only exact rank-r projection splits for the E11 Task2 precheck.

The split is performed in the 2r-dimensional latent coordinates of
M = Q_U P_U + Q_G P_G = [Q_U, Q_G] [P_U; P_G].

For an orthogonal matrix R in R^(2r x 2r), partition R = [R_A, R_B].
Then:
    Q_A = [Q_U, Q_G] R_A       P_A = R_A.T [P_U; P_G]
    Q_B = [Q_U, Q_G] R_B       P_B = R_B.T [P_U; P_G]
and R_A R_A.T + R_B R_B.T = I, so Q_A P_A + Q_B P_B = M exactly.

This module deliberately does not load data, train models, select thresholds,
or call detectors. Callers must provide same-G normal reference uploads and
must keep calibration and validation clients disjoint.
"""
from __future__ import annotations

import math
import random
from typing import Any

import torch

from src.e11.task2_continuous_ab import split as algebra
from src.errors import ConfigurationError

Pairs = algebra.Pairs


def _modules(G: Pairs, U: Pairs, *, label: str = "G/U") -> list[str]:
    if not G or set(G) != set(U):
        raise ConfigurationError(f"{label} must contain the same non-empty LoRA modules")
    for name in G:
        pg, qg = G[name]
        pu, qu = U[name]
        if pg.ndim != 2 or qg.ndim != 2 or pu.shape != pg.shape or qu.shape != qg.shape:
            raise ConfigurationError(f"Invalid {label} factor shapes at {name}: "
                                     f"P {tuple(pu.shape)} vs {tuple(pg.shape)}, Q {tuple(qu.shape)} vs {tuple(qg.shape)}")
        if pg.shape[0] != qg.shape[1]:
            raise ConfigurationError(f"LoRA rank mismatch at {name}")
        for tensor in (pg, qg, pu, qu):
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Non-finite {label} factor at {name}")
    return sorted(G)


def rotation_from_angles(angles: list[float], *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Build a deterministic orthogonal 2r x 2r rotation with one angle per rank channel."""
    if not angles or any(not math.isfinite(float(x)) for x in angles):
        raise ConfigurationError("angles must be a non-empty finite list")
    r = len(angles)
    R = torch.zeros((2 * r, 2 * r), dtype=dtype)
    for i, angle in enumerate(angles):
        c, s = math.cos(float(angle)), math.sin(float(angle))
        R[i, i] = c
        R[i, r + i] = -s
        R[r + i, i] = s
        R[r + i, r + i] = c
    return R


def construct_rotation_split(G: Pairs, U: Pairs, angles: list[float]) -> tuple[Pairs, Pairs]:
    """Construct A/B with rank unchanged and exact effective-matrix sum in real arithmetic."""
    modules = _modules(G, U)
    rank = next(iter(G.values()))[0].shape[0]
    if len(angles) != rank:
        raise ConfigurationError(f"Expected {rank} angles, got {len(angles)}")
    R = rotation_from_angles(angles)
    if not torch.allclose(R.T @ R, torch.eye(2 * rank, dtype=R.dtype), atol=1e-12, rtol=1e-12):
        raise ArithmeticError("Latent rotation is not orthogonal")
    RA, RB = R[:, :rank], R[:, rank:]
    A: Pairs = {}
    B: Pairs = {}
    for name in modules:
        pg, qg = (x.double() for x in G[name])
        pu, qu = (x.double() for x in U[name])
        L = torch.cat((qu, qg), dim=1)
        K = torch.cat((pu, pg), dim=0)
        A[name] = (RA.T @ K, L @ RA)
        B[name] = (RB.T @ K, L @ RB)
    return A, B


def _effective_cosines_dense(
    X: Pairs, G: Pairs, references: dict[str, Pairs], scaling: float
) -> dict[str, float]:
    """Reference path: materialise ΔW_X and ΔW_N per module (d_out×d_in) and accumulate Frobenius inner products.
    Exact but slow on real tensors; kept as the cross-check for the low-rank Gram path."""
    if not references:
        raise ConfigurationError("At least one normal reference is required")
    result: dict[str, float] = {}
    for client, N in references.items():
        dot = nx = nn = 0.0
        for name in _modules(G, X):
            px, qx = X[name]
            pg, qg = G[name]
            pn, qn = N[name]
            dx = scaling * (qx.double() @ px.double() - qg.double() @ pg.double())
            dn = scaling * (qn.double() @ pn.double() - qg.double() @ pg.double())
            dot += float((dx * dn).sum())
            nx += float((dx * dx).sum())
            nn += float((dn * dn).sum())
        if nx <= 0.0 or nn <= 0.0:
            raise ArithmeticError(f"Zero effective update norm for reference {client}")
        result[client] = max(-1.0, min(1.0, dot / math.sqrt(nx * nn)))
    return result


def _cos_from_gram(gram: torch.Tensor, i: int, j: int) -> float:
    ni = math.sqrt(max(float(gram[i, i]), 0.0))
    nj = math.sqrt(max(float(gram[j, j]), 0.0))
    if ni <= 0.0 or nj <= 0.0:
        raise ArithmeticError("Zero effective update norm")
    return max(-1.0, min(1.0, float(gram[i, j]) / (ni * nj)))


def _effective_cosines(
    X: Pairs, G: Pairs, references: dict[str, Pairs], scaling: float
) -> dict[str, float]:
    """cos(ΔW_X, ΔW_N) for every reference, via the trace-identity Gram of ``algebra.stream_metrics``
    (no dense d_out×d_in materialisation; agrees with the dense path to ~1e-16 on real tensors)."""
    if not references:
        raise ConfigurationError("At least one normal reference is required")
    names = list(references)
    gram = algebra.stream_metrics([X, *[references[n] for n in names]], G, scaling)["gram"]
    return {n: _cos_from_gram(gram, 0, i + 1) for i, n in enumerate(names)}


def target_sum(G: Pairs, U: Pairs) -> dict[str, torch.Tensor]:
    """S_m = Q_U P_U + Q_G P_G per module (float64, d_out×d_in). Candidate-independent; compute once."""
    mods = _modules(G, U)
    return {m: U[m][1].double() @ U[m][0].double() + G[m][1].double() @ G[m][0].double() for m in mods}


def split_residual_dense(A: Pairs, B: Pairs, S: dict[str, torch.Tensor], scaling: float) -> dict[str, Any]:
    """e = ‖ΔW_A + ΔW_B − ΔW_U‖_F = s·‖Q_A P_A + Q_B P_B − S‖_F, materialised densely per module
    (Q_A P_A + Q_B P_B − S with S precomputed; two dense products per module).
    The Gram form wᵀgw with w = [1,1,−1] cancels catastrophically at the ~1e-16 level, so the
    dense path is mandatory (split.stream_metrics docstring). Also returns the per-module error
    distribution required by the precheck spec (max / median / quantiles, absolute and relative)."""
    if set(A) != set(B) or set(A) != set(S):
        raise ConfigurationError("A, B and target sum must share one module set")
    if scaling <= 0 or not math.isfinite(scaling):
        raise ConfigurationError("scaling must be positive and finite")
    per_module: dict[str, dict[str, float]] = {}
    total_sq = 0.0
    prod_sq = 0.0
    for m in sorted(S):
        R = A[m][1].double() @ A[m][0].double()
        R = R + B[m][1].double() @ B[m][0].double() - S[m]
        if not torch.isfinite(R).all():
            raise FloatingPointError(f"Non-finite split residual at {m}")
        e_sq = float((R * R).sum())
        s_sq = float((S[m] * S[m]).sum())
        total_sq += e_sq
        prod_sq += s_sq
        per_module[m] = {"e_abs": scaling * math.sqrt(e_sq), "e_rel_module_sum": math.sqrt(e_sq / s_sq) if s_sq > 0 else 0.0,
                         "max_abs_entry": scaling * float(R.abs().max()), "sum_norm": scaling * math.sqrt(s_sq)}
        del R
    e_abs = scaling * math.sqrt(total_sq)
    errs = sorted(v["e_abs"] for v in per_module.values())
    rels = sorted(v["e_rel_module_sum"] for v in per_module.values())
    q = lambda xs, p: xs[min(int(p * len(xs)), len(xs) - 1)]  # noqa: E731
    return {
        "e_abs": e_abs,
        "e_rel_sum_norm": e_abs / max(scaling * math.sqrt(prod_sq), 1e-300),
        "per_module": per_module,
        "e_abs_distribution": {"max": errs[-1], "median": _median(errs), "p90": q(errs, 0.9), "p99": q(errs, 0.99),
                               "min": errs[0], "argmax": max(per_module, key=lambda m: per_module[m]["e_abs"])},
        "e_rel_module_distribution": {"max": rels[-1], "median": _median(rels), "p90": q(rels, 0.9), "p99": q(rels, 0.99)},
        "max_abs_entry": max(v["max_abs_entry"] for v in per_module.values()),
    }


def _median(values: list[float]) -> float:
    vals = sorted(float(v) for v in values)
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])


def reference_scales(G: Pairs, references: dict[str, Pairs], scaling: float) -> dict[str, Any]:
    """Per-client three-scale {N_eff_BA, F_P, F_Q} of the normal references and their medians.
    Candidate-independent: compute once and pass to ``evaluate_split`` instead of recomputing per candidate."""
    names = list(references)
    gram = algebra.stream_metrics([references[n] for n in names], G, scaling)["gram"] if names else None
    per_client = {
        name: {
            "N_eff_BA": math.sqrt(max(float(gram[i, i]), 0.0)),
            "F_P": algebra.alg.scale_P(references[name], G),
            "F_Q": algebra.alg.scale_Q(references[name], G),
        }
        for i, name in enumerate(names)
    }
    med = {key: _median([v[key] for v in per_client.values()]) for key in ("N_eff_BA", "F_P", "F_Q")}
    return {"per_client": per_client, "median": med, "scaling": float(scaling)}


def _scales(X: Pairs, G: Pairs, ref: dict[str, Any], *, eff_norm: float | None = None) -> dict[str, float]:
    """A/B three-scale ratios against the calibration medians. N_eff_BA comes from the Gram diagonal when
    given (trace identity, no cancellation), otherwise from a 1×1 stream_metrics. F_P/F_Q are direct."""
    x_eff = eff_norm if eff_norm is not None else algebra.stream_metrics([X], G, ref["scaling"])["gram"][0, 0].sqrt().item()
    x = {"N_eff_BA": x_eff, "F_P": algebra.alg.scale_P(X, G), "F_Q": algebra.alg.scale_Q(X, G)}
    med = ref["median"]
    return {key: x[key] / max(med[key], 1e-300) for key in med}


def _all_ranks(X: Pairs) -> set[int]:
    return {X[name][0].shape[0] for name in X}


def evaluate_split(
    G: Pairs,
    U: Pairs,
    A: Pairs,
    B: Pairs,
    normal_calibration: dict[str, Pairs],
    normal_validation: dict[str, Pairs],
    scaling: float,
    *,
    rotation: torch.Tensor | None = None,
    normal_scales: dict[str, Any] | None = None,
    target: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Evaluate geometry; validation clients are reported but never used in the score.
    ``target`` is the candidate-independent S = Q_U P_U + Q_G P_G (``target_sum``); computed if absent."""
    _modules(G, U)
    _modules(G, A, label="G/A")
    _modules(G, B, label="G/B")
    if not normal_calibration:
        raise ConfigurationError("At least one calibration normal client is required")
    if set(normal_calibration) & set(normal_validation):
        raise ConfigurationError("Calibration and validation normal-client IDs must be disjoint")
    for N in [*normal_calibration.values(), *normal_validation.values()]:
        _modules(G, N, label="G/N")
    if scaling <= 0 or not math.isfinite(scaling):
        raise ConfigurationError("scaling must be positive and finite")
    ranks = _all_ranks(A) | _all_ranks(B)
    if len(ranks) != 1:
        raise ConfigurationError(f"A/B must have one uniform LoRA rank, got {sorted(ranks)}")
    rank = ranks.pop()
    if rotation is None:
        rotation = torch.eye(2 * rank, dtype=torch.float64)
    if tuple(rotation.shape) != (2 * rank, 2 * rank):
        raise ConfigurationError(f"Rotation shape {tuple(rotation.shape)} != {(2 * rank, 2 * rank)}")
    orth_err = float((rotation.T @ rotation - torch.eye(2 * rank, dtype=torch.float64)).abs().max())
    cond = float(torch.linalg.cond(rotation))
    if not (orth_err <= 1e-12 and math.isfinite(cond) and abs(cond - 1.0) <= 1e-8):
        raise ArithmeticError(f"Latent rotation is not orthogonal (err={orth_err:.3e}, cond={cond})")
    if normal_scales is None:
        normal_scales = reference_scales(G, normal_calibration, scaling)
    if normal_scales.get("scaling") != scaling or set(normal_scales["per_client"]) != set(normal_calibration):
        raise ConfigurationError("normal_scales do not match the calibration clients / scaling")
    cal_names = list(normal_calibration)
    val_names = list(normal_validation)
    # single trace-identity Gram over [A, B, U, *calibration, *validation] (O(#clients^2) r×r traces, no dense matrices)
    met = algebra.stream_metrics([A, B, U, *[normal_calibration[n] for n in cal_names],
                                  *[normal_validation[n] for n in val_names]], G, scaling)
    g = met["gram"]
    cos_a_train = {n: _cos_from_gram(g, 0, 3 + i) for i, n in enumerate(cal_names)}
    cos_b_train = {n: _cos_from_gram(g, 1, 3 + i) for i, n in enumerate(cal_names)}
    cos_a_valid = {n: _cos_from_gram(g, 0, 3 + len(cal_names) + i) for i, n in enumerate(val_names)}
    cos_b_valid = {n: _cos_from_gram(g, 1, 3 + len(cal_names) + i) for i, n in enumerate(val_names)}
    # split residual must be materialised densely: the Gram quadratic form w^T g w with w = [1,1,-1]
    # cancels catastrophically when the residual is ~1e-16 (split.stream_metrics docstring)
    res = split_residual_dense(A, B, target if target is not None else target_sum(G, U), scaling)
    residual = res["e_abs"]
    norm_a = math.sqrt(max(float(g[0, 0]), 0.0))
    norm_b = math.sqrt(max(float(g[1, 1]), 0.0))
    norm_u = math.sqrt(max(float(g[2, 2]), 0.0))
    med_norm = normal_scales["median"]["N_eff_BA"]
    ratio_a = norm_a / max(med_norm, 1e-300)
    ratio_b = norm_b / max(med_norm, 1e-300)
    scale_a = _scales(A, G, normal_scales, eff_norm=norm_a)
    scale_b = _scales(B, G, normal_scales, eff_norm=norm_b)
    score_a = sum(cos_a_train.values()) / len(cos_a_train)
    score_b = sum(cos_b_train.values()) / len(cos_b_train)
    return {
        "calibration_cosine_A": cos_a_train,
        "calibration_cosine_B": cos_b_train,
        "validation_cosine_A": cos_a_valid,
        "validation_cosine_B": cos_b_valid,
        "mean_calibration_cosine_A": score_a,
        "mean_calibration_cosine_B": score_b,
        "median_calibration_cosine_A": _median(list(cos_a_train.values())),
        "median_calibration_cosine_B": _median(list(cos_b_train.values())),
        "min_calibration_cosine_A": min(cos_a_train.values()),
        "min_calibration_cosine_B": min(cos_b_train.values()),
        "mean_validation_cosine_A": (sum(cos_a_valid.values()) / len(cos_a_valid)) if cos_a_valid else None,
        "mean_validation_cosine_B": (sum(cos_b_valid.values()) / len(cos_b_valid)) if cos_b_valid else None,
        "median_validation_cosine_A": _median(list(cos_a_valid.values())) if cos_a_valid else None,
        "median_validation_cosine_B": _median(list(cos_b_valid.values())) if cos_b_valid else None,
        "min_validation_cosine_A": min(cos_a_valid.values()) if cos_a_valid else None,
        "min_validation_cosine_B": min(cos_b_valid.values()) if cos_b_valid else None,
        "objective_min_mean_cosine": min(score_a, score_b),
        "effective_norm_A_over_normal_median": ratio_a,
        "effective_norm_B_over_normal_median": ratio_b,
        "effective_norm_A_abs": norm_a,
        "effective_norm_B_abs": norm_b,
        "effective_norm_U_abs": norm_u,
        "factor_scales_A_over_normal_median": scale_a,
        "factor_scales_B_over_normal_median": scale_b,
        "factor_scales_A_abs": {"N_eff_BA": norm_a, "F_P": scale_a["F_P"] * normal_scales["median"]["F_P"],
                                "F_Q": scale_a["F_Q"] * normal_scales["median"]["F_Q"]},
        "factor_scales_B_abs": {"N_eff_BA": norm_b, "F_P": scale_b["F_P"] * normal_scales["median"]["F_P"],
                                "F_Q": scale_b["F_Q"] * normal_scales["median"]["F_Q"]},
        "effective_norm_band_pass": all(0.5 <= x <= 2.0 for x in (ratio_a, ratio_b)),
        "split_residual_abs": residual,
        "split_residual_rel_U": residual / max(norm_u, 1e-300),
        "split_residual_rel_sum_norm": res["e_rel_sum_norm"],
        "split_residual_max_abs_entry": res["max_abs_entry"],
        "split_residual_e_abs_distribution": res["e_abs_distribution"],
        "split_residual_e_rel_module_distribution": res["e_rel_module_distribution"],
        "cos_A_B": _cos_from_gram(g, 0, 1),
        "cos_A_U": _cos_from_gram(g, 0, 2),
        "cos_B_U": _cos_from_gram(g, 1, 2),
        "cos_A_calibration": cos_a_train,
        "cos_B_calibration": cos_b_train,
        "rank_A": rank,
        "rank_B": rank,
        "rotation_orthogonality_max_abs_err": orth_err,
        "rotation_condition_number": cond,
    }


def candidate_angles(rank: int, *, random_candidates: int = 256, seed: int = 20261203) -> list[list[float]]:
    """Fixed deterministic candidate set: isotropic anchors, anisotropic patterns, seeded random rotations."""
    if rank <= 0 or random_candidates < 0:
        raise ConfigurationError("rank must be positive and random_candidates non-negative")
    low, high = 0.12, math.pi / 2 - 0.12
    candidates = []
    for angle in (math.pi / 12, math.pi / 8, math.pi / 6, math.pi / 4, math.pi / 3, 3 * math.pi / 8, 5 * math.pi / 12):
        candidates.append([angle] * rank)
    for offset in (0.18, 0.35, 0.55):
        candidates.append([low + (high - low) * ((i * offset) % 1.0) for i in range(rank)])
    rng = random.Random(seed)
    for _ in range(random_candidates):
        candidates.append([rng.uniform(low, high) for _ in range(rank)])
    unique = []
    seen = set()
    for angles in candidates:
        key = tuple(round(x, 12) for x in angles)
        if key not in seen:
            seen.add(key)
            unique.append(angles)
    return unique


def screen_rotations(
    G: Pairs,
    U: Pairs,
    normal_calibration: dict[str, Pairs],
    normal_validation: dict[str, Pairs],
    scaling: float,
    *,
    random_candidates: int = 256,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Screen deterministic orthogonal projections; no model training or detector calls.

    Ranking uses calibration clients only: (1) A/B effective-norm ratio in [0.5, 2.0] against the
    calibration median, (2) objective max min(S_A, S_B) descending, (3) norm-ratio deviation
    max|ln ratio| ascending, (4) candidate index. Validation cosines are reported, never sorted on."""
    _modules(G, U)
    if set(normal_calibration) & set(normal_validation):
        raise ConfigurationError("Calibration and validation normal-client IDs must be disjoint")
    rank = next(iter(G.values()))[0].shape[0]
    normal_scales = reference_scales(G, normal_calibration, scaling)
    target = target_sum(G, U)
    rows = []
    for index, angles in enumerate(candidate_angles(rank, random_candidates=random_candidates, seed=seed)):
        R = rotation_from_angles(angles)
        A, B = construct_rotation_split(G, U, angles)
        metrics = evaluate_split(G, U, A, B, normal_calibration, normal_validation, scaling,
                                 rotation=R, normal_scales=normal_scales, target=target)
        rows.append({"candidate_index": index, "angles": angles, **metrics})
    rows.sort(key=lambda row: (
        not row["effective_norm_band_pass"],
        -row["objective_min_mean_cosine"],
        max(abs(math.log(max(v, 1e-300))) for v in (
            row["effective_norm_A_over_normal_median"], row["effective_norm_B_over_normal_median"])),
        row["candidate_index"],
    ))
    for rank_pos, row in enumerate(rows):
        row["rank"] = rank_pos
        row["elimination_reason"] = ([] if row["effective_norm_band_pass"]
                                     else ["effective_norm_ratio_outside_[0.5,2.0]"])
    return {
        "method": "orthogonal_latent_projection",
        "seed": seed,
        "random_candidates": random_candidates,
        "candidate_count": len(rows),
        "calibration_clients": sorted(normal_calibration),
        "validation_clients": sorted(normal_validation),
        "normal_reference_scales": normal_scales,
        "selection_uses_validation": False,
        "selection_uses_detector_outputs": False,
        "ranking_rule": "band_pass_first, then objective desc, then max|ln(norm ratio)| asc, then index",
        "best_candidate": rows[0],
        "candidates": rows,
    }


# ---------------------------------------------------------------- 几何约束分析（只用 G/U/A/B；不读取任何 N）
def split_geometry_bounds(G: Pairs, U: Pairs, A: Pairs, B: Pairs, scaling: float) -> dict[str, Any]:
    """Why the exact split constrains the per-client norms.

    ΔW_A + ΔW_B = ΔW_U (exact) ⟹ ‖ΔW_U‖² = a² + b² + 2ab·cos(A,B). With a ≈ b = ρ:
        ‖ΔW_U‖² ≈ 2ρ²(1 + cos(A,B))  ⟹  ρ/‖ΔW_U‖ ≈ 1 / sqrt(2(1 + cos(A,B))).
    So cos(A,B) → −1 inflates both norms (ρ ≫ ‖ΔW_U‖) and cos(A,B) → +1 shrinks both to
    ‖ΔW_U‖/2. This is a property of *every* exact split, scalar or orthogonal, and is reported here
    as an explanation of the observed norm ratios — it never enters candidate ranking."""
    met = algebra.stream_metrics([A, B, U], G, scaling)
    g = met["gram"]
    a, b, u = (math.sqrt(max(float(g[i, i]), 0.0)) for i in range(3))
    cab = _cos_from_gram(g, 0, 1)
    return {
        "norm_A": a, "norm_B": b, "norm_U": u, "cos_A_B": cab,
        "implied_ratio_if_equal_norms": 1.0 / math.sqrt(max(2.0 * (1.0 + cab), 1e-300)),
        "actual_ratio_A_over_U": a / max(u, 1e-300), "actual_ratio_B_over_U": b / max(u, 1e-300),
        "sum_closure_rel": abs(math.sqrt(max(float(g[0, 0]) + float(g[1, 1]) + 2.0 * float(g[0, 1]), 0.0)) - u) / max(u, 1e-300),
    }
