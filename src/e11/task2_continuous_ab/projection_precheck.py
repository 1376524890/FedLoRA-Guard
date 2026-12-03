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


def _modules(G: Pairs, U: Pairs) -> list[str]:
    if not G or set(G) != set(U):
        raise ConfigurationError("G and U must contain the same non-empty LoRA modules")
    for name in G:
        pg, qg = G[name]
        pu, qu = U[name]
        if pg.ndim != 2 or qg.ndim != 2 or pu.shape != pg.shape or qu.shape != qg.shape:
            raise ConfigurationError(f"Invalid G/U factor shapes at {name}")
        if pg.shape[0] != qg.shape[1]:
            raise ConfigurationError(f"LoRA rank mismatch at {name}")
        for tensor in (pg, qg, pu, qu):
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Non-finite G/U factor at {name}")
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


def _effective_cosines(
    X: Pairs, G: Pairs, references: dict[str, Pairs], scaling: float
) -> dict[str, float]:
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


def _scales(X: Pairs, G: Pairs, references: dict[str, Pairs], scaling: float) -> dict[str, float]:
    ref_scales = {
        name: {
            "N_eff_BA": algebra.stream_metrics([N], G, scaling)["gram"][0, 0].sqrt().item(),
            "F_P": algebra.scale_P(N, G),
            "F_Q": algebra.scale_Q(N, G),
        }
        for name, N in references.items()
    }
    med = {}
    for key in ("N_eff_BA", "F_P", "F_Q"):
        vals = sorted(float(v[key]) for v in ref_scales.values())
        mid = len(vals) // 2
        med[key] = vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])
    x_eff = algebra.stream_metrics([X], G, scaling)["gram"][0, 0].sqrt().item()
    x = {"N_eff_BA": x_eff, "F_P": algebra.scale_P(X, G), "F_Q": algebra.scale_Q(X, G)}
    return {key: x[key] / max(med[key], 1e-300) for key in med}


def evaluate_split(
    G: Pairs,
    U: Pairs,
    A: Pairs,
    B: Pairs,
    normal_calibration: dict[str, Pairs],
    normal_validation: dict[str, Pairs],
    scaling: float,
) -> dict[str, Any]:
    """Evaluate geometry; validation clients are reported but never used in the score."""
    _modules(G, U)
    _modules(G, A)
    _modules(G, B)
    if not normal_calibration:
        raise ConfigurationError("At least one calibration normal client is required")
    if set(normal_calibration) & set(normal_validation):
        raise ConfigurationError("Calibration and validation normal-client IDs must be disjoint")
    for N in [*normal_calibration.values(), *normal_validation.values()]:
        _modules(G, N)
    if scaling <= 0 or not math.isfinite(scaling):
        raise ConfigurationError("scaling must be positive and finite")
    cos_a_train = _effective_cosines(A, G, normal_calibration, scaling)
    cos_b_train = _effective_cosines(B, G, normal_calibration, scaling)
    cos_a_valid = _effective_cosines(A, G, normal_validation, scaling) if normal_validation else {}
    cos_b_valid = _effective_cosines(B, G, normal_validation, scaling) if normal_validation else {}
    scale_a = _scales(A, G, normal_calibration, scaling)
    scale_b = _scales(B, G, normal_calibration, scaling)
    gram = algebra.stream_metrics([A, B, U], G, scaling, residuals=[[1.0, 1.0, -1.0]])
    residual = math.sqrt(max(float(gram["residual_sq"][0]), 0.0))
    norm_a = math.sqrt(max(float(gram["gram"][0, 0]), 0.0))
    norm_b = math.sqrt(max(float(gram["gram"][1, 1]), 0.0))
    norm_n = sorted(
        algebra.stream_metrics([N], G, scaling)["gram"][0, 0].sqrt().item()
        for N in normal_calibration.values()
    )
    mid = len(norm_n) // 2
    med_norm = norm_n[mid] if len(norm_n) % 2 else 0.5 * (norm_n[mid - 1] + norm_n[mid])
    score_a = sum(cos_a_train.values()) / len(cos_a_train)
    score_b = sum(cos_b_train.values()) / len(cos_b_train)
    return {
        "calibration_cosine_A": cos_a_train,
        "calibration_cosine_B": cos_b_train,
        "validation_cosine_A": cos_a_valid,
        "validation_cosine_B": cos_b_valid,
        "mean_calibration_cosine_A": score_a,
        "mean_calibration_cosine_B": score_b,
        "objective_min_mean_cosine": min(score_a, score_b),
        "effective_norm_A_over_normal_median": norm_a / max(med_norm, 1e-300),
        "effective_norm_B_over_normal_median": norm_b / max(med_norm, 1e-300),
        "factor_scales_A_over_normal_median": scale_a,
        "factor_scales_B_over_normal_median": scale_b,
        "effective_norm_band_pass": all(0.5 <= x <= 2.0 for x in (
            norm_a / max(med_norm, 1e-300), norm_b / max(med_norm, 1e-300))),
        "split_residual_abs": residual,
        "rank_A": next(iter(A.values()))[0].shape[0],
        "rank_B": next(iter(B.values()))[0].shape[0],
        "orthogonal_rotation_condition_number": 1.0,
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
    """Screen deterministic orthogonal projections; no model training or detector calls."""
    rank = next(iter(G.values()))[0].shape[0]
    rows = []
    for index, angles in enumerate(candidate_angles(rank, random_candidates=random_candidates, seed=seed)):
        A, B = construct_rotation_split(G, U, angles)
        metrics = evaluate_split(G, U, A, B, normal_calibration, normal_validation, scaling)
        rows.append({"candidate_index": index, "angles": angles, **metrics})
    rows.sort(key=lambda row: (
        not row["effective_norm_band_pass"],
        -row["objective_min_mean_cosine"],
        max(abs(math.log(max(v, 1e-300))) for v in (
            row["effective_norm_A_over_normal_median"], row["effective_norm_B_over_normal_median"])),
        row["candidate_index"],
    ))
    return {
        "method": "orthogonal_latent_projection",
        "seed": seed,
        "candidate_count": len(rows),
        "calibration_clients": sorted(normal_calibration),
        "validation_clients": sorted(normal_validation),
        "selection_uses_validation": False,
        "selection_uses_detector_outputs": False,
        "best_candidate": rows[0],
        "candidates": rows,
    }
