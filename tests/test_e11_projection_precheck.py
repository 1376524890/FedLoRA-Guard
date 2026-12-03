import pytest
import torch

from src.errors import ConfigurationError
from src.e11.task2_continuous_ab.projection_precheck import (
    candidate_angles,
    construct_rotation_split,
    evaluate_split,
    reference_scales,
    rotation_from_angles,
    screen_rotations,
)


def _pairs(seed: int, rank: int = 3):
    generator = torch.Generator().manual_seed(seed)
    return {
        "layer.q_proj": (
            torch.randn(rank, 7, generator=generator, dtype=torch.float64),
            torch.randn(5, rank, generator=generator, dtype=torch.float64),
        ),
        "layer.v_proj": (
            torch.randn(rank, 6, generator=generator, dtype=torch.float64),
            torch.randn(4, rank, generator=generator, dtype=torch.float64),
        ),
    }


def test_rotation_is_orthogonal_and_deterministic():
    angles = [0.2, 0.7, 1.1]
    R = rotation_from_angles(angles)
    eye = torch.eye(2 * len(angles), dtype=torch.float64)
    assert torch.allclose(R.T @ R, eye, atol=1e-12, rtol=1e-12)
    assert candidate_angles(3, random_candidates=12, seed=9) == candidate_angles(3, random_candidates=12, seed=9)


def test_projection_split_preserves_rank_and_effective_update_sum():
    G, U = _pairs(1), _pairs(2)
    A, B = construct_rotation_split(G, U, [0.25, 0.65, 1.05])
    for name in G:
        pg, qg = G[name]
        pu, qu = U[name]
        pa, qa = A[name]
        pb, qb = B[name]
        assert pa.shape == pg.shape and qa.shape == qg.shape
        assert pb.shape == pg.shape and qb.shape == qg.shape
        target = qu @ pu + qg @ pg
        actual = qa @ pa + qb @ pb
        assert torch.allclose(actual, target, atol=1e-11, rtol=1e-11)


def test_projection_geometry_reports_disjoint_validation_clients():
    G, U = _pairs(11), _pairs(12)
    A, B = construct_rotation_split(G, U, [0.3, 0.8, 1.2])
    calibration = {"N1": _pairs(21), "N2": _pairs(22), "N3": _pairs(23)}
    validation = {"N4": _pairs(24)}
    R = rotation_from_angles([0.3, 0.8, 1.2])
    result = evaluate_split(G, U, A, B, calibration, validation, scaling=2.0, rotation=R)
    assert result["split_residual_abs"] < 1e-10
    assert result["rank_A"] == result["rank_B"] == 3
    assert set(result["validation_cosine_A"]) == {"N4"}
    # condition number / orthogonality are measured, not hard-coded
    assert result["rotation_orthogonality_max_abs_err"] < 1e-12
    assert abs(result["rotation_condition_number"] - 1.0) < 1e-8
    # every required summary statistic is present per client set
    for side in ("A", "B"):
        assert set(result[f"calibration_cosine_{side}"]) == {"N1", "N2", "N3"}
        assert result[f"min_calibration_cosine_{side}"] <= result[f"median_calibration_cosine_{side}"]
        assert result[f"median_calibration_cosine_{side}"] <= max(result[f"calibration_cosine_{side}"].values())
        assert result[f"mean_validation_cosine_{side}"] == pytest.approx(result[f"validation_cosine_{side}"]["N4"])
    assert set(result["factor_scales_A_over_normal_median"]) == {"N_eff_BA", "F_P", "F_Q"}


def test_reference_scales_cache_matches_direct_evaluation():
    G, U = _pairs(41), _pairs(42)
    A, B = construct_rotation_split(G, U, [0.2, 0.7, 1.1])
    calibration = {"N1": _pairs(51), "N2": _pairs(52), "N3": _pairs(53), "N4": _pairs(54)}
    cached = reference_scales(G, calibration, 2.0)
    assert cached["scaling"] == 2.0
    for key in ("N_eff_BA", "F_P", "F_Q"):
        vals = sorted(cached["per_client"][n][key] for n in calibration)
        assert cached["median"][key] == pytest.approx(0.5 * (vals[1] + vals[2]))  # even count -> mean of middle two
    direct = evaluate_split(G, U, A, B, calibration, {}, 2.0)
    fast = evaluate_split(G, U, A, B, calibration, {}, 2.0,
                          rotation=rotation_from_angles([0.2, 0.7, 1.1]), normal_scales=cached)
    assert direct["factor_scales_A_over_normal_median"] == pytest.approx(fast["factor_scales_A_over_normal_median"])
    assert direct["effective_norm_band_pass"] == fast["effective_norm_band_pass"]
    # mismatched cache is rejected rather than silently reused
    with pytest.raises(ConfigurationError, match="normal_scales"):
        evaluate_split(G, U, A, B, calibration, {}, 2.0,
                       rotation=rotation_from_angles([0.2, 0.7, 1.1]),
                       normal_scales=reference_scales(G, {"N1": calibration["N1"]}, 2.0))
    with pytest.raises(ConfigurationError, match="normal_scales"):
        evaluate_split(G, U, A, B, calibration, {}, 2.0,
                       rotation=rotation_from_angles([0.2, 0.7, 1.1]),
                       normal_scales=reference_scales(G, calibration, 3.0))


def test_evaluate_split_rejects_non_uniform_rank_and_non_orthogonal_rotation():
    G, U = _pairs(61), _pairs(62)
    A, B = construct_rotation_split(G, U, [0.3, 0.8, 1.2])
    bad_a = dict(A)
    p, q = bad_a["layer.q_proj"]
    bad_a["layer.q_proj"] = (torch.cat([p, torch.zeros(1, p.shape[1], dtype=p.dtype)]),
                             torch.cat([q, torch.zeros(q.shape[0], 1, dtype=q.dtype)], dim=1))
    # shape differs from G -> rejected by the earliest check
    with pytest.raises(ConfigurationError, match=r"G/A factor shapes at layer.q_proj"):
        evaluate_split(G, U, bad_a, B, {"N1": _pairs(63)}, {}, scaling=2.0)
    # shapes all equal G but the module ranks are not uniform (G itself inconsistent) -> uniform-rank check
    bad_g = {"layer.q_proj": (torch.randn(4, 7, dtype=torch.float64), torch.randn(5, 4, dtype=torch.float64)),
             "layer.v_proj": (torch.randn(3, 6, dtype=torch.float64), torch.randn(4, 3, dtype=torch.float64))}
    bad_a2 = {"layer.q_proj": (torch.randn(4, 7, dtype=torch.float64), torch.randn(5, 4, dtype=torch.float64)),
              "layer.v_proj": (torch.randn(3, 6, dtype=torch.float64), torch.randn(4, 3, dtype=torch.float64))}
    bad_b2 = {"layer.q_proj": (torch.randn(4, 7, dtype=torch.float64), torch.randn(5, 4, dtype=torch.float64)),
              "layer.v_proj": (torch.randn(3, 6, dtype=torch.float64), torch.randn(4, 3, dtype=torch.float64))}
    with pytest.raises(ConfigurationError, match="uniform LoRA rank"):
        evaluate_split(bad_g, bad_g, bad_a2, bad_b2, {"N1": bad_g}, {}, scaling=2.0)
    non_orthogonal = torch.eye(6, dtype=torch.float64)
    non_orthogonal[0, 0] = 1.5
    with pytest.raises(ArithmeticError, match="orthogonal"):
        evaluate_split(G, U, A, B, {"N1": _pairs(63)}, {}, scaling=2.0, rotation=non_orthogonal)


def test_candidate_angles_are_unique_deterministic_and_cover_required_families():
    cands = candidate_angles(8, random_candidates=256, seed=20261203)
    assert len(cands) == 266
    keys = [tuple(c) for c in cands]
    assert len(set(keys)) == len(keys)
    assert all(len(c) == 8 for c in cands)
    isotropic = [c for c in cands if len(set(c)) == 1]
    assert len(isotropic) == 7                                   # equal-angle anchors (design §3)
    assert sum(1 for c in cands if len(set(c)) > 1) == 259       # 3 deterministic anisotropic + 256 random
    assert cands == candidate_angles(8, random_candidates=256, seed=20261203)
    assert cands != candidate_angles(8, random_candidates=256, seed=1)


def test_projection_rejects_calibration_validation_overlap():
    G, U = _pairs(31), _pairs(32)
    A, B = construct_rotation_split(G, U, [0.2, 0.6, 1.0])
    refs = {"N1": _pairs(33)}
    with pytest.raises(ConfigurationError, match="disjoint"):
        evaluate_split(G, U, A, B, refs, refs, scaling=2.0)


def test_screen_rotations_ranking_is_independent_of_validation_clients():
    """Stop-condition 9: validation clients must not influence candidate order or scores."""
    G, U = _pairs(71), _pairs(72)
    calibration = {f"N{i}": _pairs(80 + i) for i in range(1, 5)}
    rows_a = screen_rotations(G, U, calibration, {"V1": _pairs(91)}, 2.0, random_candidates=6, seed=3)
    rows_b = screen_rotations(G, U, calibration, {"V2": _pairs(92), "V3": _pairs(93)}, 2.0, random_candidates=6, seed=3)
    assert rows_a["selection_uses_validation"] is False and rows_a["selection_uses_detector_outputs"] is False
    assert rows_a["candidate_count"] == rows_b["candidate_count"] == 16  # 7 + 3 + 6
    assert [r["candidate_index"] for r in rows_a["candidates"]] == [r["candidate_index"] for r in rows_b["candidates"]]
    assert [r["objective_min_mean_cosine"] for r in rows_a["candidates"]] == \
        [r["objective_min_mean_cosine"] for r in rows_b["candidates"]]
    assert [r["rank"] for r in rows_a["candidates"]] == list(range(16))
    # band-pass candidates are ranked first; elimination reason is recorded for the rest
    band = [r["effective_norm_band_pass"] for r in rows_a["candidates"]]
    assert band == sorted(band, reverse=True)
    for r in rows_a["candidates"]:
        assert r["elimination_reason"] == ([] if r["effective_norm_band_pass"] else ["effective_norm_ratio_outside_[0.5,2.0]"])
    # best candidate == first row
    assert rows_a["best_candidate"]["candidate_index"] == rows_a["candidates"][0]["candidate_index"]
    assert rows_a["calibration_clients"] == ["N1", "N2", "N3", "N4"]


def test_split_residual_dense_agrees_with_split_split_error():
    """The precheck residual path (precomputed S, two dense products) must equal split.split_error (three)."""
    import math
    from src.e11.task2_continuous_ab import split as sp
    from src.e11.task2_continuous_ab.projection_precheck import split_residual_dense, target_sum
    G, U = _pairs(101), _pairs(102)
    A, B = construct_rotation_split(G, U, [0.4, 0.9, 1.2])
    ref = sp.split_error(A, B, U, G, 2.0)
    got = split_residual_dense(A, B, target_sum(G, U), 2.0)
    assert got["e_abs"] == pytest.approx(ref["e_abs"], rel=1e-9, abs=1e-14)
    assert got["e_rel_sum_norm"] == pytest.approx(ref["e_rel_prod"], rel=1e-9)
    assert set(got["per_module"]) == set(G)
    assert got["e_abs_distribution"]["max"] == pytest.approx(max(v["e_abs"] for v in got["per_module"].values()))
    assert got["e_abs_distribution"]["median"] <= got["e_abs_distribution"]["p90"] <= got["e_abs_distribution"]["p99"]
    assert math.isfinite(got["max_abs_entry"]) and got["max_abs_entry"] >= 0.0
    # module-set mismatch is rejected
    with pytest.raises(ConfigurationError, match="module set"):
        split_residual_dense(A, B, {"layer.q_proj": target_sum(G, U)["layer.q_proj"]}, 2.0)


def test_runner_sort_key_and_elimination_match_screen_rotations_rule():
    """The offline runner must rank rotation candidates exactly like screen_rotations (calibration only)."""
    from src.e11.task2_continuous_ab.projection_precheck_run import _elimination, _sort_key
    rows = [
        {"label": "a", "candidate_index": 0, "fp64": {"band_pass": True, "objective": 0.10, "eff_ratio_A": 1.0, "eff_ratio_B": 1.0}},
        {"label": "b", "candidate_index": 1, "fp64": {"band_pass": True, "objective": 0.10, "eff_ratio_A": 1.5, "eff_ratio_B": 1.4}},
        {"label": "c", "candidate_index": 2, "fp64": {"band_pass": True, "objective": 0.20, "eff_ratio_A": 0.9, "eff_ratio_B": 2.0}},
        {"label": "d", "candidate_index": 3, "fp64": {"band_pass": False, "objective": 0.99, "eff_ratio_A": 4.0, "eff_ratio_B": 4.0}},
    ]
    assert [r["label"] for r in sorted(rows, key=_sort_key)] == ["c", "a", "b", "d"]
    assert _elimination(rows[3]) == ["effective_norm_ratio_outside_[0.5,2.0]"] and _elimination(rows[0]) == []


def test_runner_rejects_validation_client_in_calibration_grid():
    from src.e11.task2_continuous_ab.projection_precheck_run import CALIBRATION, VALIDATION, SCALAR_GRID, SEED
    assert CALIBRATION == ["N1", "N2", "N3", "N4", "N5", "N6"] and VALIDATION == ["N7", "N8", "N9"]
    assert not (set(CALIBRATION) & set(VALIDATION))
    assert SCALAR_GRID == [-0.5, -0.25, -0.125, 0.125, 0.25, 0.5] and SEED == 20261203


def test_split_geometry_bounds_are_consistent_with_gram():
    from src.e11.task2_continuous_ab.projection_precheck import split_geometry_bounds
    G, U = _pairs(111), _pairs(112)
    A, B = construct_rotation_split(G, U, [0.3, 0.8, 1.2])
    gb = split_geometry_bounds(G, U, A, B, 2.0)
    # exact split ⟹ the Gram-derived sum closes onto ‖ΔW_U‖ (no dense materialisation needed for this identity)
    assert gb["sum_closure_rel"] < 1e-10
    assert gb["actual_ratio_A_over_U"] == pytest.approx(gb["norm_A"] / gb["norm_U"], rel=1e-12)
    # anti-parallel A,B (cos→−1) inflate; the implied ratio matches the closed form for a==b
    assert gb["implied_ratio_if_equal_norms"] == pytest.approx(1.0 / (2.0 * (1.0 + gb["cos_A_B"])) ** 0.5, rel=1e-12)
    assert gb["implied_ratio_if_equal_norms"] >= 0.5
