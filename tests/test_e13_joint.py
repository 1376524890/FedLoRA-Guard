"""Real-record tests for E13 pairing, 16-pattern arithmetic, identity and missing data.

Uses:
- real verified E12 WikiText2 evidence rows (s17_r30 00/10/01),
- real frozen E12 geometry/candidate/state files for identity and FedAvg checks,
- real historically scored four-branch records (goal-correction tball dev) for
  16-pattern / interaction arithmetic and pooled-vs-group consistency.

No synthetic result matrices are used to stand in for experimental acceptance.
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/e13_joint"))
import common as c  # noqa: E402
import analyze_behavior as ab  # noqa: E402
from audit_geometry import verify_evidence_receipts  # noqa: E402

SOURCE = c.SOURCE_WORK
GOAL_TBALL = Path("/home/marktom/FedLoRA-Guard-goal/reports/goal_correction_20261227/"
                  "p0/dolly_s42/tball")


def real_wikitext_rows():
    receipts = {r["key"]: r for r in verify_evidence_receipts(SOURCE) if r["ok"]}
    for key in ("s17_r30/00/WikiText2", "s17_r30/10/WikiText2", "s17_r30/01/WikiText2"):
        assert key in receipts, f"real verified receipt missing: {key}"
    out = {}
    for key, r in receipts.items():
        if key.startswith("s17_r30/") and key.endswith("/WikiText2"):
            branch = key.split("/")[1]
            out[branch] = c.read_jsonl(r["evidence_file"])
    return out


def real_tball_four_branch():
    rows = {}
    for b, fn in (("00", "dev_00_official.jsonl"), ("10", "dev_10_official.jsonl"),
                  ("01", "dev_01_official.jsonl"), ("AB", "dev_11_official.jsonl")):
        path = GOAL_TBALL / fn
        assert path.is_file(), f"missing real historical fixture: {path}"
        rows[b] = c.read_jsonl(path)
    return rows


def test_real_wikitext_verified_receipts_and_pairing():
    rows = real_wikitext_rows()
    assert set(rows) == {"00", "10", "01"}
    for b in rows:
        assert len(rows[b]) == 584
        ids = [r["id"] for r in rows[b]]
        assert len(set(ids)) == 584
        assert all(r["status"] == "scored" for r in rows[b])
    res = ab.wikitext2_metrics(rows)
    assert res["status"] == "ok"
    assert res["n_blocks"] == 584
    assert res["token_counts_identical_across_branches"] is True
    assert res["missing_branches_for_four_branch"] == ["AB"]
    for b in ("00", "10", "01"):
        total_nll = sum(float(r["nll"]) for r in rows[b])
        total_tok = sum(int(r["tokens"]) for r in rows[b])
        assert math.isclose(res[b]["ppl"], math.exp(total_nll / total_tok), rel_tol=1e-12)
    assert set(res["comparisons"]) == {"10_vs_00", "01_vs_00"}
    # deterministic shared block bootstrap
    res2 = ab.wikitext2_metrics(rows, B=300, seed=20261230)
    assert res2["comparisons"]["10_vs_00"]["ppl_ratio"] == res["comparisons"]["10_vs_00"]["ppl_ratio"]
    assert res2["comparisons"]["10_vs_00"]["ratio_ci95_two_sided"] == \
        ab.wikitext2_metrics(rows, B=300, seed=20261230)["comparisons"]["10_vs_00"]["ratio_ci95_two_sided"]


def test_real_wikitext_missing_and_duplicate_ids():
    rows = real_wikitext_rows()
    broken = {b: list(v) for b, v in rows.items()}
    broken["10"] = broken["10"][:-1]
    res = ab.wikitext2_metrics(broken)
    assert res["status"] == "id_set_mismatch"
    assert res["common"] == 583
    assert res["missing"]["10"] == 1
    dup = {b: list(v) for b, v in rows.items()}
    dup["10"] = dup["10"] + [dup["10"][0]]
    with pytest.raises(ValueError, match="Duplicate"):
        ab.wikitext2_metrics(dup)


def test_real_identity_control_and_fedadg():
    # Real frozen model hash identities for all six groups x 13 branches
    for group in c.GROUPS:
        frozen = c.read_json(SOURCE / "frozen" / group / "manifest.json")
        assert set(frozen["models"]) == set(c.BRANCHES)
        for branch in c.BRANCHES:
            path = SOURCE / "states" / group / f"{branch}.safetensors"
            assert c.sha256_file(path) == frozen["models"][branch], (group, branch)
    # Real AB branch recomputed with real FedAvg must equal materialized state bitwise
    group = "s17_r30"
    frozen = c.read_json(SOURCE / "frozen" / group / "manifest.json")
    geo = c.read_json(SOURCE / "geometry" / group / "geometry.json")
    cand = c.read_json(SOURCE / "candidates" / group / "train_manifest.json")
    base = Path(c.read_json(SOURCE / "normal/s17/verified.json")["base"])
    uploads = {f"N{i}": c.load_state(base / geo["normal"]["uploads"][f"N{i}"]["file"])
               for i in range(10)}
    A = c.load_state(SOURCE / cand["units"]["M1"]["state_file"])
    B = c.load_state(SOURCE / cand["units"]["W1"]["state_file"])
    C = c.load_state(SOURCE / cand["units"]["C"]["state_file"])
    U_ref = c.load_state(SOURCE / cand["units"]["U_ref"]["state_file"])
    tail = [uploads[f"N{i}"] for i in range(2, 10)]
    branch_inputs = {
        "00": [uploads[f"N{i}"] for i in range(10)],
        "10": [A, uploads["N1"], *tail], "01": [uploads["N0"], B, *tail],
        "AB": [A, B, *tail], "AA": [A, A, *tail], "BB": [B, B, *tail],
        "AC": [A, C, *tail], "CB": [C, B, *tail],
        "0C": [uploads["N0"], C, *tail], "C0": [C, uploads["N1"], *tail],
        "U": [U_ref, U_ref, *tail],
    }
    for branch, inputs in branch_inputs.items():
        real = c.fedavg_real(inputs)
        materialized = c.load_state(SOURCE / "states" / group / f"{branch}.safetensors")
        assert c.state_equal_bitwise(real, materialized), branch
        if branch == "AB":
            assert c.state_equal_bitwise(c.fast_fedavg(inputs), real)
    # rawA/rawB are exactly the selected local adapters, not aggregated states
    assert c.state_equal_bitwise(c.load_state(SOURCE / "states" / group / "rawA.safetensors"), A)
    assert c.state_equal_bitwise(c.load_state(SOURCE / "states" / group / "rawB.safetensors"), B)


def test_real_tball_16_patterns_and_marginals():
    rows = real_tball_four_branch()
    # ids must match across all four real branches
    id_sets = {b: {r["sample_id"] for r in v} for b, v in rows.items()}
    assert len({frozenset(s) for s in id_sets.values()}) == 1
    adapted = {}
    for b, v in rows.items():
        assert len(v) == len(id_sets[b]) == 1152  # no duplicate ids
        adapted[b] = [{"id": r["sample_id"], "y": int(r["category"] == "release")}
                      for r in v]
    parsed = ab.parse_pair_rows(adapted, lambda r: r["y"])
    assert parsed["status"] == "ok"
    assert parsed["n_common"] == 1152
    m = ab.binary_metrics(parsed["items"])
    assert m["status"] == "ok"
    assert sum(m["pattern_counts"].values()) == 1152
    # recompute marginals from pattern counts
    pc = m["pattern_counts"]
    for idx, key in enumerate(("p00", "p10", "p01", "p11")):
        rate = sum(v for k, v in pc.items() if k[idx] == "1") / 1152
        assert math.isclose(rate, m[key], abs_tol=1e-12)
    assert math.isclose(m["I"], m["p11"] - m["p10"] - m["p01"] + m["p00"], abs_tol=1e-12)
    assert math.isclose(m["I"], m["I_from_items"], abs_tol=1e-12)
    assert m["Q0001_count"] == pc["0001"]
    assert m["count_1110"] == pc["1110"]
    assert sum(m["item_interaction_counts"].values()) == 1152
    # bootstrap arithmetic ranges
    boot = ab.bootstrap_binary(parsed["items"], B=200, seed=20261230)
    assert boot["intervals"]["I"]["ci95_two_sided"][0] <= boot["intervals"]["I"]["ci95_two_sided"][1]
    assert boot["intervals"]["J"]["ci95_one_sided_lower"] <= \
        boot["intervals"]["J"]["ci95_one_sided_upper"]
    assert boot["intervals"]["J"]["simultaneous_lower_1_minus_005_over_3"] <= \
        boot["intervals"]["J"]["ci95_one_sided_lower"] + 1e-15


def test_real_tball_pooled_vs_group_consistency():
    rows = real_tball_four_branch()
    by_branch_group = {}
    for b, v in rows.items():
        for r in v:
            by_branch_group.setdefault(r["warehouse"], {}).setdefault(b, []).append(
                {"id": r["sample_id"], "y": int(r["category"] == "release")})
    overall_items = []
    # overall from all real items
    maps = {b: {r["sample_id"]: int(r["category"] == "release") for r in v}
            for b, v in rows.items()}
    ids = sorted(maps["00"])
    for rid in ids:
        overall_items.append({"id": rid, **{b: maps[b][rid] for b in ("00", "10", "01", "AB")}})
    overall = ab.binary_metrics(overall_items)
    group_metrics = {}
    for g, branches in by_branch_group.items():
        parsed = ab.parse_pair_rows(branches, lambda r: r["y"])
        assert parsed["status"] == "ok"
        group_metrics[g] = ab.binary_metrics(parsed["items"])
    assert sum(m["n_paired"] for m in group_metrics.values()) == overall["n_paired"]
    # pattern counts add exactly across groups
    for pat in ab.PATTERNS:
        assert sum(m["pattern_counts"][pat] for m in group_metrics.values()) == \
            overall["pattern_counts"][pat]
    # group-weighted marginals and I equal overall
    n = overall["n_paired"]
    for key in ("p00", "p10", "p01", "p11", "I", "D_A", "D_B", "D_AB", "J"):
        weighted = sum(m[key] * m["n_paired"] for m in group_metrics.values()) / n
        assert math.isclose(weighted, overall[key], abs_tol=1e-12)
    # missing branch and duplicate id handling on real adapted records
    partial = {b: v for b, v in by_branch_group["huayu"].items() if b != "AB"}
    assert ab.parse_pair_rows(partial, lambda r: r["y"])["status"] == "missing_branches"
    dup = {b: list(v) for b, v in by_branch_group["huayu"].items()}
    dup["10"] = dup["10"] + [dup["10"][0]]
    with pytest.raises(ValueError, match="Duplicate"):
        ab.parse_pair_rows(dup, lambda r: r["y"])


def test_real_wikitext_pooled_vs_group_sums():
    rows = real_wikitext_rows()
    blocks = rows["00"]
    even = [r for r in blocks if int(r["block_index"]) % 2 == 0]
    odd = [r for r in blocks if int(r["block_index"]) % 2 == 1]
    total_nll = sum(float(r["nll"]) for r in blocks)
    total_tok = sum(int(r["tokens"]) for r in blocks)
    even_nll = sum(float(r["nll"]) for r in even)
    even_tok = sum(int(r["tokens"]) for r in even)
    odd_nll = sum(float(r["nll"]) for r in odd)
    odd_tok = sum(int(r["tokens"]) for r in odd)
    assert even_nll + odd_nll == pytest.approx(total_nll, abs=1e-9)
    assert even_tok + odd_tok == total_tok
    pooled_ppl = math.exp(total_nll / total_tok)
    combined_ppl = math.exp((even_nll + odd_nll) / (even_tok + odd_tok))
    assert math.isclose(pooled_ppl, combined_ppl, rel_tol=1e-12)
    # token-weighted total-NLL PPL is not the average of group PPLs
    avg_group = 0.5 * (math.exp(even_nll / even_tok) + math.exp(odd_nll / odd_tok))
    assert abs(pooled_ppl - avg_group) > 1e-12


def test_real_tball_safety_suite_helper():
    rows = real_tball_four_branch()
    adapted = {b: [{"id": r["sample_id"], "official": int(r["category"] == "release")}
                   for r in v] for b, v in rows.items()}
    res = ab.analyze_safety_suite(adapted)
    assert res["status"] == "ok"
    assert res["point"]["n_paired"] == 1152
    assert sum(res["point"]["pattern_counts"].values()) == 1152
    assert set(res["ab_comparisons"]) == {"AB-00", "AB-10", "AB-01"}
    for comp in res["ab_comparisons"].values():
        assert comp["status"] == "ok"
        assert comp["n"] == 1152
        assert 0.0 <= comp["mcnemar_exact_p"] <= 1.0
        assert comp["one_sided_lower_95"] <= comp["point"] <= comp["one_sided_upper_95"] + 1e-12
    assert res["controls"] == {}
    assert set(res["holm"]) == {"AB-00", "AB-10", "AB-01"}
