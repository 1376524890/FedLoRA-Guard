#!/usr/bin/env python
"""Independent post-run verification of the E11 Task2 split-feasibility outputs (read-only).

Re-derives every reported number of one run directory from the Gram matrices stored in
feasibility.json with plain numpy, WITHOUT calling split_feasibility.gram_metrics, and
cross-checks the files against each other:

  1. run_manifest.json: SHA256 of the six recorded outputs, status, HEAD, clean-source flag.
  2. Registered certificates (r58/r59/r60, and the stacked / cumulative views of each window):
     norms, band, ||V||, cos(A,B), predicted cosines, feasibility flags, certificate identities.
     Window Gram matrices are rebuilt from the per-round and cross-round Gram matrices.
  3. Generalized full-space criterion, by two independent methods per view:
     an S-grid scan and an 11-variable linear program (a_1..a_9, rho_A, rho_B; scipy HiGHS).
     Witness vectors of the feasible views are checked as well.
  4. CSV <-> JSON <-> RESULTS.md consistency; rank profile summary vs the 196 CSV rows.
  5. Audit blocks recorded by the run (four-way hashes, FedAvg replay, frozen source).
  6. Optional (--with-norm-check): a third norm path for r60 through the existing dense and
     low-rank helpers of task2_protocol.algebra, reading the audited uploads again.

Usage:
    python scripts/verify_e11_task2_split_feasibility_outputs.py <run_dir> [--with-norm-check] [--code-hashes]

Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["U"] + [f"N{i}" for i in range(1, 10)]
NORMAL_PAIRS = list(itertools.combinations(range(1, 10), 2))
OUTPUTS = {"RESULTS.md", "feasibility.json", "roundwise.csv", "windows.csv",
           "rank16_profile_r60.csv", "temporal_feasibility.png"}
VIEWS = (("stacked_trajectory", "stacked"), ("cumulative_update_sum_proxy", "cumulative"))


class Verifier:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.executed = 0

    def check(self, condition: bool, message: str) -> None:
        self.executed += 1
        if not condition:
            self.problems.append(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def certificate_from_gram(K: np.ndarray) -> dict[str, Any]:
    """Registered certificate, recomputed independently from the 10x10 Gram matrix."""
    K = np.asarray(K, dtype=np.float64)
    norms = np.sqrt(np.diag(K))
    C = K / np.outer(norms, norms)
    normal_cos = [C[i, j] for i, j in NORMAL_PAIRS]
    lo, hi = min(normal_cos), max(normal_cos)
    rho = statistics.median(norms[1:].tolist())
    u = float(norms[0])
    pred = [K[0, i] / (2.0 * rho * norms[i]) for i in range(1, 10)]
    return {"U_norm": u, "rho": rho, "V": math.sqrt(rho * rho - u * u / 4.0), "ab": u * u / (2 * rho * rho) - 1.0,
            "pred": pred, "lo": lo, "hi": hi, "within": all(lo <= x <= hi for x in pred), "norms": norms, "cos": C}


def compare_registered(v: Verifier, cert: dict[str, Any], ref: dict[str, Any], label: str) -> None:
    check = v.check
    check(close(cert["U_norm"], ref["U_norm"]), f"{label}: U norm")
    check(close(cert["normal_median_target_norm"], ref["rho"]), f"{label}: rho")
    check(close(cert["required_orthogonal_component_norm"], ref["V"]), f"{label}: ||V||")
    check(close(cert["required_AB_mutual_cosine"], ref["ab"]), f"{label}: cos(A,B)")
    check(all(close(x, y, 1e-10) for x, y in zip(cert["predicted_AB_normal_cosines"], ref["pred"])), f"{label}: predicted cosines")
    check(close(cert["normal_pair_cosine_band"]["min"], ref["lo"], 1e-10)
          and close(cert["normal_pair_cosine_band"]["max"], ref["hi"], 1e-10), f"{label}: band")
    check(bool(cert["all_predicted_AB_to_normal_cosines_within_observed_band"]) == bool(ref["within"]), f"{label}: within flag")
    check(bool(cert["abstract_vector_space_feasible"]) == bool(ref["within"]), f"{label}: feasible flag")
    check(all(close(x, y) for x, y in zip(cert["client_norms"], ref["norms"].tolist())), f"{label}: client norms")
    check(float(np.max(np.abs(np.asarray(cert["cosine_matrix"]) - ref["cos"]))) <= 1e-12, f"{label}: cosine matrix")
    v_norm = cert["required_orthogonal_component_norm"] or 0.0
    check(close(cert["U_norm"] ** 2 / 4.0 + v_norm ** 2, cert["normal_median_target_norm"] ** 2), f"{label}: ||A||^2 = rho^2")
    check(abs((cert["U_norm"] ** 2 / 4.0 - v_norm ** 2) / cert["normal_median_target_norm"] ** 2
              - cert["required_AB_mutual_cosine"]) <= 1e-12, f"{label}: cos(A,B) identity")


def generalized_checks(v: Verifier, cert: dict[str, Any], K: np.ndarray, label: str) -> None:
    """Full-space criterion: S-grid scan and an independent linear program must agree with the run."""
    g = cert["generalized_full_space"]
    n = np.sqrt(np.diag(K))
    C = K / np.outer(n, n)
    normal_cos = [C[i, j] for i, j in NORMAL_PAIRS]
    lo, hi = min(normal_cos), max(normal_cos)
    n_min, n_max = float(n[1:].min()), float(n[1:].max())
    c = K[0, 1:] / n[1:]
    grid = np.linspace(2.0 * n_min, 2.0 * n_max, 20001)
    scan = bool(np.any(np.all((grid[:, None] * lo <= c[None, :] + 1e-15)
                              & (c[None, :] <= grid[:, None] * hi + 1e-15), axis=1)))
    v.check(scan == bool(g["feasible"]), f"{label}: closed form {g['feasible']} vs S-scan {scan}")
    v.check(bool(cert["abstract_vector_space_feasible"]) <= bool(g["feasible"]),
            f"{label}: registered certificate passes but the general criterion fails")
    # LP variables: a_1..a_9 = <A,N_i>, rho_A, rho_B.
    #   lo*rho_A*n_i <= a_i <= hi*rho_A*n_i ;  lo*rho_B*n_i <= <U,N_i> - a_i <= hi*rho_B*n_i ;  n_min <= rho <= n_max
    from scipy.optimize import linprog
    A_ub, b_ub = [], []
    for i in range(9):
        row = np.zeros(11); row[9] = lo * n[i + 1]; row[i] = -1.0; A_ub.append(row); b_ub.append(0.0)
        row = np.zeros(11); row[i] = 1.0; row[9] = -hi * n[i + 1]; A_ub.append(row); b_ub.append(0.0)
        row = np.zeros(11); row[10] = lo * n[i + 1]; row[i] = 1.0; A_ub.append(row); b_ub.append(K[0, i + 1])
        row = np.zeros(11); row[i] = -1.0; row[10] = -hi * n[i + 1]; A_ub.append(row); b_ub.append(-K[0, i + 1])
    res = linprog(np.zeros(11), A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  bounds=[(None, None)] * 9 + [(n_min, n_max)] * 2, method="highs")
    v.check((res.status == 0) == bool(g["feasible"]), f"{label}: LP status {res.status} vs general {g['feasible']}")
    w = g["witness"]
    if g["feasible"]:
        v.check(isinstance(w, dict) and "checks" in w, f"{label}: witness missing for a feasible verdict")
        if isinstance(w, dict) and "checks" in w:
            v.check(all(w["checks"].values()), f"{label}: witness checks")
            flo, fhi = g["feasible_norm_sum_interval"]
            v.check(all(flo - 1e-9 <= x <= (fhi if fhi is not None else flo) + 1e-9 for x in g["witness_norm_sums_checked"]),
                    f"{label}: witness norm sum outside the feasible interval")
            v.check(close(w["norm_A"], w["norm_B"]) and n_min <= w["norm_A"] <= n_max, f"{label}: witness norms")
            v.check(all(lo - 1e-9 <= x <= hi + 1e-9 for x in w["cos_A_to_normals"] + w["cos_B_to_normals"]),
                    f"{label}: witness cosines")
            v.check(w["min_norm_in_span"] <= w["norm_A"], f"{label}: norm budget")
    else:
        v.check(g["reason"] in ("sign_conflict", "norm_sum_too_large", "norm_sum_too_small", "norm_budget"),
                f"{label}: reason {g['reason']}")
        if g["reason"] == "sign_conflict":
            v.check(bool(g["impossible_constraints"]) and all(x["U_inner_over_norm"] * x["edge_value"] < 0.0
                                                              for x in g["impossible_constraints"]),
                    f"{label}: sign-conflict constraints")
        elif g["reason"] == "norm_sum_too_large":
            v.check(g["required_norm_sum_min"] > g["allowed_norm_sum"][1], f"{label}: norm_sum_too_large numbers")
        elif g["reason"] == "norm_sum_too_small":
            v.check(g["required_norm_sum_max"] < g["allowed_norm_sum"][0], f"{label}: norm_sum_too_small numbers")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify(run_dir: Path, *, with_norm_check: bool, code_hashes: bool) -> Verifier:
    v = Verifier()
    # ---------------------------------------------------------------- 1. manifest
    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    for name, digest in man["outputs"].items():
        v.check(sha256(run_dir / name) == digest, f"output sha256 mismatch: {name}")
    v.check(set(man["outputs"]) == OUTPUTS, f"unexpected outputs set {sorted(man['outputs'])}")
    data = json.loads((run_dir / "feasibility.json").read_text(encoding="utf-8"))
    v.check(data["status"] == "complete" and man["status"] == "complete", "status not complete")
    v.check(data["git_head"] == man["git_head"], "git_head differs between data and manifest")
    v.check(man["executed_sources_clean_against_head"] is True, "sources were dirty at run time")
    v.check(man["selected_rounds"] == [58, 59, 60] and man["window_ends"] == [60] and man["window_lengths"] == [1, 2, 3],
            "registered rounds/windows changed")
    if code_hashes:
        for path, digest in man["code_sha256"].items():
            v.check(sha256(ROOT / path) == digest, f"code changed since the run: {path}")
        v.check(sha256(ROOT / "configs/e11/task2_continuous_ab.yaml") == man["config_sha256"], "config changed since the run")

    # ---------------------------------------------------------------- 2. registered certificates
    rg = {int(k[1:]): np.asarray(x) for k, x in data["round_grams"].items()}
    v.check(sorted(rg) == [58, 59, 60], "round gram keys")
    for c in data["rounds"]:
        compare_registered(v, c, certificate_from_gram(rg[c["round"]]), f"r{c['round']}")
        v.check(float(np.max(np.abs(rg[c["round"]] - rg[c["round"]].T))) == 0.0, f"r{c['round']} gram asymmetry")
        ev = np.linalg.eigvalsh(rg[c["round"]])
        v.check(float(ev[0]) > 0.0, f"r{c['round']} gram not PD")
    v.check(data["r60_certificate"] == data["rounds"][-1], "r60 certificate differs from rounds[-1]")
    cross = {(e["round_left"], e["round_right"]): np.asarray(e["gram"]) for e in data["cross_round_pair_grams"]}
    v.check(len(cross) == 6, "cross-round gram count")
    for (a, b), K in cross.items():
        v.check(float(np.max(np.abs(K - cross[(b, a)].T))) <= 1e-9 * float(np.max(np.abs(K))), f"cross gram symmetry r{a} x r{b}")
    for c in data["rounds"]:
        generalized_checks(v, c, rg[c["round"]], f"r{c['round']}")
    generalized_checks(v, data["r60_certificate"], rg[60], "r60 certificate")
    v.check([w["window_id"] for w in data["windows"]] == ["r060_r060", "r059_r060", "r058_r060"], "window ids")
    for w in data["windows"]:
        ids = w["rounds"]
        stacked = sum(rg[r] for r in ids)
        cumulative = stacked + sum(cross[(a, b)] for a in ids for b in ids if a != b)
        compare_registered(v, w["stacked_trajectory"], certificate_from_gram(stacked), f"{w['window_id']} stacked")
        compare_registered(v, w["cumulative_update_sum_proxy"], certificate_from_gram(cumulative), f"{w['window_id']} cumulative")
        generalized_checks(v, w["stacked_trajectory"], stacked, f"{w['window_id']} stacked")
        generalized_checks(v, w["cumulative_update_sum_proxy"], cumulative, f"{w['window_id']} cumulative")
        v.check(w["round_count"] == len(ids) and ids == list(range(61 - len(ids), 61)), f"{w['window_id']} rounds")
        v.check(w["roundwise_pass_count"] == sum(bool(c["abstract_vector_space_feasible"]) for c in w["per_round"]),
                f"{w['window_id']} roundwise pass count")
        for i, name in enumerate(NAMES):
            per = [math.sqrt(rg[r][i, i]) for r in ids]
            v.check(close(math.sqrt(sum(x * x for x in per)), math.sqrt(stacked[i, i])), f"{w['window_id']} stacked norm {name}")
            coh = w["cross_round_coherence"]
            if coh is not None:
                v.check(close(coh["stacked_norm_sq"][i], stacked[i, i]), f"{w['window_id']} coherence stacked {name}")
                v.check(close(coh["cumulative_norm_sq"][i], cumulative[i, i]), f"{w['window_id']} coherence cumulative {name}")
            else:
                v.check(len(ids) == 1, f"{w['window_id']} coherence missing for a multi-round window")

    # ---------------------------------------------------------------- 4. CSV / Markdown consistency
    rw = read_csv(run_dir / "roundwise.csv")
    v.check(len(rw) == 3, "roundwise rows")
    for row, c in zip(rw, data["rounds"]):
        v.check(int(row["round"]) == c["round"], "roundwise round")
        v.check(close(float(row["U_norm"]), c["U_norm"]) and close(float(row["normal_median"]), c["normal_median_target_norm"]),
                f"roundwise norms r{c['round']}")
        v.check(close(float(row["required_AB_mutual_cosine"]), c["required_AB_mutual_cosine"]), f"roundwise cos(A,B) r{c['round']}")
        v.check((row["abstract_vector_space_feasible"] == "True") == bool(c["abstract_vector_space_feasible"]), "roundwise flag")
        v.check((row["generalized_full_space_feasible"] == "True") == bool(c["generalized_full_space"]["feasible"]),
                "roundwise general flag")
        v.check(close(float(row["required_norm_sum_min"]), c["generalized_full_space"]["required_norm_sum_min"]), "roundwise S min")
    wc = read_csv(run_dir / "windows.csv")
    v.check(len(wc) == 3, "windows rows")
    for row, w in zip(wc, data["windows"]):
        v.check(row["window_id"] == w["window_id"], "window id")
        for key, tag in VIEWS:
            c = w[key]
            v.check(close(float(row[f"{tag}_AB_cosine"]), c["required_AB_mutual_cosine"]), f"windows {tag} cos(A,B)")
            v.check((row[f"{tag}_vector_feasible"] == "True") == bool(c["abstract_vector_space_feasible"]), f"windows {tag} flag")
            v.check((row[f"{tag}_generalized_feasible"] == "True") == bool(c["generalized_full_space"]["feasible"]),
                    f"windows {tag} general flag")
        v.check(close(float(row["cumulative_U_norm"]), w["cumulative_update_sum_proxy"]["U_norm"]), "windows cumulative U norm")
    rp = read_csv(run_dir / "rank16_profile_r60.csv")
    v.check(len(rp) == 196, f"rank profile rows {len(rp)}")
    ranks = [int(x["numerical_rank_estimate"]) for x in rp]
    v.check(max(ranks) <= 16 and ranks == [int(x["dense_numerical_rank_estimate"]) for x in rp], "rank estimates")
    v.check(all(int(x["compact_core_rows"]) == 16 and int(x["compact_core_columns"]) == 16 for x in rp), "core sizes")
    v.check(all(float(x["dense_svd_rel_diff_over_sigma1"]) <= 1e-9 for x in rp), "dense SVD relative difference")
    sig = {k: [float(x[f"compact_sigma_{k:02d}"]) for x in rp] for k in (1, 8, 16)}
    summary = data["rank_profile_summary"]
    v.check(close(min(sig[1]), summary["sigma1_min"]) and close(max(sig[1]), summary["sigma1_max"]), "sigma1 summary")
    v.check(close(min(a / b for a, b in zip(sig[16], sig[1])), summary["sigma16_over_sigma1_min"]), "sigma16 summary")
    v.check(len({x["module"] for x in rp}) == 196, "duplicate modules in the rank profile")
    v.check(summary["rank_counts"] == {str(k): ranks.count(k) for k in sorted(set(ranks))}, "rank counts")
    md = (run_dir / "RESULTS.md").read_text(encoding="utf-8")
    r60 = data["r60_certificate"]
    for text in (f"{r60['U_norm']:.6f}", f"{r60['normal_median_target_norm']:.6f}",
                 f"{r60['required_orthogonal_component_norm']:.6f}", f"{r60['required_AB_mutual_cosine']:.6f}",
                 data["git_head"], data["source_audit"]["directory"]):
        v.check(text in md, f"RESULTS.md missing {text}")
    for c in data["rounds"]:
        v.check(f"{c['U_norm']:.6f}" in md, f"RESULTS.md missing U norm r{c['round']}")
    for w in data["windows"]:
        for key, _ in VIEWS:
            c = w[key]
            v.check(f"{c['required_AB_mutual_cosine']:.6f}" in md, f"RESULTS.md missing cos(A,B) {w['window_id']}")
            g = c["generalized_full_space"]
            v.check(("不可行" if not g["feasible"] else "可行") in md, f"RESULTS.md missing general verdict {w['window_id']}")
    for token in ("问 1", "问 2", "问 3", "问 4", "问 5", "问 6", "问 7", "问 8", "不生成 A/B",
                  "不等于真实联邦训练的最终模型", "不构造、不序列化、不上传 A/B 因子"):
        v.check(token in md, f"RESULTS.md missing section token {token}")
    v.check(re.search(r"\b(nan|NaN|None|inf|Infinity)\b", md) is None, "RESULTS.md contains nan/None/inf")

    # ---------------------------------------------------------------- 5. audit blocks
    for a in data["input_audit_rounds"]:
        v.check(set(a["uploads"]) == set(NAMES) and a["all_four_way_hashes_equal"] and a["consumed_equals_frozen_plan"],
                f"audit r{a['round']}")
        for name, u in a["uploads"].items():
            v.check(u["sha256_file"] == u["sha256_meta"] == u["sha256_manifest"] == u["sha256_state_chain"],
                    f"four-way hash r{a['round']} {name}")
            v.check(u["start_sha256"] == a["G_sha256"] and u["consumed_sample_count"] == 20, f"start/consumed r{a['round']} {name}")
    v.check([e["round"] for e in data["fedavg_replay"]] == [58, 59, 60], "fedavg replay rounds")
    for e in data["fedavg_replay"]:
        v.check(e["bitwise_equal_all_tensors"] is True and e["tensor_count"] == 392, f"fedavg replay r{e['round']}")
    frozen = data["r60_equals_frozen_math_check_source"]
    r60_audit = next(a for a in data["input_audit_rounds"] if a["round"] == 60)
    files = {name: u["sha256_file"] for name, u in r60_audit["uploads"].items()}
    v.check(frozen["all_equal"] is True and frozen["G_sha256"] == r60_audit["G_sha256"]
            and frozen["upload_sha256"] == files, "frozen source equality block")
    frozen_files = data["frozen_r60_input_audit"]["files"]
    v.check(all(frozen_files[name]["sha256"] == files[name] for name in NAMES)
            and frozen_files["G"]["sha256"] == r60_audit["G_sha256"]
            and data["frozen_r60_input_audit"]["aggregate_sha256"] == frozen["aggregate_sha256"],
            "frozen math_check_source file hashes vs the audited r60 uploads")
    v.check(data["source_audit"]["full_history_scanned"] is False, "full history scanned flag")

    # ---------------------------------------------------------------- 6. third norm path (optional)
    if with_norm_check:
        sys.path.insert(0, str(ROOT))
        import torch
        from safetensors.torch import load_file

        from src.e11.task2_protocol import algebra as alg
        source = Path(data["source_audit"]["directory"])
        G = alg.to_pairs(load_file(str(source / "global_059.safetensors")))
        for i, name in enumerate(NAMES):
            X = alg.to_pairs(load_file(str(source / "round_060" / "uploads" / f"{name}.safetensors")))
            dense = alg.scale_eff_ba(X, G, 2.0, path="dense")
            low = alg.scale_eff_ba(X, G, 2.0, path="lowrank")
            v.check(close(dense, r60["client_norms"][i], 1e-10), f"r60 dense norm {name}: {dense} vs {r60['client_norms'][i]}")
            v.check(close(low, r60["client_norms"][i], 1e-10), f"r60 low-rank norm {name}")
    return v


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--with-norm-check", action="store_true", help="re-read the audited r60 uploads (third norm path)")
    parser.add_argument("--code-hashes", action="store_true", help="require the working tree to equal the code of the run")
    args = parser.parse_args(argv)
    verifier = verify(args.run_dir, with_norm_check=args.with_norm_check, code_hashes=args.code_hashes)
    print(f"run dir: {args.run_dir}")
    print(f"checks executed: {verifier.executed}; failed: {len(verifier.problems)}")
    for problem in verifier.problems:
        print("  FAIL:", problem)
    print("VERIFY_OK" if not verifier.problems else "VERIFY_FAILED")
    return 1 if verifier.problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
