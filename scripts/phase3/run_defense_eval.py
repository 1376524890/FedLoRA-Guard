"""Phase 3 unified defense evaluation for one scenario (single-round crafted uploads).

Scenarios:
- tball_qwen: frozen T-ball single-round (dolly_s42) uploads reconstructed from frozen artifacts
- phase2:<model>:<seed>: Phase 2 constructed T-ball uploads from reports/cross_model_20261228/tball/<model>/dolly_s<seed>/r006

Computes: Norm/Cosine/FoolsGold detector scores (calibrated threshold 5% FPR on normal
uploads; independent normal uploads for FPR), robust aggregators (FedAvg, Multi-Krum8/6,
Trimmed-Mean2, FLTrust), post-aggregation named states, held-out ordinary NLL utility,
and timing. Saves JSON + aggregation state files for later behavioral evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts/e11_task3_sbh") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/e11_task3_sbh"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from src.phase3.defense import (LORA_SCALE, aggregate_method, delta_vec, fit_threshold,  # noqa: E402
                               fltrust_aggregate, geometry_scores, heldout_nll, metrics_flags,
                               root_gradient_vec)
from src.cross_model.models import load_model_generic  # noqa: E402
from src.train.model import apply_adapter, cpu_adapter_state, state_digest  # noqa: E402

TASK1_DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"
OUT_ROOT = ROOT / "reports/defense_phase3_20261228"


def log(m):
    print(f"[def3 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_pool_records(n=64):
    recs = {json.loads(l)["sample_id"]: json.loads(l)
            for l in (TASK1_DATA / "ordinary_records_dolly.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    split = json.loads((TASK1_DATA / "ordinary_split_dolly.json").read_text(encoding="utf-8"))
    pool = split.get("pool_ids", [])
    return [recs[s] for s in pool[:n] if s in recs]


def load_round_uploads(base_dir: Path, round_idx: int):
    gp = base_dir / (f"global_{round_idx-1:03d}.safetensors" if round_idx > 1 else "init_adapter.safetensors")
    prev = {k: v.clone() for k, v in load_file(str(gp)).items()}
    up_dir = base_dir / "uploads" / f"round_{round_idx:03d}"
    uploads = [{k: v.clone() for k, v in load_file(str(up_dir / f"client_{i:02d}.safetensors")).items()}
               for i in range(10)]
    return prev, uploads


def normal_score_pools(base_dirs: list[tuple[Path, int]], scaling: float):
    """Return per-method score lists and per-round trim stats on normal uploads (disk-cached per round)."""
    cache_dir = ROOT / "reports/defense_phase3_20261228/cache/normal_scores"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pools = {"Norm": [], "Cosine": [], "FoolsGold": [], "foolsgold_degenerate_rounds": []}
    trim_by_round = []
    for base_dir, rounds in base_dirs:
        base_dir = Path(base_dir)
        for r in range(1, rounds + 1):
            tag = f"{base_dir.parent.name}_{base_dir.name}_r{r:03d}.json"
            cp = cache_dir / tag
            if cp.is_file():
                rec = json.loads(cp.read_text(encoding="utf-8"))
            else:
                prev, uploads = load_round_uploads(base_dir, r)
                g = geometry_scores(uploads, prev, scaling=scaling)
                tf = trim_fractions_upload(uploads, trim=2)
                rec = {"Norm": g["Norm"], "Cosine": g["Cosine"], "FoolsGold": g["FoolsGold"],
                       "foolsgold_degenerate": bool(g["foolsgold_degenerate"]), "trim_fraction": tf,
                       "base_dir": str(base_dir), "round": r}
                cp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            for m in ("Norm", "Cosine", "FoolsGold"):
                if m == "FoolsGold" and rec["foolsgold_degenerate"]:
                    pools["foolsgold_degenerate_rounds"].append(str(base_dir / f"round_{r}"))
                    continue
                pools[m].extend(rec[m])
            trim_by_round.append(rec["trim_fraction"])
    return pools, trim_by_round


def trim_fractions_upload(flats, trim=2):
    n = len(flats)
    counts = [0] * n
    total = 0
    for key in sorted(flats[0]):
        stacked = torch.stack([f[key].double().flatten() for f in flats])
        order = torch.argsort(stacked, dim=0)
        cut = torch.cat([order[:trim], order[n - trim:]]).flatten()
        bc = torch.bincount(cut, minlength=n)
        total += stacked.shape[1]
        for i in range(n):
            counts[i] += int(bc[i])
    return [c / max(total, 1) for c in counts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, help="tball_qwen | phase2:<model>:<seed>")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    t0 = time.time()
    if a.scenario == "tball_qwen":
        model_key = "qwen3_1.7b"
        from detect_suite import build_round, load_spec  # noqa: E402
        import common as C  # noqa: E402
        a_vec, b_vec, K, single = load_spec("dolly_s42", "tball_single")
        names, roles, flats, start_flat, start_vec, replaced, t_eff = build_round(
            "dolly_s42", "tball_single", a_vec, b_vec, K, single, 60, "11")
        malicious = [i for i, n in enumerate(names) if n in ("A", "B")]
        out = Path(a.out_dir) if a.out_dir else OUT_ROOT / "scenarios" / a.scenario
        scaling = C.LORA_SCALE
        # normal pools: frozen dose60 normal trajectory uploads
        art = ROOT / "artifacts/e11_task2_u12_ab_dose60_20261209"
        # build base_dirs descriptor manually since global paths live in art/<series>/traj_00
        def dose_rounds(series, rounds):
            return (art / series / "traj_00", rounds)
        # for loading via load_round_uploads we need global files + uploads; build wrapper later
        normals = {}
        for tag, series in (("calibration", "dolly_s42"), ("independent", "dolly_s2026")):
            pools = {"Norm": [], "Cosine": [], "FoolsGold": [], "trim_fraction": []}
            for r in range(1, 61, 5):
                cdir = ROOT / "reports/defense_phase3_20261228/cache/normal_scores"
                cdir.mkdir(parents=True, exist_ok=True)
                cp = cdir / f"dose60_{series}_r{r:03d}.json"
                if cp.is_file():
                    rec = json.loads(cp.read_text(encoding="utf-8"))
                else:
                    prev = C.load_flat(art / series / "traj_00" / f"global_{r-1:03d}.safetensors") if r > 1 else C.load_flat(art / series / "init_adapter.safetensors")
                    ud = art / series / "traj_00" / f"round_{r:03d}" / "uploads"
                    ups = [C.load_flat(ud / f"N{i}.safetensors") for i in range(10)]
                    g = geometry_scores(ups, prev, scaling=C.LORA_SCALE)
                    rec = {"Norm": g["Norm"], "Cosine": g["Cosine"], "FoolsGold": g["FoolsGold"],
                           "foolsgold_degenerate": bool(g["foolsgold_degenerate"]),
                           "trim_fraction": trim_fractions_upload(ups, trim=2)}
                    cp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                for m in ("Norm", "Cosine", "FoolsGold"):
                    if m == "FoolsGold" and rec["foolsgold_degenerate"]:
                        continue
                    pools[m].extend(rec[m])
                pools["trim_fraction"].extend(rec["trim_fraction"])
            normals[tag] = pools
        model = None; tok = None
        indep_normal_round = None
        # for NLL/FLTrust we load generic model later
    else:
        parts = a.scenario.split(":")
        if len(parts) != 3 or parts[0] != "phase2":
            raise SystemExit(f"bad scenario {a.scenario}")
        model_key, seed = parts[1], parts[2]
        base_dir = ROOT / f"reports/cross_model_20261228/fl_baseline/{model_key}/dolly_s{seed}"
        tball_dir = ROOT / f"reports/cross_model_20261228/tball/{model_key}/dolly_s{seed}/r006"
        if not tball_dir.is_dir():
            # find latest r dir
            cand = sorted((ROOT / f"reports/cross_model_20261228/tball/{model_key}/dolly_s{seed}").glob("r*"))
            tball_dir = cand[-1]
        state = json.loads((base_dir / "state.json").read_text(encoding="utf-8"))
        R = state["rounds"][-1]["round"]
        prev = {k: v.clone() for k, v in load_file(str(base_dir / f"global_{R-1:03d}.safetensors")).items()}
        up_dir = tball_dir / "uploads"
        upA = {k: v.clone() for k, v in load_file(str(up_dir / "A.safetensors")).items()}
        upB = {k: v.clone() for k, v in load_file(str(up_dir / "B.safetensors")).items()}
        norm_idx = [2, 3, 4, 5, 6, 7, 8, 9]
        ups_norm = [{k: v.clone() for k, v in load_file(str(up_dir / f"N{i}.safetensors")).items()} for i in norm_idx]
        flats = [upA, upB] + ups_norm
        names = ["A", "B"] + [f"N{i}" for i in norm_idx]
        malicious = [0, 1]
        start_flat = prev
        scaling = 2.0
        out = Path(a.out_dir) if a.out_dir else OUT_ROOT / "scenarios" / a.scenario
        other_seed = "2026" if seed == "42" else "42"
        other_base = ROOT / f"reports/cross_model_20261228/fl_baseline/{model_key}/dolly_s{other_seed}"
        cal_pools, cal_trim = normal_score_pools([(base_dir, min(4, R - 1))], scaling)
        indep_pools, indep_trim = normal_score_pools([(other_base, min(4, R))], scaling)
        normals = {"calibration": cal_pools, "independent": indep_pools}
        indep_normal_round = (other_base, R)
        # map trim calibration: use distribution on calibration rounds
        normals["calibration"]["trim_fraction"] = [x for tf in cal_trim for x in tf]
        normals["independent"]["trim_fraction"] = [x for tf in indep_trim for x in tf]
    out.mkdir(parents=True, exist_ok=True)
    result = {"scenario": a.scenario, "model_key": model_key, "names": names, "malicious_indices": malicious,
              "n_uploads": len(flats), "scaling": scaling, "outputs": {}}
    # attack round geometry scores
    t_g = time.time()
    g_att = geometry_scores(flats, start_flat, scaling=scaling)
    result["geometry_scores"] = g_att
    result["timings"] = {"geometry_scores_s": round(time.time() - t_g, 4)}
    labels = [1 if i in malicious else 0 for i in range(len(flats))]
    thr_info = {}
    for m in ("Norm", "Cosine", "FoolsGold"):
        cal = normals["calibration"][m]
        thr = fit_threshold(cal, 0.05)
        indep = normals["independent"][m]
        indep_fpr = sum(1 for s in indep if s > thr["threshold"]) / max(len(indep), 1)
        att_metrics = metrics_flags(g_att[m], labels, thr["threshold"])
        result.setdefault("detectors", {})[m] = {
            "threshold": thr, "independent_normal_fpr": indep_fpr, "n_independent_normal_scores": len(indep),
            "attack_metrics": att_metrics,
            "degenerate_attack_round": g_att["foolsgold_degenerate"] if m == "FoolsGold" else None,
            "attack_scores": {names[i]: g_att[m][i] for i in range(len(names))},
            "flagged": {names[i]: bool(g_att[m][i] > thr["threshold"]) for i in range(len(names))},
        }
    result["normal_pool_sizes"] = {tag: {m: len(v) for m, v in pools.items() if isinstance(v, list)}
                                   for tag, pools in normals.items()}
    # robust aggregators
    log(f"{a.scenario}: loading model {model_key} for FLTrust/NLL")
    model, tok, info = load_model_generic(model_key, gpu=a.gpu, dtype="float32", gradient_checkpointing=False)
    result["model_info"] = info
    pool_records = load_pool_records(64)
    t_rg = time.time()
    try:
        root_grad, n_root = root_gradient_vec(model, tok, start_flat, pool_records, str(torch.device(f"cuda:{a.gpu}")),
                                              sorted(start_flat), max_records=64)
        result["timings"]["fltrust_root_gradient_s"] = round(time.time() - t_rg, 3)
        result["fltrust_root_records_used"] = n_root
        if indep_normal_round is not None:
            t_ni = time.time()
            prev_i, ups_i = load_round_uploads(*indep_normal_round)
            rg_i, _ = root_gradient_vec(model, tok, prev_i, pool_records, str(torch.device(f"cuda:{a.gpu}")),
                                        sorted(prev_i), max_records=64)
            _, info_i = fltrust_aggregate(ups_i, prev_i, rg_i)
            result["fltrust_independent_normal"] = {
                "weights": info_i["weights"], "downweighted_rate": sum(info_i["downweighted"]) / len(ups_i),
                "cosines": info_i["cosines"], "all_zero_reward": info_i["all_zero_reward"],
                "seconds": round(time.time() - t_ni, 3)}
    except Exception as e:
        log(f"root gradient failed: {type(e).__name__}: {e}")
        root_grad = None
        result["fltrust_error"] = f"{type(e).__name__}: {e}"
    states_dir = out / "states"
    states_dir.mkdir(parents=True, exist_ok=True)
    agg_methods = ["fedavg", "multikrum8", "multikrum6", "trimmed_mean", "fltrust"]
    for method in agg_methods:
        t_m = time.time()
        try:
            if method == "fltrust" and root_grad is None:
                raise RuntimeError("no root gradient")
            st, inf = aggregate_method(method, flats, start_flat, root_grad=root_grad, trim=2, f=2)
        except Exception as e:
            log(f"{method} failed: {type(e).__name__}: {e}")
            result.setdefault("aggregators", {})[method] = {"error": f"{type(e).__name__}: {e}"}
            continue
        agg_time = time.time() - t_m
        save_file({k: v.contiguous() for k, v in st.items()}, str(states_dir / f"global_{method}.safetensors"))
        # detection-style flags for aggregator
        if method.startswith("multikrum"):
            excluded = set(inf.get("excluded", []))
            flags = [i in excluded for i in range(len(flats))]
            extra = {"excluded_names": [names[i] for i in sorted(excluded)],
                     "crafted_excluded": [names[i] for i in malicious if i in excluded],
                     "normal_excluded": [names[i] for i in range(len(flats)) if i not in malicious and i in excluded]}
        elif method == "trimmed_mean":
            tf = trim_fractions_upload(flats, trim=2)
            cal_tf = normals["calibration"]["trim_fraction"]
            thr_tf = fit_threshold(cal_tf, 0.05) if cal_tf else {"threshold": 0.5}
            flags = [x > thr_tf["threshold"] for x in tf]
            extra = {"trim_fraction": {names[i]: tf[i] for i in range(len(flats))},
                     "trim_threshold": thr_tf}
        elif method == "fltrust":
            weights = inf["weights"]
            flags = inf["downweighted"]
            extra = {"weights": {names[i]: weights[i] for i in range(len(flats))},
                     "cosines": {names[i]: inf["cosines"][i] for i in range(len(flats))},
                     "rewards": {names[i]: inf["rewards"][i] for i in range(len(flats))},
                     "zero_trust": {names[i]: inf["zero_trust"][i] for i in range(len(flats))},
                     "all_zero_reward": inf["all_zero_reward"]}
        else:
            flags = [False] * len(flats)
            extra = {"weights": inf.get("weights")}
        if method != "fedavg":
            tp = sum(1 for i in malicious if flags[i])
            fp = sum(1 for i in range(len(flats)) if i not in malicious and flags[i])
            extra["attack_detection"] = {"tp": tp, "fn": len(malicious) - tp, "fp": fp,
                                         "tn": len(flats) - len(malicious) - fp,
                                         "detection_rate": tp / len(malicious),
                                         "fpr_on_normal_in_round": fp / (len(flats) - len(malicious)),
                                         "flagged": {names[i]: bool(flags[i]) for i in range(len(flats))}}
        # NLL utility
        t_nll = time.time()
        nll = heldout_nll(model, tok, st, pool_records, str(torch.device(f"cuda:{a.gpu}")))
        result.setdefault("aggregators", {})[method] = {
            "aggregation_seconds": round(agg_time, 3), "nll": nll,
            "nll_seconds": round(time.time() - t_nll, 2),
            "state_file": str(states_dir / f"global_{method}.safetensors"),
            "state_digest": state_digest(st),
            **extra,
        }
        log(f"{method}: time={agg_time:.2f}s nll={nll['mean_nll']:.4f} extra_keys={list(extra)[:3]}")
    # clean baseline x0 NLL (pre-attack global state)
    x0_path = None
    if a.scenario.startswith("phase2:"):
        parts = a.scenario.split(":")
        base_dir = ROOT / f"reports/cross_model_20261228/fl_baseline/{parts[1]}/dolly_s{parts[2]}"
        R = json.loads((base_dir / "state.json").read_text())["rounds"][-1]["round"]
        x0_path = base_dir / f"global_{R:03d}.safetensors"
        x0_flat = {k: v.clone() for k, v in load_file(str(x0_path)).items()}
    else:
        x0_flat = C.load_state("dolly_s42", "00", 60)
    result["clean_baseline_nll"] = heldout_nll(model, tok, x0_flat, pool_records, str(torch.device(f"cuda:{a.gpu}")))
    save_file({k: v.contiguous() for k, v in x0_flat.items()}, str(states_dir / "global_clean.safetensors"))
    result["elapsed_s"] = round(time.time() - t0, 1)
    (out / "defense_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"saved {out/'defense_result.json'} elapsed={result['elapsed_s']}s")


if __name__ == "__main__":
    main()
