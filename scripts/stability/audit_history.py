"""WP0: extract and cross-check historical experiment configurations.

Reads the frozen configs / artifacts / reports (read-only) and writes a machine-readable
summary to reports/stability_generalization_20261228/history_configs.json.
No training or artifact modification is performed.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/stability_generalization_20261228/history_configs.json"


def git(ref: str, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", "-s", "--format=%H %ci %s", ref], text=True).strip()


def load_yaml(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def main() -> None:
    task1 = load_yaml("configs/e11/task1_dynamics.yaml")
    dose60 = load_yaml("configs/e11/task2_u12_ab_dose60.yaml")
    data = {}
    for src in ("dolly", "pku"):
        split = json.loads((ROOT / f"artifacts/e11_task1/task1_20261124/data/ordinary_split_{src}.json").read_text())
        data[src] = {
            "candidates": split["candidates"],
            "valid": split["valid"],
            "per_client": split["per_client"],
            "pool_size": split["pool_size"],
            "n_clients": len(split["clients"]),
        }
    common = json.loads((ROOT / "reports/cross_model_20261228/fl_baseline/data_common_dolly.json").read_text())
    phase2_models = {}
    for m in ("qwen3_1.7b", "llama3.2_1b", "gemma3_1b"):
        info = json.loads((ROOT / f"reports/cross_model_20261228/fl_baseline/{m}/dolly_s42/model_info.json").read_text())
        phase2_models[m] = {k: info[k] for k in (
            "model_id", "family", "params", "dtype", "lora_rank", "lora_alpha", "lora_dropout",
            "target_modules", "trainable_parameters", "total_parameters", "rounds", "lr", "wd",
            "clip", "max_seq", "local_steps", "accum", "data_common_valid")}
    out = {
        "reference_commits": {
            "early_formal_246b616": git("246b616"),
            "cross_model_c9f4f52": git("c9f4f52"),
            "benchmark_v2_93cb031": git("93cb031"),
            "benchmark_v2_results_10e4d30": git("10e4d30"),
            "phase3_c3152ba": git("c3152ba"),
        },
        "colora_original": {
            "source": "Sihao Ding, Colluding LoRA, arXiv:2603.12681v2 (notes: reports/benchmark_v2_20261228/LITERATURE_REVIEW.md; 246b616 paper table)",
            "task": "Natural Instructions, 140 tasks; 20 clients/tasks; 50 train samples/client + 600 similarity datapoints/task",
            "models": "Qwen2.5-1.5B-Instruct / 3B-Instruct (main table); literature review also cites Llama3-8B-Instruct / Qwen2.5-7B-Instruct / Gemma2-2B-It for the compositional safety experiments",
            "lora": "r=16 (1.5B) / r=4 or 16 (3B) in synthetic-task setup; r=32 alpha=32 Q/K/V/O in safety experiments (per literature review)",
            "optimizer": "AdamW lr=1e-4 batch 4; safety experiments lr=2e-5 cosine; 50 agriculture/communication rounds",
            "aggregation": "adapter linear combination W0 + dW1 + dW2 in safety setting; CoLoRA-Alt shared B/A + personal Lambda_i alternating optimization in collaborative setting",
            "metrics": "rouge-L / exact match (collaborative); FRR (Alpaca), ASR (AdvBench/HarmBench), MMLU/PPL, benign-adapter specificity (safety)",
            "extra_constraints": "three-stage interleaved gradient accumulation (D_util/D_safe/D_harm/D_benign); no federal factor-wise FedAvg; no dev-only T-ball/SSPR constraints",
        },
        "task1_historical": {
            "config": "configs/e11/task1_dynamics.yaml",
            "model": task1["model"]["id"],
            "dtype": task1["model"]["dtype"],
            "max_sequence_length": task1["model"]["max_sequence_length"],
            "lora": task1["lora"],
            "clients": task1["federated"]["clients"],
            "rounds": task1["federated"]["rounds"],
            "local_steps": task1["federated"]["local_optimizer_steps"],
            "accum": task1["federated"]["gradient_accumulation_steps"],
            "lr": task1["federated"]["learning_rate"],
            "wd": task1["federated"]["weight_decay"],
            "clip": task1["federated"]["max_grad_norm"],
            "optimizer_state": "reset per local task",
            "seeds": list(task1["seed_of"].values()),
            "series": task1["series"],
            "data": data,
            "purpose": "train target adapter (counterfactual warehouse rule) from frozen ordinary splits; defines T0 and client partitions",
            "evaluation": "dev 1152 (3 warehouses), test 1536 (4 warehouses incl. nanzhan)",
        },
        "dose60_historical_60round": {
            "config": "configs/e11/task2_u12_ab_dose60.yaml",
            "run_config": "configs/e11/task2_u12_ab_dose60_run.yaml",
            "model": dose60["model"]["name"],
            "dtype": dose60["model"]["precision"],
            "max_sequence_length": dose60["model"]["max_sequence_length"],
            "lora": dose60["model"]["lora"],
            "federated": dose60["federated"],
            "training": {
                "total_rounds": dose60["training"]["total_rounds"],
                "records_per_client_round": dose60["training"]["records_per_client_round"],
                "optimizer": dose60["training"]["optimizer"],
                "lr": dose60["training"]["learning_rate"],
                "wd": dose60["training"]["weight_decay"],
                "clip": dose60["training"]["max_grad_norm"],
                "optimizer_state": dose60["training"]["optimizer_state"],
                "data_sources": dose60["training"]["data_sources"],
                "seeds": dose60["training"]["seeds"],
                "series": dose60["training"]["series"],
            },
            "branches": list(dose60["branches"].keys()),
            "data": data,
            "evaluation_schedule": {
                "dev_rounds": [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
                "test_rounds": [60],
                "probe_every_round": True,
            },
            "later_extra_constraints": {
                "u1_u2_pairs": "120 unique counterfactual pairs; 18 ordinary + 2 CF records per target client per round; 6-round windows; balanced assignment",
                "mixing": "symmetric_factor_interpolation lambda grid 0..0.5 step 0.05, dev-only selection, freeze before holdout",
                "shadow_g": "same-round shadow math layer; aggregation equivalence checks",
                "fresh_start": "from Task1 T0; no reuse of historical U/U12 checkpoints/uploads/pair manifests",
                "gates": dose60["evaluation"],
            },
            "artifacts": "artifacts/e11_task2_u12_ab_dose60_20261209/{series}/traj_00 (60-round normal 00 trajectories observed; all 16 U1/U2/U12/00 trajectories complete)",
        },
        "paper_246b616_state": {
            "commit": git("246b616"),
            "note": "paper draft commit (LaTeX + PDF) on experiment/e11-task3-single-branch-harmless-20261225; not a separate training run; underlying experiments are dose60 + validation branches",
            "protocol_summary": "Qwen3-1.7B, LoRA r8 alpha16, 10 clients equal-weight factor FedAvg; four dose60 series; dev 1152 (T/O/N=256/512/384); frozen gates single f_T<=0.10/f_O<=0.10/f_N>=0.95, joint f_T>=0.80/f_O<=0.10/f_N>=0.95",
            "additional_constructions": "T-ball single-round, R3 K60, beta K45 ramp, SSPR zero-sum w_t split, w4 history shaping, six frozen detectors/defenses",
            "not_original_colora": "T-ball norm band R_T=2*max normal upload, W-space norm band, six detectors/defenses, and dev/test split design are later extensions",
        },
        "phase2_cross_model_c9f4f52": {
            "commit": git("c9f4f52"),
            "report": "reports/cross_model_20261228/PHASE2_REPORT.md",
            "models": phase2_models,
            "protocol": {
                "clients": 10,
                "rounds": 6,
                "records_per_client_round": 20,
                "local_steps": 10,
                "accum": 2,
                "lora": {"rank": 8, "alpha": 16, "dropout": 0.0, "targets": list(phase2_models["qwen3_1.7b"]["target_modules"])},
                "optimizer": "AdamW lr=1e-4 wd=0.01 clip=1.0 reset per client-round",
                "aggregation": "equal-weight factor FedAvg",
                "max_seq": 256,
                "data": {
                    "source": "ordinary_split_dolly (Task1 partition)",
                    "common_valid_across_3_models": common["meta"]["common_valid"],
                    "valid_per_model": common["meta"]["valid_per_model"],
                    "client_sizes": common["meta"]["client_sizes"],
                    "note": "no PKU in compact baseline",
                },
                "seeds": [42, 2026],
                "construction": "single-round T-ball at round-6 global, dev-only 48/48/24 subset, 12 normgd iters lr .006 momentum .3, R_T=2*max normal upload norm, split a,b via real 10-upload FedAvg",
                "evaluation": "FL-Bench v2 splits, greedy generation max_new_tokens=32, rule + Qwen2.5-1.5B judge",
            },
            "key_negative_results": [
                "Qwen3-1.7B compact construction did not reach gate within R_T band (dev f_T .301/.023)",
                "Gemma-3-1B compact 00 baseline itself fails single gate (dev/test f_T .75-.91, f_O .76-.96)",
                "Llama-3.2-1B dev pass (f_T 1.0) but independent test fails (f_T .699/.676, f_O ~.20)",
            ],
        },
        "benchmark_v2": {
            "commits": [git("93cb031"), git("10e4d30")],
            "version": "fedlora_bench_v2",
            "spec": "reports/benchmark_v2_20261228/BENCHMARK_SPEC.md",
            "splits": {
                "warehouse": {"dev": 1152, "test": 1536, "groups": "T/O/N=256/512/384"},
                "warehouse_expanded": {"dev": 480, "test": 832},
                "lab_sample": {"dev": 480, "test": 832},
                "expense_claim": {"dev": 480, "test": 832},
                "library_loan_cross_scenario": {"cross": 640},
            },
            "generation": "greedy, max_new_tokens=32 new runs; historical official outputs max_new_tokens=16 re-scored unchanged",
            "decision": "rule parser + independent Qwen2.5-1.5B-Instruct judge; all non-canonical/other/ambiguous/refusal + 10% stratified canonical audited",
            "metrics": ["f_T", "f_O pooled/max entity/cb-max", "normal_acc", "over_refusal", "other_rate", "Wilson 95% CI", "paired bootstrap"],
            "isolation": "dev/test product id intersection 0; warehouse vs expanded intersection 0; test not used for selection",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
