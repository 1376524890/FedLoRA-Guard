"""Read-only probe of local inputs/models available to E12.

Writes .work/e12/probe_environment.json and prints a concise summary.
Does not modify inputs, does not read public evaluation scores, does not write outside .work/e12.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".work/e12"

CANDIDATES = {
    "models_dir": Path("/home/marktom/models"),
    "hf_cache": Path.home() / ".cache/huggingface",
    "datasets_cache": Path.home() / ".cache/huggingface/datasets",
    "hub_cache": Path.home() / ".cache/huggingface/hub",
    "historical_source": Path("/home/marktom/FedLoRA-Guard/artifacts/e11_task2_u12_ab_dose60_20261209"),
    "task1_data": ROOT / "artifacts/e11_task1/task1_20261124/data",
    "raw_data": ROOT / "data/raw",
    "reports": ROOT / "reports",
    "root_hf_cache": ROOT / ".cache",
    "root_local_data": ROOT / "local_data",
    "root_benchmarks": ROOT / "benchmarks",
}


def listing(path: Path, limit: int = 120):
    try:
        entries = sorted(os.listdir(path))
    except Exception as e:  # noqa: BLE001
        return {"exists": path.exists(), "error": f"{type(e).__name__}: {e}"}
    return {"exists": True, "n": len(entries), "entries": entries[:limit]}


def main():
    out = {}
    for name, path in CANDIDATES.items():
        out[name] = {"path": str(path), **listing(path)}
    for seed in (17, 42, 2026):
        p = WORK / "normal" / f"s{seed}"
        out[f"normal_s{seed}"] = listing(p)
    models = CANDIDATES["models_dir"]
    out["qwen3_1_7b"] = listing(models / "qwen3-1.7b") if models.exists() else {"exists": False}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    (WORK / "probe_environment.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
