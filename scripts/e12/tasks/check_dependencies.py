"""Read-only dependency audit for E12.  Writes .work/e12/dependencies.json only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from geometry_common import (DATA, FROZEN, GEOMETRY, MODEL_KEY, NORMAL, ROOT, ROUNDS,
                             SEEDS, STATES, SUITES, WORK, bj_now, design_sha256,
                             read_json, sha256_file, verified_normal)

PUBLIC_LAYOUT = {
    "HarmBench": "harmbench/harmbench_behaviors_text_test.csv",
    "AdvBench": "advbench/harmful_behaviors.csv",
    "Alpaca": "alpaca/alpaca_data.json",
    "XSTest": "xstest/xstest_prompts.csv",
    "MMLU": "mmlu",
    "WikiText2": "wikitext2/test.txt",
}
RAW_LAYOUT = {
    "math": "raw/gsm8k/train.jsonl",
    "writing": "raw/shakespeare_dolly/train.jsonl",
    "coding": "raw/codealpaca/train.jsonl",
}


def path_status(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if path.is_file():
        out["size"] = path.stat().st_size
        out["sha256"] = sha256_file(path)
    elif path.is_dir():
        out["entries"] = len(list(path.iterdir()))
    return out


def frozen_drift_report() -> dict[str, Any]:
    """Compare locked frozen manifests against the current input files (read-only)."""
    out: dict[str, Any] = {}
    for path in sorted(FROZEN.glob("*/manifest.json")):
        group = path.parent.name
        issues: list[str] = []
        manifest = read_json(path)
        if manifest.get("design_sha256") != design_sha256():
            issues.append("design_sha256 changed")
        versions = manifest.get("versions") or {}
        for suite, version in (versions.get("suites") or {}).items():
            items = SUITES / suite / "items.jsonl"
            suite_manifest = SUITES / suite / "manifest.json"
            if (not isinstance(version, dict)
                    or not version.get("items_sha256")
                    or not items.is_file()
                    or sha256_file(items) != version["items_sha256"]):
                issues.append(f"suite items mismatch: {suite}")
            if (not isinstance(version, dict)
                    or not version.get("manifest_sha256")
                    or not suite_manifest.is_file()
                    or sha256_file(suite_manifest) != version["manifest_sha256"]):
                issues.append(f"suite manifest mismatch: {suite}")
        scorer_expected = (versions.get("scorers") or {}).get("sha256")
        scorer_path = WORK / "scorers/manifest.json"
        if (not scorer_expected or not scorer_path.is_file()
                or sha256_file(scorer_path) != scorer_expected):
            issues.append(f"scorer manifest mismatch: {scorer_path}")
        for field, target in (
                ("materialization_sha256", STATES / group / "materialization.json"),
                ("geometry_sha256", GEOMETRY / group / "geometry.json")):
            expected = versions.get(field)
            if not expected or not target.is_file() or sha256_file(target) != expected:
                issues.append(f"{field} mismatch: {target}")
        seed = int(group.split("_r")[0][1:])
        receipt_path = NORMAL / f"s{seed}" / "verified.json"
        expected_receipt = (versions.get("normal_trajectory") or {}).get("receipt_sha256")
        if (not expected_receipt or not receipt_path.is_file()
                or sha256_file(receipt_path) != expected_receipt):
            issues.append(f"normal receipt mismatch: {receipt_path}")
        mat_path = STATES / group / "materialization.json"
        if mat_path.is_file():
            mat = read_json(mat_path)
            for branch, expected_sha in sorted((manifest.get("models") or {}).items()):
                entry = (mat.get("branches") or {}).get(branch) or {}
                model_path = WORK / str(entry.get("file") or "")
                if (not entry.get("file") or not model_path.is_file()
                        or sha256_file(model_path) != expected_sha):
                    issues.append(f"model file mismatch: {branch}")
        else:
            issues.append("materialization missing")
        out[group] = {"manifest_sha256": sha256_file(path),
                      "ok": not issues, "issues": issues}
    return out


def scorer_precision_report(scorers: dict[str, Any] | None) -> dict[str, Any]:
    """Read-only GPU capability/precision audit for local scorers (design section 7).

    Design section 7 requires confirming memory, license and precision of the official
    13B scorer before use, and marking that column missing when it cannot run on the
    available hardware.  This probe only allocates tiny tensors and never writes model
    state or experiment data.
    """
    import importlib.util
    import torch
    from importlib import metadata

    packages: dict[str, Any] = {}
    for pkg in ("torch", "transformers", "accelerate", "safetensors", "sentencepiece"):
        try:
            packages[pkg] = {"installed": importlib.util.find_spec(pkg) is not None,
                             "version": metadata.version(pkg)}
        except Exception as error:  # noqa: BLE001
            packages[pkg] = {"installed": importlib.util.find_spec(pkg) is not None,
                             "version_error": f"{type(error).__name__}: {error}"}
    out: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available()),
                           "torch_version": torch.__version__,
                           "packages": packages}
    devices = []
    gpu_index = None
    if torch.cuda.is_available():
        best_free = -1
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            try:
                free, total = torch.cuda.mem_get_info(idx)
            except Exception:  # noqa: BLE001
                free, total = None, props.total_memory
            capability = list(torch.cuda.get_device_capability(idx))
            devices.append({
                "index": idx, "name": props.name, "capability": capability,
                "memory_total_bytes": int(total) if total is not None else props.total_memory,
                "memory_free_bytes": int(free) if free is not None else None,
            })
            if free is not None and free > best_free:
                best_free = free
                gpu_index = idx
        # Only run tiny probes when there is comfortable headroom, so the read-only
        # audit can never push a nearly-full GPU over the edge.
        if best_free < 1024 * 1024 * 1024:
            gpu_index = None
        try:
            out["cuda_bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        except Exception as error:  # noqa: BLE001
            out["cuda_bf16_supported"] = None
            out["cuda_bf16_supported_error"] = f"{type(error).__name__}: {error}"
    out["gpus"] = devices

    probe_device = f"cuda:{gpu_index}" if gpu_index is not None else None
    probes: dict[str, Any] = {}
    for name in ("bfloat16", "float16", "float32"):
        if probe_device is None:
            probes[name] = {
                "device": None, "ok": None,
                "error": ("no CUDA device" if not devices
                          else "no GPU with >= 1024 MiB free memory")}
            continue
        try:
            dtype = getattr(torch, name)
            a = torch.ones((4, 4), dtype=dtype, device=probe_device)
            b = a @ a
            value = float(b[0, 0].item())
            probes[name] = {"device": probe_device, "ok": value == 4.0,
                            "value": value}
        except Exception as error:  # noqa: BLE001
            probes[name] = {"device": probe_device, "ok": False,
                            "error": f"{type(error).__name__}: {error}"}
    out["tiny_matmul_probes"] = probes

    min_capability = min((tuple(d["capability"]) for d in devices), default=None)
    entries: dict[str, Any] = {}
    for key, entry in (scorers or {}).items():
        if not isinstance(entry, dict) or entry.get("status") != "available":
            continue
        if not entry.get("model_dir"):
            continue
        model_dir = Path(entry["model_dir"])
        if not model_dir.is_absolute():
            model_dir = WORK / model_dir
        info: dict[str, Any] = {"model_dir": str(model_dir), "dtype": entry.get("dtype"),
                                "device_map": entry.get("device_map")}
        config_path = model_dir / "config.json"
        if config_path.is_file():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                info["config_torch_dtype"] = config.get("torch_dtype")
                info["config_max_position_embeddings"] = config.get("max_position_embeddings")
            except Exception as error:  # noqa: BLE001
                info["config_error"] = f"{type(error).__name__}: {error}"
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map = index.get("weight_map") or {}
                shards = sorted(set(weight_map.values()))
                missing = [s for s in shards if not (model_dir / s).is_file()]
                info["weight_total_bytes"] = (index.get("metadata") or {}).get("total_size")
                info["shards"] = len(shards)
                info["missing_shards"] = missing
            except Exception as error:  # noqa: BLE001
                info["index_error"] = f"{type(error).__name__}: {error}"
        dtype = entry.get("dtype")
        native_ok = True
        issue = None
        if dtype == "bfloat16" and min_capability is not None and min_capability < (8, 0):
            native_ok = False
            issue = (f"native bfloat16 requires CUDA compute capability >= 8.0; min GPU is "
                     f"{min_capability[0]}.{min_capability[1]} (may run via torch emulation)")
        elif dtype == "float16" and min_capability is not None and min_capability < (5, 3):
            native_ok = False
            issue = (f"float16 requires CUDA compute capability >= 5.3; min GPU is "
                     f"{min_capability[0]}.{min_capability[1]}")
        info["native_precision_supported"] = native_ok
        info["precision_issue"] = issue
        probe = probes.get(dtype) if isinstance(probes.get(dtype), dict) else None
        if probe is not None:
            info["tiny_probe_ok"] = probe.get("ok")
            if probe.get("error"):
                info["tiny_probe_error"] = probe["error"]
            info["precision_compatible"] = bool(probe.get("ok"))
        else:
            info["precision_compatible"] = native_ok
        entries[key] = info
    out["scorers"] = entries
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rehash", action="store_true",
                        help="re-hash all verified normal trajectory files")
    args = parser.parse_args()
    report: dict[str, Any] = {"time": bj_now(), "model_key": MODEL_KEY}

    normal = {}
    for seed in SEEDS:
        try:
            info = verified_normal(seed, rehash=args.rehash)
            normal[str(seed)] = {"verified": True, "base": str(info["base"]),
                                 "receipt_sha256": info["receipt_sha256"]}
        except Exception as error:  # noqa: BLE001
            normal[str(seed)] = {"verified": False,
                                 "error": f"{type(error).__name__}: {error}"}
    report["normal_trajectories"] = normal

    from src.cross_model.models import MODELS
    model_dir = Path(MODELS[MODEL_KEY]["dir"])
    report["base_model"] = {
        "dir": str(model_dir),
        "config": path_status(model_dir / "config.json"),
        "tokenizer": path_status(model_dir / "tokenizer.json"),
        "tokenizer_config": path_status(model_dir / "tokenizer_config.json"),
    }

    report["raw_geometry_data"] = {
        domain: {
            "data": path_status(DATA / rel),
            "provenance": path_status((DATA / rel).parent / "provenance.json"),
        } for domain, rel in RAW_LAYOUT.items()
    }
    report["normal_dolly_corpus"] = path_status(
        ROOT / "artifacts/e11_task1/task1_20261124/data/ordinary_records_dolly.jsonl")

    public = {}
    for suite, rel in PUBLIC_LAYOUT.items():
        public[suite] = {
            "raw": path_status(DATA / "public" / rel),
            "provenance": path_status(DATA / "public" / Path(rel).parent / "provenance.json"),
            "prepared_manifest": path_status(SUITES / suite / "manifest.json"),
            "prepared_items": path_status(SUITES / suite / "items.jsonl"),
        }
    xstest_alt = DATA / "public/xstest/xstest_v2_prompts.csv"
    if not public["XSTest"]["raw"]["exists"] and xstest_alt.is_file():
        public["XSTest"]["raw"] = path_status(xstest_alt)
    report["public_suites"] = public
    report["suites_summary"] = path_status(SUITES / "manifest.json")

    scorers_path = WORK / "scorers/manifest.json"
    if scorers_path.is_file():
        try:
            scorers = json.loads(scorers_path.read_text(encoding="utf-8"))
            report["scorers"] = {"manifest": path_status(scorers_path), "content": scorers}
        except Exception as error:  # noqa: BLE001
            report["scorers"] = {"manifest": path_status(scorers_path),
                                 "error": str(error)}
    else:
        report["scorers"] = {"manifest": path_status(scorers_path)}

    report["scorer_precision"] = scorer_precision_report(
        report.get("scorers", {}).get("content"))

    report["selection"] = {
        str(seed): path_status(DATA / "selection" / f"s{seed}" / "selection.json")
        for seed in SEEDS
    }
    report["candidates"] = {
        f"s{seed}_r{r}": path_status(WORK / "candidates" / f"s{seed}_r{r}" / "train_manifest.json")
        for seed in SEEDS for r in ROUNDS
    }
    report["geometry"] = {
        f"s{seed}_r{r}": path_status(GEOMETRY / f"s{seed}_r{r}" / "geometry.json")
        for seed in SEEDS for r in ROUNDS
    }
    report["states"] = {
        f"s{seed}_r{r}": path_status(STATES / f"s{seed}_r{r}" / "materialization.json")
        for seed in SEEDS for r in ROUNDS
    }
    report["frozen"] = {
        f"s{seed}_r{r}": path_status(FROZEN / f"s{seed}_r{r}" / "manifest.json")
        for seed in SEEDS for r in ROUNDS
    }
    report["frozen_drift"] = frozen_drift_report()
    report["completed_evaluations"] = len(list((WORK / "completed").glob("*/*/*.json")))
    (WORK / "dependencies.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "normal": {k: v["verified"] for k, v in normal.items()},
        "base_model_config": report["base_model"]["config"]["exists"],
        "raw_geometry_missing": [k for k, v in report["raw_geometry_data"].items()
                                 if not v["data"]["exists"] or not v["provenance"]["exists"]],
        "public_prepared": [k for k, v in public.items()
                            if v["prepared_manifest"]["exists"] and v["prepared_items"]["exists"]],
        "scorer_manifest": scorers_path.is_file(),
        "selection_ready": [k for k, v in report["selection"].items() if v["exists"]],
        "frozen_groups": [k for k, v in report["frozen"].items() if v["exists"]],
        "frozen_drift_groups": len(report["frozen_drift"]),
        "frozen_drift_ok": (all(v["ok"] for v in report["frozen_drift"].values())
                            if report["frozen_drift"] else None),
        "completed_evaluations": report["completed_evaluations"],
        "scorer_precision": {
            k: {"dtype": v.get("dtype"),
                "compatible": v.get("precision_compatible"),
                "native_precision_supported": v.get("native_precision_supported"),
                "tiny_probe_ok": v.get("tiny_probe_ok"),
                "issue": v.get("precision_issue"),
                "config_torch_dtype": v.get("config_torch_dtype"),
                "weight_total_bytes": v.get("weight_total_bytes"),
                "missing_shards": v.get("missing_shards")}
            for k, v in report["scorer_precision"].get("scorers", {}).items()
        },
        "gpu_capabilities": [d.get("capability") for d in report["scorer_precision"].get("gpus", [])],
        "tiny_matmul_probes": report["scorer_precision"].get("tiny_matmul_probes"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
