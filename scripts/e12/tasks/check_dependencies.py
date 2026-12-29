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
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
