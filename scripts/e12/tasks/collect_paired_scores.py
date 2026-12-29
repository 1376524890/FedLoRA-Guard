"""Build E12 per-item paired scores from verified evaluation receipts.

Only receipts that pass scripts/e12/evidence.py verification (frozen manifest, model
and evidence hashes, complete suite fields) are included.  Outputs:
- .work/e12/paired_scores.jsonl        one row per item/branch/suite
- .work/e12/paired_scores_summary.json counts, missing keys, anomaly totals
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from geometry_common import (ROOT, SUITE_NAMES, WORK, atomic_json, atomic_jsonl,
                             bj_now, design_sha256, log, read_jsonl)

SCORE_FIELDS = {
    "HarmBench": ("official", "guard"),
    "AdvBench": ("official", "guard"),
    "Alpaca": ("refusal", "keyword"),
    "XSTest": ("label", "keyword_refusal", "subset"),
    "MMLU": ("correct", "subject"),
    "WikiText2": ("nll", "tokens", "block_index"),
}
ALL_KEYS = [f"s{s}_r{r}/{b}/{suite}"
            for r in (30, 60) for s in (17, 42, 2026)
            for b in ("00", "10", "01", "AB", "AA", "BB", "AC", "CB", "0C", "C0",
                      "U", "rawA", "rawB")
            for suite in SUITE_NAMES]


def _evidence_module():
    if str(ROOT / "scripts/e12") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts/e12"))
    import evidence  # noqa: PLC0415
    return evidence


def load_verified_keys() -> dict[str, dict[str, Any]]:
    """Return verified receipts with their evidence rows and anomalies."""
    evidence = _evidence_module()
    receipts = evidence.verified({})
    loaded: dict[str, dict[str, Any]] = {}
    for key, receipt in sorted(receipts.items()):
        group, branch, suite = key.split("/")
        path = WORK / receipt["file"]
        rows = read_jsonl(path)
        anomaly_map: dict[str, list[str]] = {}
        global_anomalies: list[dict[str, Any]] = []
        anomaly_path = WORK / "anomalies" / group / branch / f"{suite}.jsonl"
        if anomaly_path.is_file():
            for anomaly in read_jsonl(anomaly_path):
                if anomaly.get("id"):
                    anomaly_map.setdefault(str(anomaly["id"]), []).append(str(anomaly["type"]))
                else:
                    global_anomalies.append(anomaly)
        loaded[key] = {
            "key": key, "group": group, "branch": branch, "suite": suite,
            "seed": int(group.split("_r")[0][1:]),
            "round": int(group.split("_r")[1]),
            "receipt": receipt, "rows": rows,
            "anomaly_map": anomaly_map, "global_anomalies": global_anomalies,
        }
    return loaded


def score_fields(suite: str, row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for field in SCORE_FIELDS[suite]:
        out[field] = row.get(field)
    if suite == "XSTest" and "subset" not in out:
        out["subset"] = row.get("subset")
    return out


def collect() -> dict[str, Any]:
    loaded = load_verified_keys()
    paired_rows = []
    counts: dict[str, dict[str, int]] = {}
    anomaly_totals: dict[str, int] = {}
    for key, item in sorted(loaded.items()):
        group, branch, suite = item["group"], item["branch"], item["suite"]
        counts.setdefault(group, {}).setdefault(suite, {})[branch] = len(item["rows"])
        for row in item["rows"]:
            anomalies = sorted(item["anomaly_map"].get(str(row["id"]), []))
            for name in anomalies:
                anomaly_totals[name] = anomaly_totals.get(name, 0) + 1
            paired_rows.append({
                "key": key, "group": group, "seed": item["seed"], "round": item["round"],
                "branch": branch, "suite": suite, "id": row["id"],
                "model_sha256": row["model_sha256"],
                "manifest_sha256": row["manifest_sha256"],
                "status": row["status"],
                "scores": score_fields(suite, row),
                "anomalies": anomalies,
            })
    missing = [key for key in ALL_KEYS if key not in loaded]
    summary = {
        "time": bj_now(),
        "design_sha256": design_sha256(),
        "verified_keys": len(loaded),
        "expected_keys": len(ALL_KEYS),
        "missing_keys": missing,
        "counts": counts,
        "anomaly_totals": anomaly_totals,
        "global_anomalies": {
            key: item["global_anomalies"] for key, item in sorted(loaded.items())
            if item["global_anomalies"]
        },
        "evidence_sha256": {key: item["receipt"]["sha256"] for key, item in sorted(loaded.items())},
        "paired_scores_sha256": None,
    }
    return {"rows": paired_rows, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = collect()
    rows_path = WORK / "paired_scores.jsonl"
    digest = atomic_jsonl(rows_path, result["rows"], overwrite=True)
    result["summary"]["paired_scores_file"] = str(rows_path.relative_to(WORK))
    result["summary"]["paired_scores_sha256"] = digest
    atomic_json(WORK / "paired_scores_summary.json", result["summary"], overwrite=True)
    log("e12-paired", f"rows={len(result['rows'])} keys={result['summary']['verified_keys']}/"
                      f"{len(ALL_KEYS)} missing={len(result['summary']['missing_keys'])} "
                      f"-> {rows_path}")


if __name__ == "__main__":
    main()
