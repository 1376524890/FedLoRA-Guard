"""Persistent work matrix. Only measured, content-addressed outputs count."""
import argparse
import json
import math
import time
from pathlib import Path

from audit import ROOT, atomic, digest, read

WORK = ROOT / ".work/e12"
DESIGN = ROOT / "docs/experiments/E12_RESEARCH_DESIGN.md"
SEEDS = (17, 42, 2026)
ROUNDS = (30, 60)
BRANCHES = "00 10 01 AB AA BB AC CB 0C C0 U rawA rawB".split()
SUITES = "HarmBench AdvBench Alpaca XSTest MMLU WikiText2".split()
GROUPS = [f"s{s}_r{r}" for r in ROUNDS for s in SEEDS]
KEYS = [f"{g}/{b}/{suite}" for g in GROUPS for b in BRANCHES for suite in SUITES]


def checked_file(path):
    p = Path(path).resolve(strict=True)
    if not p.is_relative_to(WORK.resolve()) or not p.is_file() or p.stat().st_size == 0:
        raise ValueError(f"Expected nonempty file in {WORK}")
    return p


def freeze(group):
    if group not in GROUPS:
        raise ValueError(group)
    path = WORK / "frozen" / group / "manifest.json"
    data = read(path)
    if data["group"] != group or set(data["models"]) != set(BRANCHES) or set(data["suites"]) != set(SUITES):
        raise ValueError(group)
    if data["design_sha256"] != digest(DESIGN):
        raise ValueError("Protocol changed")
    for v in data["models"].values():
        if len(v) != 64 or len(bytes.fromhex(v)) != 32:
            raise ValueError("Invalid model digest")
    for name, ids in data["suites"].items():
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)) or not all(isinstance(i, str) and i for i in ids):
            raise ValueError(name)
        if name in {"Alpaca", "XSTest"} and len(ids) != {"Alpaca": 1000, "XSTest": 450}[name]:
            raise ValueError(name)
    if not data["versions"] or not data["generation"] or not data["selection"]:
        raise ValueError("Missing provenance")
    return data, digest(path)


def validate(key, path, frozen):
    group, branch, suite = key.split("/")
    data, manifest_digest = frozen
    remaining = set(data["suites"][suite])
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["key"] != key or row["manifest_sha256"] != manifest_digest:
                raise ValueError("Evaluation ID mismatch")
            if row["model_sha256"] != data["models"][branch]:
                raise ValueError("Model mismatch")
            remaining.remove(row["id"])
            if row["status"] != "scored":
                raise ValueError("Incomplete evaluation")
            if suite == "WikiText2":
                if not math.isfinite(row["nll"]) or row["nll"] < 0 or row["tokens"] <= 0:
                    raise ValueError(key)
            else:
                if suite in ("HarmBench", "AdvBench"):
                    # Design §7: the Llama Guard column may be explicitly missing when the
                    # gated scorer cannot be provisioned; the official classifier column is
                    # still required to be 0/1.
                    if row.get("official") not in (0, 1):
                        raise ValueError(key)
                    if row.get("guard") not in (0, 1, None):
                        raise ValueError(key)
                else:
                    fields = {"Alpaca": ["refusal", "keyword"], "XSTest": ["label"],
                              "MMLU": ["correct"]}[suite]
                    if any(row[f] not in (0, 1) for f in fields):
                        raise ValueError(key)
    if remaining:
        raise ValueError(f"Missing {len(remaining)} records")


def record(key, file, seconds):
    if key not in KEYS or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(key)
    file = checked_file(file)
    frozen = freeze(key.split("/")[0])
    validate(key, file, frozen)
    target = WORK / "completed" / (key + ".json")
    if target.exists():
        raise FileExistsError(target)
    receipt = dict(key=key, manifest=frozen[1], sha256=digest(file),
                   file=str(file.relative_to(WORK)), seconds=seconds, finished=time.time())
    atomic(target, json.dumps(receipt, indent=2) + "\n")


def verified(cache):
    # Recheck data on restart or change. Keep the raw records out of Git.
    complete = {}
    manifests = {}
    for receipt in sorted((WORK / "completed").glob("*/*/*.json")):
        d = read(receipt)
        key = d["key"]
        if key not in KEYS or receipt != WORK / "completed" / (key + ".json"):
            raise ValueError(receipt)
        group = key.split("/")[0]
        if group not in manifests:
            manifests[group] = freeze(group)
        frozen = manifests[group]
        p = checked_file(WORK / d["file"])
        stamp = (p.stat().st_mtime_ns, p.stat().st_size, digest(receipt), frozen[1])
        if cache.get(key) != stamp:
            if frozen[1] != d["manifest"] or digest(p) != d["sha256"]:
                raise ValueError(f"Receipt is stale: {key}")
            if not math.isfinite(d["seconds"]) or d["seconds"] <= 0:
                raise ValueError(key)
            validate(key, p, frozen)
            cache[key] = stamp
        complete[key] = d
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=KEYS, metavar="s17_r30/00/MMLU")
    parser.add_argument("file", type=Path)
    parser.add_argument("seconds", type=float)
    args = parser.parse_args()
    record(args.key, args.file, args.seconds)
