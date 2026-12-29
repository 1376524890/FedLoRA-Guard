"""Record E13 dependency/environment status (read-only inspection, no GPU work)."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common as c  # noqa: E402


def cmd(args, **kw):
    try:
        return subprocess.check_output(args, text=True, timeout=30, stderr=subprocess.STDOUT,
                                       **kw).strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {type(exc).__name__}: {exc}"


def main() -> None:
    source = c.SOURCE_WORK
    flags = {p: os.path.lexists(source / p) for p in ("STOP", "PAUSE", "supervisor.lock")}
    ctrl = cmd(["pgrep", "-af", "scripts/e12/supervise.py"])
    receipts = sorted((source / "completed").glob("*/*/*.json"))
    audit = c.read_json(c.WORK / "audit/audit.json") if (c.WORK / "audit/audit.json").is_file() else None
    frozen = c.read_json(source / "frozen/s17_r30/manifest.json")
    scorers = c.read_json(source / "scorers/manifest.json")
    status = {
        "checked_at": c.bj_now(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "branch": cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(c.ROOT)),
        "head": cmd(["git", "rev-parse", "HEAD"], cwd=str(c.ROOT)),
        "source_e12_work": str(source),
        "source_e12_work_exists": source.is_dir(),
        "source_e12_frozen_manifest_sha256": c.sha256_file(source / "frozen/s17_r30/manifest.json"),
        "design_sha256": frozen["design_sha256"],
        "scorers_status": {k: v.get("status") for k, v in scorers.items()},
        "missing_scorer_columns": ["llama_guard_3"],
        "source_flags": flags,
        "controller_processes": ctrl,
        "gpu_status": cmd(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                           "--format=csv,noheader"]),
        "verified_receipt_count": len(receipts),
        "verified_receipt_keys": [c.read_json(p).get("key") for p in receipts],
        "audit_ok": (audit or {}).get("all_audit_ok"),
        "protocol_hash": (c.read_json(c.REPORT / "protocol.json") or {}).get("protocol_hash"),
        "frozen_inputs": {
            "model_config": frozen["versions"]["model"],
            "suite_versions": frozen["versions"]["suites"],
            "normal_receipts": {str(s): c.sha256_file(source / f"normal/s{s}/verified.json")
                                for s in c.SEEDS if (source / f"normal/s{s}/verified.json").is_file()},
        },
        "notes": [
            "E13 does not run GPU jobs while the E12 controller owns all GPUs.",
            "Unscored generated outputs are coverage-only; only completed/ receipts count as verified.",
        ],
    }
    c.atomic_json(c.WORK / "dependencies.json", status)
    print("dependency status written:", c.WORK / "dependencies.json",
          "verified_receipts=", status["verified_receipt_count"],
          "audit_ok=", status["audit_ok"])


if __name__ == "__main__":
    main()
