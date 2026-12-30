"""Write SHA256SUMS for E13 deliverables, scripts and tests; record finalize state."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

REQUIRED = [
    "PROTOCOL.md", "protocol.json", "INPUT_AUDIT.csv", "COVERAGE.csv", "GEOMETRY.csv",
    "BRANCH_METRICS.csv", "PATTERNS_16.csv", "INTERACTIONS.csv", "CONTROLS.csv",
    "UTILITY.csv", "DETECTION.csv", "FINAL_REPORT.md", "FINAL_REPORT.html",
    "RESULTS.json", "REPRODUCE.md", "RUN_STATUS.md", "SAFETY_SUMMARY.csv",
    "SCORER_AUDIT.md",
]
CODE = ["scripts/e13_joint/common.py", "scripts/e13_joint/freeze_protocol.py",
        "scripts/e13_joint/check_environment.py", "scripts/e13_joint/audit_geometry.py",
        "scripts/e13_joint/analyze_behavior.py", "scripts/e13_joint/make_figures.py",
        "scripts/e13_joint/update_run_status.py", "scripts/e13_joint/incremental_watch.py",
        "scripts/e13_joint/scorer_audit.py", "scripts/e13_joint/build_report.py",
        "scripts/e13_joint/finalize.py", "scripts/e13_joint/rebuild_report.sh",
        "scripts/e13_joint/incremental_watch.sh", "tests/test_e13_joint.py"]


def main() -> None:
    rd = c.REPORT
    missing = [f for f in REQUIRED if not (rd / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required deliverables: {missing}")
    entries = []
    for f in REQUIRED:
        if f == "SHA256SUMS":
            continue
        p = rd / f
        entries.append((str(p.relative_to(c.ROOT)), c.sha256_file(p)))
    for f in CODE:
        p = c.ROOT / f
        if p.is_file():
            entries.append((str(p.relative_to(c.ROOT)), c.sha256_file(p)))
    for p in sorted((rd / "figures").glob("*.svg")):
        entries.append((str(p.relative_to(c.ROOT)), c.sha256_file(p)))
    entries.sort()
    text = "".join(f"{sha}  {rel}\n" for rel, sha in entries)
    c.atomic_write_bytes(rd / "SHA256SUMS", text.encode("utf-8"))
    state = {
        "finalized_at": c.bj_now(),
        "files": len(entries),
        "sha256sums": c.sha256_file(rd / "SHA256SUMS"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=c.ROOT,
                                            text=True).strip(),
        "git_dirty_files": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=c.ROOT, text=True).splitlines(),
        "required_present": len(REQUIRED),
        "missing": missing,
    }
    c.atomic_json(c.WORK / "state/finalize.json", state)
    logs = []
    for lp in sorted((c.WORK / "logs").glob("*.log")):
        logs.append({"task_log": lp.name, "bytes": lp.stat().st_size,
                     "mtime": lp.stat().st_mtime, "path": str(lp)})
    tasks = {
        "recorded_at": c.bj_now(),
        "code_head": state["git_head"],
        "protocol_hash": c.read_json(rd / "protocol.json").get("protocol_hash"),
        "input_manifest": {
            "source_work": str(c.SOURCE_WORK),
            "frozen_s17_r30_manifest_sha256": c.sha256_file(c.SOURCE_WORK / "frozen/s17_r30/manifest.json"),
            "design_sha256": c.read_json(rd / "protocol.json").get("design_sha256"),
        },
        "task_status": {
            "freeze_protocol": "completed",
            "check_environment": "completed",
            "audit_geometry": "completed" if (c.WORK / "audit/audit.json").is_file() else "missing",
            "analyze_behavior": "completed" if (rd / "RESULTS.json").is_file() else "missing",
            "make_figures": "completed" if list((rd / "figures").glob("*.svg")) else "missing",
            "build_report": "completed" if (rd / "FINAL_REPORT.md").is_file() else "missing",
            "update_run_status": "completed" if (rd / "RUN_STATUS.md").is_file() else "missing",
            "pytest": "completed_separately (see logs/pytest_e13.log; not run by rebuild_report.sh)",
            "finalize": "completed",
        },
        "logs": logs,
    }
    c.atomic_json(c.WORK / "tasks.json", tasks)
    print("SHA256SUMS entries:", len(entries), "sha:", state["sha256sums"][:16])


if __name__ == "__main__":
    main()
