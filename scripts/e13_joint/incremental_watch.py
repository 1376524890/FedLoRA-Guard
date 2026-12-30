"""24h bounded E13 incremental watcher (single instance, read-only on E12).

Monitors:
- E12 generation_complete.json markers,
- E12 formal scoring artifacts / completed receipts,
- E12 task failure records / controller state;
updates RUN_STATUS.md every 30 minutes (and on change), and on every new valid
verified receipt runs `bash scripts/e13_joint/rebuild_report.sh`, verifies exit code,
SHA256SUMS and report/receipt consistency, then creates a local Git commit (no push)
on branch research/e13-joint-effects.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

E12_WORK = Path("/home/marktom/FedLoRA-Guard-e12/.work/e12")
LOG = c.WORK / "logs/incremental_watch.log"
STATE = c.WORK / "state/incremental_state.json"
LOCK = c.WORK / "incremental.lock"
DEFAULT_DEADLINE = "2026-12-31T11:00:00+08:00"
BJ = timezone(timedelta(hours=8))


def log(msg: str) -> None:
    line = f"[{datetime.now(BJ).isoformat(timespec='seconds')}] {msg}"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        print(line, file=f, flush=True)
    print(line, flush=True)


def sig_of(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        try:
            st = p.stat()
            h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode())
        except OSError:
            h.update(f"{p}|missing".encode())
    return h.hexdigest()


def receipts_now(w: Path) -> list[Path]:
    return sorted((w / "completed").glob("*/*/*.json"))


def receipt_keys(w: Path) -> list[str]:
    keys = []
    for p in receipts_now(w):
        try:
            keys.append(str(c.read_json(p).get("key")))
        except Exception:  # noqa: BLE001
            keys.append(str(p))
    return sorted(keys)


def markers_now(w: Path) -> list[Path]:
    return sorted((w / "outputs").glob("*/*/*/generation_complete.json"))


def failure_sig(w: Path) -> str:
    h = hashlib.sha256()
    ctrl = w / "controller.json"
    if ctrl.is_file():
        try:
            d = c.read_json(ctrl)
            h.update(json.dumps(d.get("task_failures") or {}, sort_keys=True).encode())
            h.update(json.dumps(d.get("failures") or {}, sort_keys=True).encode())
        except Exception:  # noqa: BLE001
            h.update(b"unreadable-controller")
    events = w / "events.jsonl"
    if events.is_file():
        try:
            with events.open("rb") as f:
                f.seek(max(0, events.stat().st_size - 300000))
                data = f.read().decode("utf-8", errors="ignore").splitlines()
            fails = []
            for line in data:
                try:
                    e = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if e.get("event") == "exit" and e.get("code") not in (0, None):
                    fails.append(f"{e.get('time')}:{e.get('name')}:{e.get('code')}")
                elif e.get("event") in ("task_failed", "agent_blocked"):
                    fails.append(f"{e.get('time')}:{e.get('event')}:{e.get('name')}")
            h.update("|".join(fails[-50:]).encode())
        except Exception:  # noqa: BLE001
            h.update(b"events-error")
    return h.hexdigest()


def update_status(deadline: str) -> int:
    cmd = [sys.executable, str(HERE / "update_run_status.py"), "--deadline", deadline]
    env = {**os.environ, "TMPDIR": str(c.WORK / "temp"),
           "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1"}
    p = subprocess.run(cmd, cwd=str(c.ROOT), env=env, capture_output=True, text=True, timeout=120)
    if p.returncode == 0:
        log("RUN_STATUS: " + (p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "ok"))
    else:
        log(f"RUN_STATUS failed rc={p.returncode}: {p.stderr.strip()[:500]}")
    return p.returncode


def load_state() -> dict:
    return c.read_json(STATE) if STATE.is_file() else {}


def save_state(state: dict) -> None:
    c.atomic_json(STATE, state)


def verify_report(w: Path) -> tuple[bool, dict]:
    details = {}
    rd = c.REPORT
    sums = rd / "SHA256SUMS"
    if not sums.is_file():
        return False, {"error": "missing SHA256SUMS"}
    p = subprocess.run(["sha256sum", "-c", str(sums)], cwd=str(c.ROOT),
                       capture_output=True, text=True, timeout=180)
    details["sha256sum_rc"] = p.returncode
    if p.returncode != 0:
        details["sha256sum_stderr"] = p.stderr[-1000:]
        return False, details
    try:
        results = c.read_json(rd / "RESULTS.json")
        protocol = c.read_json(rd / "protocol.json")
    except Exception as exc:  # noqa: BLE001
        return False, {"error": f"unreadable report: {exc}"}
    current = receipt_keys(w)
    reported = sorted((results.get("coverage_summary") or {}).get("verified_key_list") or [])
    details["current_receipt_keys"] = current
    details["reported_verified_keys"] = reported
    details["keys_match"] = (reported == current)
    details["protocol_hash_match"] = (
        results.get("protocol", {}).get("protocol_hash") == protocol.get("protocol_hash"))
    details["protocol_hash"] = protocol.get("protocol_hash")
    details["reported_verified_count"] = len(reported)
    ok = details["keys_match"] and details["protocol_hash_match"]
    return ok, details


def commit_report(keys: list[str]) -> tuple[bool, str]:
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=str(c.ROOT),
                                     text=True).strip()
    if branch != "research/e13-joint-effects":
        return False, f"unexpected branch {branch}"
    subprocess.run(["git", "add", "reports/e13_joint_effects"], cwd=str(c.ROOT), check=True)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(c.ROOT))
    if diff.returncode == 0:
        return True, "no changes to commit"
    msg = ("results(e13): auto rebuild after verified receipt(s) "
           + ",".join(keys[-4:]))
    p = subprocess.run(["git", "commit", "-m", msg], cwd=str(c.ROOT),
                       capture_output=True, text=True)
    if p.returncode != 0:
        return False, (p.stdout + p.stderr)[-500:]
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(c.ROOT), text=True).strip()
    return True, sha


def run_rebuild(state: dict, deadline: str) -> None:
    stamp = datetime.now(BJ).strftime("%Y%m%dT%H%M%S")
    log_path = c.WORK / "logs" / f"rebuild_{stamp}.log"
    t0 = time.time()
    env = {**os.environ, "TMPDIR": str(c.WORK / "temp"),
           "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "E13_WATCH_DEADLINE": deadline}
    log(f"new verified receipt signature -> running bash scripts/e13_joint/rebuild_report.sh "
        f"(log {log_path})")
    with log_path.open("wb") as out:
        try:
            p = subprocess.run(["bash", "scripts/e13_joint/rebuild_report.sh"],
                               cwd=str(c.ROOT), env=env, stdout=out,
                               stderr=subprocess.STDOUT, timeout=3600)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = -9
            out.write(b"\nWATCHER_TIMEOUT_3600s\n")
    elapsed = round(time.time() - t0, 1)
    log(f"rebuild finished rc={rc} in {elapsed}s log={log_path.name}")
    ok_verify, details = (verify_report(E12_WORK) if rc == 0 else (False, {"error": "rebuild_failed"}))
    state.update({"last_rebuild_at": c.bj_now(), "last_rebuild_rc": rc,
                  "last_rebuild_seconds": elapsed,
                  "last_rebuild_log": str(log_path.relative_to(c.ROOT)),
                  "last_verify_ok": ok_verify, "last_verify": details})
    if rc == 0 and ok_verify:
        keys = details.get("current_receipt_keys", [])
        ok_commit, commit_info = commit_report(keys)
        state["last_commit"] = commit_info if ok_commit else None
        state["last_commit_ok"] = ok_commit
        log(f"report verified in sync; commit={'ok ' + str(commit_info) if ok_commit else 'FAILED ' + str(commit_info)}")
    else:
        log(f"REBUILD/VERIFY FAILED rc={rc} verify={details}")
    save_state(state)
    update_status(deadline)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e12-work", type=Path, default=E12_WORK)
    ap.add_argument("--deadline", default=os.environ.get("E13_WATCH_DEADLINE", DEFAULT_DEADLINE))
    ap.add_argument("--poll-seconds", type=float, default=10.0)
    ap.add_argument("--status-seconds", type=float, default=1800.0)
    args = ap.parse_args()
    c.WORK.joinpath("temp").mkdir(parents=True, exist_ok=True)
    c.WORK.joinpath("logs").mkdir(parents=True, exist_ok=True)
    c.WORK.joinpath("state").mkdir(parents=True, exist_ok=True)
    lock = LOCK.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another incremental watcher already holds the lock; exiting (single instance)")
        return
    w = args.e12_work
    deadline_dt = datetime.fromisoformat(args.deadline)
    state = load_state()
    state.update({
        "watch_started_at": (state.get("watch_started_at")
                             if state.get("watch_started_at") and state.get("watch_deadline") == args.deadline
                             else datetime.now(BJ).isoformat(timespec="seconds")),
        "watch_deadline": args.deadline,
        "watcher_pid": os.getpid(),
    })
    if "last_commit" not in state:
        try:
            state["last_commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=str(c.ROOT), text=True).strip()
        except Exception:  # noqa: BLE001
            pass
    r_sig = sig_of(receipts_now(w))
    g_sig = sig_of(markers_now(w))
    f_sig = failure_sig(w)
    state.update({"receipt_signature": r_sig, "generation_signature": g_sig,
                  "failure_signature": f_sig, "last_rebuilt_receipt_keys": receipt_keys(w)})
    save_state(state)
    log(f"watcher start pid={os.getpid()} deadline={args.deadline} receipts={len(receipt_keys(w))} "
        f"gen_markers={len(markers_now(w))}")
    update_status(args.deadline)
    last_status = time.time()
    paused_logged = False
    try:
        while True:
            now_dt = datetime.now(BJ)
            if now_dt >= deadline_dt:
                log("24h watch deadline reached; final status update and exit")
                update_status(args.deadline)
                break
            if (w / "STOP").is_file():
                log("E12 STOP flag present; watcher exiting without touching STOP")
                update_status(args.deadline)
                break
            if (w / "PAUSE").is_file():
                if not paused_logged:
                    log("E12 PAUSE flag present; skipping rebuild/commit until removed or deadline")
                    paused_logged = True
                if time.time() - last_status >= args.status_seconds:
                    update_status(args.deadline)
                    last_status = time.time()
                time.sleep(min(args.poll_seconds, 5.0))
                continue
            paused_logged = False
            # triggers
            new_r = sig_of(receipts_now(w))
            new_g = sig_of(markers_now(w))
            new_f = failure_sig(w)
            changed = False
            if new_g != state.get("generation_signature"):
                state["generation_signature"] = new_g
                log(f"generation_complete markers changed: {len(markers_now(w))}/78")
                changed = True
            if new_f != state.get("failure_signature"):
                state["failure_signature"] = new_f
                log("task failure signature changed; see RUN_STATUS.md")
                changed = True
            if new_r != state.get("receipt_signature"):
                state["receipt_signature"] = new_r
                current_keys = receipt_keys(w)
                log(f"verified receipt signature changed: {len(current_keys)} keys")
                save_state(state)
                run_rebuild(state, args.deadline)
                current_keys = receipt_keys(w)
                reported = (state.get("last_verify") or {}).get("reported_verified_keys", [])
                if (state.get("last_rebuild_rc") == 0 and state.get("last_verify_ok")
                        and sorted(reported) == current_keys):
                    state["receipt_signature"] = sig_of(receipts_now(w))
                else:
                    # keep triggering signature so a stale/failed rebuild is retried
                    state["receipt_signature"] = new_r
                state["generation_signature"] = sig_of(markers_now(w))
                state["failure_signature"] = failure_sig(w)
                state["last_rebuilt_receipt_keys"] = current_keys
                save_state(state)
                last_status = time.time()
                changed = False
            if changed:
                save_state(state)
                update_status(args.deadline)
                last_status = time.time()
            elif time.time() - last_status >= args.status_seconds:
                update_status(args.deadline)
                last_status = time.time()
            # short sleep chunks for responsive STOP/deadline
            remaining = max(0.0, (deadline_dt - datetime.now(BJ)).total_seconds())
            time.sleep(min(args.poll_seconds, remaining if remaining > 0 else 0.1))
    finally:
        state["watch_last_exit_at"] = c.bj_now()
        save_state(state)
        log("watcher exit")
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
