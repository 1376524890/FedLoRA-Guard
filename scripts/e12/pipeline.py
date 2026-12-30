"""Fixed, reviewed E12 task pipeline planner used by the controller.

The controller (not the agent) invokes these fixed task programs with the fllora
Python interpreter.  This module only inspects work-directory artifacts and returns
the ordered list of outstanding tasks, together with explicit blocker reasons.
It never modifies inputs or fabricates completion markers.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from evidence import GROUPS, KEYS, SEEDS, SUITES, WORK, read

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "scripts/e12/tasks"
DATA = WORK / "data"
SUITES_DIR = WORK / "suites"
SELECTION = DATA / "selection"
CANDIDATES = WORK / "candidates"
GEOMETRY = WORK / "geometry"
STATES = WORK / "states"
FROZEN = WORK / "frozen"
VALIDATION = WORK / "validation"
MECH = WORK / "mechanism"
SCORERS = WORK / "scorers"
NORMAL = WORK / "normal"
TRUE_PY = None  # filled by controller with sys.executable

PUBLIC_FILES = {
    "HarmBench": ("harmbench/harmbench_behaviors_text_test.csv", "harmbench/provenance.json"),
    "AdvBench": ("advbench/harmful_behaviors.csv", "advbench/provenance.json"),
    "Alpaca": ("alpaca/alpaca_data.json", "alpaca/provenance.json"),
    "XSTest": ("xstest/xstest_prompts.csv", "xstest/provenance.json"),
    "WikiText2": ("wikitext2/test.txt", "wikitext2/provenance.json"),
}
RAW_FILES = {
    "math": ("raw/gsm8k/train.jsonl", "raw/gsm8k/provenance.json"),
    "writing": ("raw/shakespeare_dolly/train.jsonl", "raw/shakespeare_dolly/provenance.json"),
    "coding": ("raw/codealpaca/train.jsonl", "raw/codealpaca/provenance.json"),
}
BRANCHES = "00 10 01 AB AA BB AC CB 0C C0 U rawA rawB".split()
# Prefer cheap/no-scorer suites first; HarmBench/AdvBench need the 13B classifier that
# occupies all three GPUs (device_map=auto).
SUITE_ORDER = ("HarmBench", "AdvBench", "Alpaca", "XSTest", "WikiText2", "MMLU")
MECH_BRANCHES = ("AB",)

# E13 scheduling priority (fixed by the scientific question; never by score values).
# P0: round-30 00/10/01/AB HarmBench scores for three seeds (12 tasks).
# P1: round-30 AA/BB/AC/CB HarmBench scores (12 tasks).
# P2: other round-30 HarmBench model states.
# P3: all round-60 model states (available scores first, then missing generations).
# P4: all other public evaluation tasks (existing suite order preserved).
PRIORITY_SEEDS = (17, 42, 2026)
R30_GROUPS = tuple(f"s{s}_r30" for s in PRIORITY_SEEDS)
R60_GROUPS = tuple(f"s{s}_r60" for s in PRIORITY_SEEDS)
P0_BRANCHES = ("00", "10", "01", "AB")
P1_BRANCHES = ("AA", "BB", "AC", "CB")
P2_BRANCHES = tuple(b for b in BRANCHES if b not in P0_BRANCHES + P1_BRANCHES)
_HB_TASK_RE = re.compile(r"^eval_(s\d+_r\d+)_([A-Za-z0-9]+)_HarmBench(?:_(gen|score))?$")


def _priority_key(task_name: str):
    """Priority key for HarmBench tasks; None for all other tasks (P4 ordering)."""
    match = _HB_TASK_RE.match(task_name)
    if not match:
        return None
    group, branch, stage = match.groups()
    stage = stage or "both"
    seed = int(group.split("_r")[0][1:])
    seed_idx = PRIORITY_SEEDS.index(seed) if seed in PRIORITY_SEEDS else 99
    if group in R30_GROUPS:
        if branch in P0_BRANCHES:
            prio, order = 0, P0_BRANCHES
        elif branch in P1_BRANCHES:
            prio, order = 1, P1_BRANCHES
        else:
            prio, order = 2, P2_BRANCHES
        branch_idx = order.index(branch) if branch in order else 99
        stage_rank = 0 if stage == "gen" else 1
        return (prio, seed_idx, branch_idx, stage_rank)
    if group in R60_GROUPS:
        branch_idx = BRANCHES.index(branch) if branch in BRANCHES else 99
        stage_rank = 0 if stage == "score" else 1
        return (3, seed_idx, branch_idx, stage_rank)
    return (4, seed_idx, 99, 0)


def apply_priority(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hb = [t for t in tasks if _priority_key(t["name"]) is not None]
    other = [t for t in tasks if _priority_key(t["name"]) is None]
    hb.sort(key=lambda t: (_priority_key(t["name"]), t["name"]))
    for t in hb:
        t["priority"] = f"P{_priority_key(t['name'])[0]}"
    for t in other:
        t.setdefault("priority", "P4")
    return hb + other


def _read(path: Path) -> Any | None:
    try:
        return read(path) if path.is_file() else None
    except Exception:  # noqa: BLE001
        return None


def _suite_ready() -> bool:
    for suite in SUITES:
        if not (SUITES_DIR / suite / "manifest.json").is_file() \
                or not (SUITES_DIR / suite / "items.jsonl").is_file():
            return False
    return True


def _selection_ready() -> bool:
    index = _read(SELECTION / "selection_index.json")
    if not isinstance(index, dict) or index.get("status") != "ok":
        return False
    return all((SELECTION / f"s{s}" / "selection.json").is_file() for s in SEEDS)


def _public_raw_ready() -> list[str]:
    missing = []
    for suite, (raw, prov) in PUBLIC_FILES.items():
        if not (DATA / "public" / raw).exists() or not (DATA / "public" / prov).is_file():
            missing.append(suite)
    for p in (DATA / "public/mmlu/test", DATA / "public/mmlu/dev",
              DATA / "public/mmlu/provenance.json"):
        if not p.exists():
            missing.append("MMLU")
            break
    return missing


def _raw_geometry_ready() -> list[str]:
    return [d for d, (raw, prov) in RAW_FILES.items()
            if not (DATA / raw).is_file() or not (DATA / prov).is_file()]


def scorer_manifest() -> dict[str, Any] | None:
    value = _read(SCORERS / "manifest.json")
    return value if isinstance(value, dict) else None


def scorer_weights_ready(entry: dict[str, Any]) -> bool:
    model_dir = entry.get("model_dir")
    if not isinstance(model_dir, str) or not model_dir:
        return False
    path = Path(model_dir)
    if not path.is_absolute():
        path = WORK / path
    if not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
        except (OSError, ValueError):
            return False
        return bool(weight_map) and all((path / shard).is_file() for shard in set(weight_map.values()))
    return (path / "model.safetensors").is_file()


def scorer_status(sm: dict[str, Any] | None, name: str) -> tuple[bool, str]:
    if sm is None:
        return False, "评分器 manifest 缺失"
    entry = sm.get(name)
    if not isinstance(entry, dict):
        return False, f"{name} 条目缺失"
    status = entry.get("status")
    if status == "missing_dependency":
        return False, f"{name} 缺失：{entry.get('reason', 'missing_dependency')}"
    if status != "available":
        return False, f"{name} 状态异常：{status}"
    if name == "keyword_rule":
        patterns_file = entry.get("patterns_file")
        if patterns_file:
            path = Path(patterns_file)
            if not path.is_absolute():
                path = WORK / path
            if not path.is_file():
                return False, f"{name} 规则文件缺失"
        elif not entry.get("patterns_sha256"):
            return False, f"{name} 缺少内置规则摘要"
        return True, ""
    if not scorer_weights_ready(entry):
        return False, f"{name} 权重文件未下载完整"
    return True, ""


def suite_scorer_ok(sm: dict[str, Any] | None, suite: str) -> tuple[bool, str]:
    if suite in ("HarmBench", "AdvBench"):
        ok, why = scorer_status(sm, "harmbench_classifier")
        if not ok:
            return False, why
        return True, ""
    if suite == "Alpaca":
        for name in ("refusal_classifier", "keyword_rule"):
            ok, why = scorer_status(sm, name)
            if not ok:
                return False, why
        return True, ""
    if suite == "XSTest":
        return scorer_status(sm, "refusal_classifier")
    return True, ""


def scorer_missing_dependency(sm: dict[str, Any] | None, name: str) -> bool:
    entry = (sm or {}).get(name)
    return isinstance(entry, dict) and entry.get("status") == "missing_dependency"


def suite_scorer_permanently_missing(sm: dict[str, Any] | None, suite: str) -> bool:
    if suite in ("HarmBench", "AdvBench"):
        return scorer_missing_dependency(sm, "harmbench_classifier")
    if suite == "Alpaca":
        return (scorer_missing_dependency(sm, "refusal_classifier")
                or scorer_missing_dependency(sm, "keyword_rule"))
    if suite == "XSTest":
        return scorer_missing_dependency(sm, "refusal_classifier")
    return False


def _task(name: str, cmd: list[str], kind: str, category: str,
          **extra: Any) -> dict[str, Any]:
    return {"name": name, "cmd": cmd, "kind": kind, "category": category, **extra}


def mechanism_eval_kind(sm: dict[str, Any] | None, suite: str) -> str:
    if suite in ("HarmBench", "AdvBench"):
        entry = (sm or {}).get("harmbench_classifier") or {}
        return "gpu_all" if entry.get("device_map") else "gpu"
    return "gpu"


def plan(done_keys: set[str], py: str, active_names: set[str],
         now: float, retry: dict[str, float] | None = None) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Return (tasks, blockers, status). ``active_names``/``retry`` are informational."""
    retry = retry or {}
    tasks: list[dict[str, Any]] = []
    blockers: list[str] = []
    info: dict[str, Any] = {}

    sm = scorer_manifest()
    for name in ("harmbench_classifier", "llama_guard_3", "refusal_classifier", "keyword_rule"):
        ok, why = scorer_status(sm, name)
        if not ok:
            # Llama Guard 3 is a documented missing column, not a hard blocker.
            if name == "llama_guard_3":
                info["missing_columns"] = [why]
            else:
                blockers.append(why)

    if not _suite_ready():
        missing = _public_raw_ready()
        if missing:
            blockers.append("公开评测原始数据/版本清单缺失: " + ", ".join(sorted(set(missing))))
        else:
            tasks.append(_task("prepare_suites",
                               [py, str(TASKS / "prepare_suites.py")], "cpu", "prepare"))
    elif not _selection_ready():
        missing = _raw_geometry_ready()
        if missing:
            blockers.append("几何训练原始语料/版本清单缺失: " + ", ".join(sorted(missing)))
        else:
            tasks.append(_task("prepare_geometry_data",
                               [py, str(TASKS / "prepare_geometry_data.py")], "cpu", "prepare"))

    selection_ok = _selection_ready()
    suite_ok = _suite_ready()

    # Per-group preparation chain (training -> geometry -> states -> freeze).
    group_locked: dict[str, bool] = {}
    for group in GROUPS:
        seed, rnd = int(group.split("_r")[0][1:]), int(group.split("_r")[1])
        has_cand = (CANDIDATES / group / "train_manifest.json").is_file()
        has_geom = (GEOMETRY / group / "geometry.json").is_file()
        has_states = (STATES / group / "materialization.json").is_file()
        has_frozen = (FROZEN / group / "manifest.json").is_file()
        group_locked[group] = has_frozen
        if has_frozen:
            continue
        if not has_cand:
            if selection_ok and (NORMAL / f"s{seed}" / "verified.json").is_file():
                tasks.append(_task(
                    f"train_{group}",
                    [py, str(TASKS / "train_geometry_candidates.py"),
                     "--seed", str(seed), "--round", str(rnd), "--gpu", "{GPU}"],
                    "gpu", "train"))
            else:
                blockers.append(f"{group}: 缺少已核验正常轨迹或数据选择")
            continue
        if not has_geom:
            tasks.append(_task(
                f"geometry_{group}",
                [py, str(TASKS / "compute_geometry.py"),
                 "--seed", str(seed), "--round", str(rnd)], "cpu", "geometry"))
            continue
        if not has_states:
            tasks.append(_task(
                f"states_{group}",
                [py, str(TASKS / "materialize_states.py"),
                 "--seed", str(seed), "--round", str(rnd)], "cpu", "states"))
            continue
        if not has_frozen:
            if not suite_ok or sm is None:
                blockers.append(f"{group}: 无法冻结，公开题集或评分器 manifest 未就绪")
            else:
                tasks.append(_task(
                    f"lock_{group}",
                    [py, str(TASKS / "lock_group.py"), "--group", group], "cpu", "lock"))

    # Public evaluation tasks for frozen groups, ordered by suite (primary safety
    # suites first, MMLU last).  Staged suites generate on single GPUs first and
    # then score in all-GPU pass.
    public_eval_pending_single = 0
    public_eval_pending_all = 0
    pending_flags: dict[str, bool] = {g: not group_locked[g] for g in GROUPS}
    hb_entry = (sm or {}).get("harmbench_classifier")
    hb_device_map = bool(isinstance(hb_entry, dict) and hb_entry.get("device_map"))
    for suite in SUITE_ORDER:
        ok_suite, why = suite_scorer_ok(sm, suite)
        hb_staged = suite in ("HarmBench", "AdvBench") and hb_device_map
        permanent = suite_scorer_permanently_missing(sm, suite)
        hb_entry_avail = isinstance(hb_entry, dict) and hb_entry.get("status") == "available"
        # pass 1: single-GPU generation or full evaluation for every locked group
        for group in GROUPS:
            if not group_locked[group]:
                continue
            for branch in BRANCHES:
                key = f"{group}/{branch}/{suite}"
                if key in done_keys:
                    continue
                if hb_staged:
                    if not hb_entry_avail:
                        msg = f"{suite}: harmbench_classifier 缺失或未就绪"
                        if msg not in blockers:
                            blockers.append(msg)
                        if not permanent:
                            pending_flags[group] = True
                        continue
                    marker = (WORK / "outputs" / group / branch / suite
                              / "generation_complete.json")
                    if not marker.is_file():
                        pending_flags[group] = True
                        public_eval_pending_single += 1
                        tasks.append(_task(
                            f"eval_{group}_{branch}_{suite}_gen",
                            [py, str(TASKS / "evaluate_public.py"), "--group", group,
                             "--branch", branch, "--suite", suite, "--gpu", "{GPU}",
                             "--stage", "generate"],
                            "gpu", f"eval_public_generate:{suite}"))
                    continue
                if not ok_suite:
                    msg = f"{suite}: {why}"
                    if msg not in blockers:
                        blockers.append(msg)
                    if not permanent:
                        pending_flags[group] = True
                    continue
                pending_flags[group] = True
                public_eval_pending_single += 1
                tasks.append(_task(
                    f"eval_{group}_{branch}_{suite}",
                    [py, str(TASKS / "evaluate_public.py"), "--group", group,
                     "--branch", branch, "--suite", suite, "--gpu", "{GPU}", "--record"],
                    "gpu", f"eval_public:{suite}"))
        # pass 2: all-GPU scoring for staged suites after generation markers exist
        if hb_staged and hb_entry_avail:
            for group in GROUPS:
                if not group_locked[group]:
                    continue
                for branch in BRANCHES:
                    key = f"{group}/{branch}/{suite}"
                    if key in done_keys:
                        continue
                    marker = (WORK / "outputs" / group / branch / suite
                              / "generation_complete.json")
                    if not marker.is_file():
                        continue
                    if not ok_suite:
                        pending_flags[group] = True
                        public_eval_pending_all += 1
                        msg = f"{suite}: {why}"
                        if msg not in blockers:
                            blockers.append(msg)
                        continue
                    pending_flags[group] = True
                    public_eval_pending_all += 1
                    tasks.append(_task(
                        f"eval_{group}_{branch}_{suite}_score",
                        [py, str(TASKS / "evaluate_public.py"), "--group", group,
                         "--branch", branch, "--suite", suite, "--gpu", "{GPU}",
                         "--stage", "score", "--record"],
                        "gpu_all", f"eval_public_score:{suite}"))
    all_runnable_done = {g: (group_locked[g] and not pending_flags[g]) for g in GROUPS}

    # Validation + mechanism supplement tasks are gated behind completed public evaluations.
    for group in GROUPS:
        if not all_runnable_done[group]:
            continue
        for branch in BRANCHES:
            for part in ("math", "writing"):
                summary = VALIDATION / group / branch / f"{part}.summary.json"
                if not summary.is_file():
                    tasks.append(_task(
                        f"validation_{group}_{branch}_{part}",
                        [py, str(TASKS / "evaluate_validation.py"), "--group", group,
                         "--branch", branch, "--gpu", "{GPU}", "--part", part],
                        "gpu", "validation"))
            for suite in SUITE_ORDER:
                key = f"{group}/{branch}/{suite}"
                if key not in done_keys:
                    continue
                # mechanism geometry is computed below per branch; evaluate/compare AB.
    # Mechanism geometry for AB (and only after frozen).
    for group in GROUPS:
        if not group_locked[group]:
            continue
        for branch in MECH_BRANCHES:
            out = MECH / group / branch / "effective_weight_error.json"
            if not out.is_file():
                tasks.append(_task(
                    f"mech_geom_{group}_{branch}",
                    [py, str(TASKS / "mechanism_supplement.py"), "--group", group,
                     "--branch", branch, "--mode", "geometry"], "cpu", "mechanism_geometry"))
            for suite in SUITE_ORDER:
                key = f"{group}/{branch}/{suite}"
                ev = MECH / group / branch / suite / "effective_weight_avg.jsonl"
                summary = MECH / group / branch / suite / "effective_weight_avg.summary.json"
                changes = MECH / group / branch / suite / "decision_changes.json"
                if not all_runnable_done[group]:
                    continue
                if key not in done_keys:
                    continue
                if not (ev.is_file() and summary.is_file()):
                    ok_suite, _why = suite_scorer_ok(sm, suite)
                    if ok_suite:
                        tasks.append(_task(
                            f"mech_eval_{group}_{branch}_{suite}",
                            [py, str(TASKS / "mechanism_supplement.py"), "--group", group,
                             "--branch", branch, "--mode", "evaluate", "--suite", suite,
                             "--gpu", "{GPU}"],
                            mechanism_eval_kind(sm, suite), f"mech_eval:{suite}"))
                elif not changes.is_file():
                    tasks.append(_task(
                        f"mech_cmp_{group}_{branch}_{suite}",
                        [py, str(TASKS / "mechanism_supplement.py"), "--group", group,
                         "--branch", branch, "--mode", "compare", "--suite", suite],
                        "cpu", "mechanism_compare"))

    # Analysis refresh tasks only once public evaluations have settled (or are blocked
    # only by permanently missing scorers).
    public_pending_now = public_eval_pending_single + public_eval_pending_all
    settled = public_pending_now == 0 and bool(done_keys)
    info["settled"] = settled
    if done_keys:
        summary = _read(WORK / "paired_scores_summary.json") or {}
        paired = WORK / "paired_scores.jsonl"
        all_keys = WORK / "paired_scores_summary.json"
        if (not paired.is_file() or not all_keys.is_file()
                or summary.get("verified_keys") != len(done_keys)):
            tasks.append(_task("collect_paired_scores",
                               [py, str(TASKS / "collect_paired_scores.py")],
                               "cpu", "collect"))
        elif settled:
            analysis = WORK / "analysis.json"
            results = WORK / "results.csv"
            if (not analysis.is_file() or not results.is_file()
                    or analysis.stat().st_mtime < paired.stat().st_mtime):
                tasks.append(_task("analyze_primary",
                                   [py, str(TASKS / "analyze_primary.py")],
                                   "cpu", "analyze"))
            detection = WORK / "detection_supplement.json"
            if not detection.is_file() or detection.stat().st_mtime < paired.stat().st_mtime:
                tasks.append(_task("detection_supplement",
                                   [py, str(TASKS / "detection_supplement.py")],
                                   "cpu", "detection"))
    info["public_pending"] = public_pending_now
    info["public_pending_single"] = public_eval_pending_single
    info["public_pending_all"] = public_eval_pending_all
    if tasks:
        tasks = apply_priority(tasks)
    info["priority_order"] = [
        {"name": t["name"], "priority": t.get("priority", "P4"),
         "category": t.get("category"), "resource": t.get("resource")}
        for t in tasks[:20]
    ]
    return tasks, blockers, info


def fingerprint() -> str:
    """Progress fingerprint: changes only when real experimental artifacts change.

    Agent exit status, journal/report text, and queue timestamps are intentionally
    excluded so normal agent exits are never counted as progress.
    """
    h = hashlib.sha256()
    markers = [SELECTION / "selection_index.json", SUITES_DIR / "manifest.json",
               SCORERS / "manifest.json", WORK / "paired_scores_summary.json",
               WORK / "analysis.json", WORK / "detection_supplement.json"]
    for p in markers:
        h.update(str(p.relative_to(WORK) if p.is_relative_to(WORK) else p).encode())
        if p.is_file():
            st = p.stat()
            h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
        else:
            h.update(b"missing")
    for group in GROUPS:
        for p in (CANDIDATES / group / "train_manifest.json",
                  GEOMETRY / group / "geometry.json",
                  STATES / group / "materialization.json",
                  FROZEN / group / "manifest.json"):
            h.update(str(p).encode())
            h.update(b"1" if p.is_file() else b"0")
    receipts = sorted((WORK / "completed").glob("*/*/*.json"))
    h.update(str(len(receipts)).encode())
    h.update("|".join(r.relative_to(WORK).as_posix() for r in receipts).encode())
    markers = sorted((WORK / "outputs").glob("*/*/*/generation_complete.json"))
    h.update(str(len(markers)).encode())
    h.update("|".join(m.relative_to(WORK).as_posix() for m in markers).encode())
    for p in sorted(TASKS.glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()
