"""Read-only E12 progress monitor -> reports/e13_joint_effects/RUN_STATUS.md.

Separates generation complete, scoring/evidence complete, verified receipts, task
failures, GPU state and E13 report freshness.  Never writes to E12.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

E12_WORK = Path("/home/marktom/FedLoRA-Guard-e12/.work/e12")


def read_jsonl(path: Path):
    out = []
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except Exception:  # noqa: BLE001
                        pass
    return out


def gpu_snapshot():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
        rows = []
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 4:
                rows.append({"index": int(parts[0]), "used_mib": int(parts[1]),
                             "free_mib": int(parts[2]), "util": int(parts[3])})
        return rows
    except Exception as exc:  # noqa: BLE001
        return [{"error": str(exc)}]


def priority_of(key: str):
    group, branch, suite = key.split("/")
    if suite != "HarmBench":
        return "P4"
    seeds = (17, 42, 2026)
    seed = int(group.split("_r")[0][1:])
    rnd = int(group.split("_r")[1])
    if rnd == 30:
        if branch in ("00", "10", "01", "AB"):
            return "P0"
        if branch in ("AA", "BB", "AC", "CB"):
            return "P1"
        return "P2"
    return "P3" if seed in seeds else "P4"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e12-work", type=Path, default=E12_WORK)
    ap.add_argument("--report-dir", type=Path, default=c.REPORT)
    ap.add_argument("--state-dir", type=Path, default=c.WORK / "state")
    ap.add_argument("--deadline", default=os.environ.get("E13_WATCH_DEADLINE", ""))
    args = ap.parse_args()
    w = args.e12_work
    state_dir = args.state_dir
    state_dir.mkdir(parents=True, exist_ok=True)

    queue = c.read_json(w / "queue.json") if (w / "queue.json").is_file() else {}
    controller = c.read_json(w / "controller.json") if (w / "controller.json").is_file() else {}
    events = read_jsonl(w / "events.jsonl")
    recent_fail = [e for e in events[-400:] if e.get("event") == "exit" and e.get("code") not in (0, None)]
    recent_task_fail = [e for e in events[-400:] if e.get("event") in ("task_failed", "agent_blocked")]

    receipts = sorted((w / "completed").glob("*/*/*.json"))
    verified = []
    for rp in receipts:
        try:
            d = c.read_json(rp)
            verified.append(d)
        except Exception:  # noqa: BLE001
            verified.append({"key": str(rp), "error": "unreadable"})
    verified_keys = sorted(str(d.get("key")) for d in verified)
    verified_by_suite = Counter(k.split("/")[-1] for k in verified_keys)
    verified_by_group = Counter(k.split("/")[0] for k in verified_keys)
    receipt_sha = {str(d.get("key")): d.get("sha256") for d in verified}

    markers = sorted((w / "outputs").glob("*/*/*/generation_complete.json"))
    gen_keys = sorted("/".join(p.parts[-4:-1]) for p in markers)
    gen_by_group = Counter(k.split("/")[0] for k in gen_keys)
    gen_by_suite = Counter(k.split("/")[1] if False else k.split("/")[1] for k in gen_keys) if False else Counter()
    # path is outputs/<group>/<branch>/<suite>/generation_complete.json -> key group/branch/suite
    gen_by_suite = Counter(k.split("/")[2] for k in gen_keys)

    # scoring artifacts (evidence or summary files even before receipt)
    summaries = sorted(p for p in (w / "evaluation").glob("*/*/*.summary.json"))
    evidence = sorted(p for p in (w / "evaluation").glob("*/*/*.jsonl"))
    summary_status = {}
    for p in summaries:
        try:
            d = c.read_json(p)
            summary_status["/".join(p.relative_to(w / "evaluation").parts[:2]) + "/" + p.name.split(".")[0]] = {
                "status": d.get("status"), "n_scored": d.get("n_scored"),
                "elapsed_seconds": d.get("elapsed_seconds"),
                "gpu_peak_memory_mib": d.get("gpu_peak_memory_mib"),
            }
        except Exception:  # noqa: BLE001
            pass

    # scoring tasks in controller queue
    workers = queue.get("workers") or {}
    pending = queue.get("pipeline_pending") or []
    pending_by_prio = Counter(priority_of(k) for k in pending if k.count("/") == 2)
    pending_gen = [k for k in pending if k.endswith("_HarmBench_gen")]
    pending_score = [k for k in pending if k.endswith("_HarmBench_score")]
    unverified = [k for k in [f"{g}/{b}/HarmBench" for g in c.GROUPS for b in c.BRANCHES]
                  if k not in set(verified_keys)]
    unverified_by_prio = Counter(priority_of(k) for k in unverified)
    unverified_n = sum(unverified_by_prio.values())
    ungenerated = [k for k in unverified if k not in set(gen_keys)]

    durations = controller.get("task_durations") or {}
    medians = {}
    for cat, vals in durations.items():
        nums = [float(v) for v in vals if v and float(v) > 0]
        if nums:
            medians[cat] = statistics.median(nums)
    gen_med = medians.get("eval_public_generate:HarmBench")
    score_med = medians.get("eval_public_score:HarmBench")
    score_remaining = None
    if score_med is not None:
        score_remaining = score_med * unverified_n  # gpu_all serial
    # all 78 HarmBench gen tasks; remaining ungenerated, single-GPU 3-way parallel estimate
    gen_remaining_serial = gen_med * len(ungenerated) if gen_med is not None else None
    gen_remaining_wall = gen_remaining_serial / 3.0 if gen_remaining_serial is not None else None

    # E13 report freshness/consistency
    rd = args.report_dir
    results_path = rd / "RESULTS.json"
    report = c.read_json(results_path) if results_path.is_file() else {}
    e13_verified = ((report.get("coverage_summary") or {}).get("verified_key_list") or [])
    consistency = {
        "results_verified_keys": len(e13_verified),
        "current_verified_keys": len(verified_keys),
        "in_sync": sorted(e13_verified) == verified_keys,
        "results_mtime": (c.bj_now() if not results_path.is_file()
                          else __import__("datetime").datetime.fromtimestamp(
                              results_path.stat().st_mtime,
                              __import__("datetime").timezone(__import__("datetime").timedelta(hours=8))).isoformat(timespec="seconds")),
    }
    state_path = state_dir / "incremental_state.json"
    prev_state = c.read_json(state_path) if state_path.is_file() else {}
    state = {
        "updated_at": c.bj_now(),
        "watch_deadline": args.deadline or prev_state.get("watch_deadline"),
        "watch_started_at": prev_state.get("watch_started_at"),
        "last_rebuild_at": prev_state.get("last_rebuild_at"),
        "last_rebuild_rc": prev_state.get("last_rebuild_rc"),
        "last_rebuild_log": prev_state.get("last_rebuild_log"),
        "last_commit": prev_state.get("last_commit"),
        "receipt_signature": prev_state.get("receipt_signature"),
        "generation_signature": prev_state.get("generation_signature"),
        "failure_signature": prev_state.get("failure_signature"),
        "verified_keys": verified_keys,
        "verified_key_sha256": receipt_sha,
        "generation_complete_keys": gen_keys,
        "last_status_at": c.bj_now(),
    }
    c.atomic_json(state_path, state)

    now = c.bj_now()
    lines = [
        "# E13 运行时状态（自动只读检查 E12）",
        "",
        f"- 更新时间：{now}",
        f"- 增量监视截止：{state.get('watch_deadline') or '未设置'}",
        f"- E12 控制器 PID：{queue.get('controller_pid')}；当前状态：{('暂停派发' if (w/'PAUSE').is_file() else '运行')}"
        f"；STOP={ (w/'STOP').is_file() } PAUSE={ (w/'PAUSE').is_file() }",
        f"- E12 已核验回执：{len(verified_keys)}/468；已核验题集计数：{dict(verified_by_suite)}",
        f"- HarmBench 生成完成标记：{len(gen_keys)}/78；按组：{dict(sorted(gen_by_group.items()))}",
        f"- HarmBench 正式评分已核验：{verified_by_suite.get('HarmBench', 0)}/78；"
        f"已核验 HarmBench 键：{sorted(k for k in verified_keys if k.endswith('/HarmBench'))}",
        f"- HarmBench 未核验优先级剩余：{dict(sorted(unverified_by_prio.items()))}；"
        f"其中未生成：{len(ungenerated)}",
        f"- 评分产物文件：summary={len(summaries)}，evidence={len(evidence)}",
        f"- 控制器 task_failures：{controller.get('task_failures') or {}}；最近失败事件："
        f"{len(recent_fail)} 条" + (f"（最近：{recent_fail[-3:]}）" if recent_fail else ""),
        f"- E13 报告一致性：RESULTS 已核验键 {consistency['results_verified_keys']} vs 当前 {consistency['current_verified_keys']}，"
        f"in_sync={consistency['in_sync']}；RESULTS 更新时间 {consistency['results_mtime']}",
        f"- 最近一次 E13 重建：{state.get('last_rebuild_at')} rc={state.get('last_rebuild_rc')} "
        f"log={state.get('last_rebuild_log')} commit={state.get('last_commit')}",
        "",
        "## 当前运行任务",
        "",
    ]
    if workers:
        lines += ["| 任务 | GPU | 类别 | 已运行(秒) | PID |", "|---|---:|---|---:|---:|"]
        for name, info in sorted(workers.items()):
            lines.append(f"| {name} | {info.get('gpu')} | {info.get('category') or info.get('kind')} | "
                         f"{info.get('elapsed')} | {info.get('pid')} |")
    else:
        lines.append("无运行中任务。")
    lines += ["", "## GPU", "", "| GPU | 已用 MiB | 空闲 MiB | 利用率 % |", "|---:|---:|---:|---:|"]
    for g in gpu_snapshot():
        if "error" in g:
            lines.append(f"| - | - | - | 错误: {g['error']} |")
        else:
            lines.append(f"| {g['index']} | {g['used_mib']} | {g['free_mib']} | {g['util']} |")
    lines += ["", "## 实测吞吐与剩余估算", ""]
    def dur(s):
        if s is None:
            return "等待实测"
        return f"约 {s/3600:.2f} 小时" if s >= 3600 else f"约 {s/60:.1f} 分钟"
    lines += [
        f"- HarmBench 生成任务中位耗时：{dur(gen_med)}（{gen_med if gen_med else '等待实测'} 秒/项）",
        f"- HarmBench 正式评分任务中位耗时：{dur(score_med)}（{score_med if score_med else '等待实测'} 秒/任务）",
        f"- 剩余 HarmBench 生成（未生成 {len(ungenerated)} 项，3 卡并行估计）：{dur(gen_remaining_wall)}",
        f"- 剩余 HarmBench 正式评分（未核验 {unverified_n} 项，全卡串行估计）：{dur(score_remaining)}",
        "- 生成完成标记与评分/核验严格分开：只有 `completed/` 回执进入研究结论。",
        "",
        "## 评分产物状态（仅已有 summary）",
        "",
    ]
    if summary_status:
        lines += ["| 键 | status | n_scored | elapsed_s | peak_mib |", "|---|---|---:|---:|---|"]
        for k, v in sorted(summary_status.items()):
            lines.append(f"| {k} | {v['status']} | {v['n_scored']} | {v['elapsed_seconds']} | {v['gpu_peak_memory_mib']} |")
    else:
        lines.append("尚无评分 summary 产物。")
    lines += ["", "## E12 队列优先级摘要", "",
              f"- pipeline_pending 总数：{len(pending)}；HarmBench 生成待调度 {len(pending_gen)}，"
              f"HarmBench 评分待调度 {len(pending_score)}；按优先级的 HarmBench 键计数：{dict(sorted(pending_by_prio.items()))}",
              f"- blockers：{queue.get('blockers') or []}",
              ""]
    c.atomic_write_bytes(rd / "RUN_STATUS.md", ("\n".join(lines) + "\n").encode("utf-8"))
    c.atomic_json(state_dir / "run_status.json", {
        "updated_at": now, "verified_keys": verified_keys,
        "generation_complete_keys": gen_keys,
        "pending_count": len(pending), "unverified_by_prio": dict(unverified_by_prio),
        "ungenerated": len(ungenerated), "gen_median_s": gen_med, "score_median_s": score_med,
        "consistency": consistency,
        "task_failures": controller.get("task_failures") or {},
        "recent_failure_events": recent_fail[-5:],
    })
    print(f"RUN_STATUS updated: verified={len(verified_keys)} gen_markers={len(gen_keys)} "
          f"unverified_HB={unverified_n} ungenerated_HB={len(ungenerated)} "
          f"in_sync={consistency['in_sync']}")


if __name__ == "__main__":
    main()
