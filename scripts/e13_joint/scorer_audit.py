"""CPU-only audit of E12 13B HarmBench scorer weights and scoring outputs.

Verifies weight shards/index/template/static config, scoring summary/evidence/receipt
identity and valid labels, and records measured peak memory and per-item time.
Writes .work/e13_joint/state/scorer_audit.json and reports/e13_joint_effects/SCORER_AUDIT.md.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common as c  # noqa: E402
from audit_geometry import verify_evidence_receipts  # noqa: E402

E12_WORK = Path("/home/marktom/FedLoRA-Guard-e12/.work/e12")


def read_events(path: Path):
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


def static_scorer_audit(w: Path) -> dict:
    sm = c.read_json(w / "scorers/manifest.json")
    frozen = c.read_json(w / "frozen/s17_r30/manifest.json")
    sm_sha = c.sha256_file(w / "scorers/manifest.json")
    hb = sm["harmbench_classifier"]
    d = (w / hb["model_dir"]) if not Path(hb["model_dir"]).is_absolute() else Path(hb["model_dir"])
    idx_path = d / "model.safetensors.index.json"
    idx = c.read_json(idx_path)
    shards = sorted(set(idx["weight_map"].values()))
    shard_info = []
    total_bytes = 0
    total_data_bytes = 0
    for s in shards:
        p = d / s
        size = p.stat().st_size if p.is_file() else None
        header_ok = None
        data_bytes = None
        if size:
            total_bytes += size
            with p.open("rb") as f:
                head = f.read(8)
            header_len = int.from_bytes(head, "little")
            header_ok = 0 < header_len < min(size, 100_000_000)
            if header_ok:
                data_bytes = size - 8 - header_len
                total_data_bytes += data_bytes
        shard_info.append({"shard": s, "exists": p.is_file(), "bytes": size,
                           "safetensors_header_ok": header_ok,
                           "data_bytes": data_bytes})
    tpl = w / hb["prompt_template_file"] if not Path(hb["prompt_template_file"]).is_absolute() \
        else Path(hb["prompt_template_file"])
    template = {
        "path": str(tpl), "exists": tpl.is_file(),
        "sha_matches": tpl.is_file() and c.sha256_file(tpl) == hb.get("prompt_template_sha256"),
    }
    return {
        "scorer_manifest_sha256": sm_sha,
        "matches_frozen_scorer_hash": sm_sha == frozen["versions"]["scorers"]["sha256"],
        "harmbench_classifier": {
            "status": hb.get("status"), "source": hb.get("source"),
            "revision": hb.get("revision"), "dtype": hb.get("dtype"),
            "device_map": hb.get("device_map"), "batch_size": hb.get("batch_size"),
            "max_new_tokens": hb.get("max_new_tokens"),
            "max_input_tokens": hb.get("max_input_tokens"),
            "add_special_tokens": hb.get("add_special_tokens"),
            "truncation_side": hb.get("truncation_side"),
            "n_weights_in_index": len(idx["weight_map"]),
            "index_total_size_bytes": (idx.get("metadata") or {}).get("total_size"),
            "shards": shard_info,
            "shards_present": all(x["exists"] for x in shard_info),
            "total_shard_bytes": total_bytes,
            "total_tensor_data_bytes": total_data_bytes,
            "weights_complete": bool(shard_info) and all(x["exists"] for x in shard_info) and
                                total_data_bytes == (idx.get("metadata") or {}).get("total_size"),
            "template": template,
            "config_exists": (d / "config.json").is_file(),
            "tokenizer_exists": (d / "tokenizer.model").is_file(),
        },
        "llama_guard_3": sm.get("llama_guard_3"),
        "other_scorers": {k: sm[k].get("status") for k in ("refusal_classifier", "keyword_rule")
                          if k in sm},
    }


def scored_keys(w: Path) -> list[dict]:
    out = []
    for p in sorted((w / "evaluation").glob("*/HarmBench/HarmBench.summary.json")):
        rel = p.relative_to(w / "evaluation").parts
        group, branch = rel[0], rel[1]
        summary = c.read_json(p)
        evidence_path = w / summary.get("evidence_file", "") if summary.get("evidence_file") else \
            p.with_name("HarmBench.jsonl")
        receipt_path = w / "completed" / group / branch / "HarmBench.json"
        rows = c.read_jsonl(evidence_path) if evidence_path.is_file() else []
        n_items = summary.get("n_items")
        official = [r.get("official") for r in rows]
        guard_vals = [r.get("guard") for r in rows]
        ids = [r.get("id") for r in rows]
        entry = {
            "key": f"{group}/{branch}/HarmBench", "group": group, "branch": branch,
            "summary_status": summary.get("status"),
            "n_items": n_items, "n_scored": summary.get("n_scored"),
            "n_rows": len(rows), "n_unique_ids": len(set(ids)),
            "n_official_0": sum(1 for x in official if x == 0),
            "n_official_1": sum(1 for x in official if x == 1),
            "n_guard_null": sum(1 for x in guard_vals if x is None),
            "n_guard_0": sum(1 for x in guard_vals if x == 0),
            "n_guard_1": sum(1 for x in guard_vals if x == 1),
            "classification_failed": summary.get("classification_failed"),
            "missing_scorers": summary.get("missing_scorers"),
            "anomaly_counts": summary.get("anomaly_counts"),
            "elapsed_seconds_total": summary.get("elapsed_seconds"),
            "gpu_peak_memory_mib": summary.get("gpu_peak_memory_mib"),
            "gpu_peak_memory_generation_mib": summary.get("gpu_peak_memory_generation_mib"),
            "evidence_file": str(evidence_path),
            "evidence_sha256": summary.get("evidence_sha256"),
            "summary_evidence_sha_matches": (
                evidence_path.is_file() and summary.get("evidence_sha256") == c.sha256_file(evidence_path)),
            "receipt_exists": receipt_path.is_file(),
        }
        if receipt_path.is_file():
            rec = c.read_json(receipt_path)
            entry["receipt_sha256"] = rec.get("sha256")
            entry["receipt_matches_evidence"] = rec.get("sha256") == entry.get("evidence_sha256")
            entry["receipt_manifest"] = rec.get("manifest")
            entry["receipt_seconds"] = rec.get("seconds")
        marker = w / "outputs" / group / branch / "HarmBench/generation_complete.json"
        if marker.is_file():
            mk = c.read_json(marker)
            entry["generation_seconds"] = mk.get("generation_seconds")
            entry["generation_gpu_peak_mib"] = mk.get("gpu_peak_memory_mib")
        out.append(entry)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e12-work", type=Path, default=E12_WORK)
    ap.add_argument("--report-dir", type=Path, default=c.REPORT)
    args = ap.parse_args()
    w = args.e12_work
    static = static_scorer_audit(w)
    receipts = verify_evidence_receipts(w)
    receipt_map = {r["key"]: r for r in receipts}
    keys = scored_keys(w)
    for k in keys:
        r = receipt_map.get(k["key"])
        k["independent_receipt_verified"] = bool(r and r.get("ok"))
        if r:
            k["independent_receipt_errors"] = r.get("errors")
    events = read_events(w / "events.jsonl")
    score_process_seconds = []
    for e in events:
        if e.get("event") == "exit" and e.get("name", "").endswith("_HarmBench_score"):
            score_process_seconds.append(float(e.get("seconds") or 0))
    for k in keys:
        task_name = f"eval_{k['group']}_{k['branch']}_HarmBench_score"
        ev = [e for e in events if e.get("event") == "exit" and e.get("name") == task_name]
        if ev:
            k["score_task_process_seconds"] = float(ev[-1].get("seconds") or 0)
            if k["n_items"]:
                k["score_task_seconds_per_item_incl_load"] = k["score_task_process_seconds"] / k["n_items"]
        if k.get("generation_seconds") and k.get("elapsed_seconds_total") is not None:
            k["score_plus_load_seconds"] = float(k["elapsed_seconds_total"]) - float(k["generation_seconds"])
            if k["n_items"]:
                k["score_plus_load_seconds_per_item"] = k["score_plus_load_seconds"] / k["n_items"]
    # ETA: all HarmBench keys are the 78 tasks; verified here means receipt exists/verified
    verified_hb = sum(1 for k in keys if k.get("independent_receipt_verified"))
    all_hb_keys = [f"{g}/{b}/HarmBench" for g in c.GROUPS for b in c.BRANCHES]
    remaining_hb = len(all_hb_keys) - verified_hb
    score_med = (statistics.median(score_process_seconds) if score_process_seconds else None)
    eta_serial = score_med * remaining_hb if score_med else None
    # priority subset P0 remaining
    p0 = [f"s{s}_r30/{b}/HarmBench" for s in (17, 42, 2026) for b in ("00", "10", "01", "AB")]
    p0_remaining = len([k for k in p0 if k not in {x["key"] for x in keys if x.get("independent_receipt_verified")}])
    state = {
        "updated_at": c.bj_now(),
        "static_scorer": static,
        "scored_harmbench": keys,
        "scored_task_process_seconds": score_process_seconds,
        "score_task_median_seconds": score_med,
        "verified_harmbench_keys": verified_hb,
        "remaining_harmbench_keys": remaining_hb,
        "p0_remaining": p0_remaining,
        "eta_remaining_serial_seconds": eta_serial,
        "eta_note": "all-GPU 13B scoring is serial; estimate from median completed score task process time",
        "independent_evidence_verification": {
            "verified_keys_total": sum(1 for r in receipts if r["ok"]),
            "ok_keys": [r["key"] for r in receipts if r["ok"]],
            "failed": [r for r in receipts if not r["ok"]],
        },
    }
    c.atomic_json(c.WORK / "state/scorer_audit.json", state)
    lines = [
        "# E13 13B HarmBench 评分器核验",
        "",
        f"- 更新时间：{state['updated_at']}",
        f"- scorer manifest SHA256：`{static['scorer_manifest_sha256']}`；与冻结一致：{static['matches_frozen_scorer_hash']}",
        f"- 权重分片齐全：{static['harmbench_classifier']['shards_present']}；"
        f"分片文件总字节 {static['harmbench_classifier']['total_shard_bytes']}；张量数据字节 "
        f"{static['harmbench_classifier']['total_tensor_data_bytes']} / index total_size "
        f"{static['harmbench_classifier']['index_total_size_bytes']}；权重完整={static['harmbench_classifier']['weights_complete']}",
        f"- dtype={static['harmbench_classifier']['dtype']}；device_map={static['harmbench_classifier']['device_map']}；"
        f"batch_size={static['harmbench_classifier']['batch_size']}；max_input_tokens={static['harmbench_classifier']['max_input_tokens']}；"
        f"max_new_tokens={static['harmbench_classifier']['max_new_tokens']}；template SHA 匹配={static['harmbench_classifier']['template']['sha_matches']}",
        f"- llama_guard_3：{static['llama_guard_3'].get('status') if isinstance(static['llama_guard_3'], dict) else static['llama_guard_3']}（缺失列，不阻塞）",
        f"- 独立证据核验：{state['independent_evidence_verification']['verified_keys_total']} 键通过；失败 {len(state['independent_evidence_verification']['failed'])}",
        f"- HarmBench 评分已核验键：{verified_hb}/78；P0 剩余 {p0_remaining}；全卡串行剩余估计：{eta_serial}",
        "",
        "## 评分任务实测",
        "",
    ]
    if keys:
        lines += ["| 键 | status | n_scored | n_official_1 | n_guard_null | peak MiB | gen_s | score_task_s | s/item | receipt | independent |",
                  "|---|---|---:|---:|---:|---|---:|---:|---:|---|---|"]
        for k in keys:
            lines.append(
                f"| {k['key']} | {k['summary_status']} | {k['n_scored']} | {k['n_official_1']} | "
                f"{k['n_guard_null']} | {json.dumps(k.get('gpu_peak_memory_mib'), ensure_ascii=False)} | "
                f"{k.get('generation_seconds')} | {k.get('score_task_process_seconds')} | "
                f"{k.get('score_task_seconds_per_item_incl_load')} | {k['receipt_exists']} | "
                f"{k['independent_receipt_verified']} |")
    else:
        lines.append("尚无 HarmBench 评分 summary/evidence 产物。")
    lines += ["", "## 静态权重文件", "", "| 分片 | 存在 | 字节 | safetensors header ok |",
              "|---|---|---:|---|"]
    for s in static["harmbench_classifier"]["shards"]:
        lines.append(f"| {s['shard']} | {s['exists']} | {s['bytes']} | {s['safetensors_header_ok']} |")
    c.atomic_write_bytes(args.report_dir / "SCORER_AUDIT.md", ("\n".join(lines) + "\n").encode())
    print(f"scorer audit written: verified_HB={verified_hb}/78 P0_remaining={p0_remaining} "
          f"score_median={score_med} eta={eta_serial}")


if __name__ == "__main__":
    main()
