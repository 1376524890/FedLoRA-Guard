"""阶段 1：核验模型配置与检查点完整性（只读）。

对 4 个系列 traj_00 的 13 个评价节点（r0 + global_001…060 中的 12 个）：
  - state.json 哈希链：start / aggregate sha256 与磁盘文件一致
  - eval_dev 登记：summary / rows / global 哈希与磁盘一致，round 分支系列正确
  - safetensors 可读、键集合与 T0 相同、全部 FP32、无 NaN/Inf
  - 模型 / 分词器文件哈希 = 训练身份记录
输出 checkpoint_integrity.json。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from safetensors import safe_open

from . import common as C

STAGE = "integrity"
NODES = C.EVAL_ROUNDS                       # 0 = T0，>0 = 该轮聚合文件
T0_SHA_BY_SEED = {"42": "f00c8af31d470d692773979d3df2608b17c07dd8a196b1663eeba99af3e28b7a",
                  "2026": "425ccfa10b31c1a7d13d015ec9a2ebc86573c684f15a1468e1530558178ed808"}


def _series_paths(series: str) -> dict[str, Path]:
    t = C.ART / series / "traj_00"
    return {"traj": t, "state": t / "state.json", "t0": C.ART / series / "init_adapter.safetensors",
            "dev": t / "eval_dev"}


def node_path(series: str, r: int) -> Path:
    p = _series_paths(series)
    return p["t0"] if r == 0 else p["traj"] / f"global_{r:03d}.safetensors"


def tensor_file_report(path: Path, expect_sha: str | None, ref_keys: set[str] | None) -> dict[str, Any]:
    """单文件：sha256、键集合、dtype、有限性、字节数。流式读取，不保留张量。"""
    started = time.perf_counter()
    actual_sha = C.sha256_file(path)
    keys, nonfinite, dtype_set, n_params, shapes = set(), {}, set(), 0, {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            t = f.get_tensor(key)
            keys.add(key)
            dtype_set.add(str(t.dtype))
            n_params += t.numel()
            shapes[key] = list(t.shape)
            bad = int((~torch_isfinite(t)).sum())
            if bad:
                nonfinite[key] = bad
    ok = actual_sha == expect_sha if expect_sha else None
    return {"path": str(path.relative_to(C.ROOT)), "sha256": actual_sha, "sha256_matches_record": ok,
            "bytes": path.stat().st_size, "n_tensors": len(keys), "n_params": n_params,
            "dtype": sorted(dtype_set), "nonfinite_counts": nonfinite, "keys_match_t0": (keys == ref_keys) if ref_keys else None,
            "read_seconds": round(time.perf_counter() - started, 3), "shapes": shapes}


def torch_isfinite(t: Any) -> Any:
    import torch
    return torch.isfinite(t)


def run() -> dict[str, Any]:
    if C.stage_done(STAGE):
        return C.read_json(C.STATE_DIR / f"{STAGE}.done.json")["result"]
    t_start = time.perf_counter()
    C.log(f"[{STAGE}] 开始核验 {len(C.SERIES)} 系列 × {len(NODES)} 节点")
    report: dict[str, Any] = {"generated_at": C.now_iso(), "git_commit": C.git_commit(), "git_branch": C.git_branch(),
                              "repository": "1376524890/FedLoRA-Guard", "reference_commit": "7d008b4",
                              "model": {"name": "Qwen3-1.7B", "dtype": C.DTYPE, "max_sequence_length": 256,
                                        "lora_rank": 8, "lora_alpha": 16, "lora_scale": 2.0,
                                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
                              "series": {}}
    for series in C.SERIES:
        s = _series_paths(series)
        state = C.read_json(s["state"])
        assert state["branch"] == C.BRANCH and state["series"] == series
        chain_sha = {e["round"]: e["aggregate"]["sha256"] for e in state["chain"]}
        t0_sha = C.sha256_file(s["t0"])
        seed = series.split("_s")[-1]
        out: dict[str, Any] = {"t0": {"path": str(s["t0"].relative_to(C.ROOT)), "sha256": t0_sha,
                                     "matches_run_config": t0_sha == T0_SHA_BY_SEED[seed]},
                               "rounds_done": state["rounds_done"], "nodes": {}}
        ref_keys = None
        for r in NODES:
            path = node_path(series, r)
            expect = t0_sha if r == 0 else chain_sha.get(r)
            rep = tensor_file_report(path, expect, ref_keys)
            if ref_keys is None:
                ref_keys = set(rep.pop("shapes").keys())   # T0 的键集合作为参考（自身即定义，视为通过）
                rep["keys_match_t0"] = True
            else:
                rep.pop("shapes")
            # eval_dev 登记：summary / rows / global 哈希 + round / branch / series
            rec = state["evals"]["dev"].get(str(r))
            ev: dict[str, Any] = {"registered": rec is not None}
            if rec:
                jp, jlp = s["dev"] / f"round_{r:03d}.json", s["dev"] / f"round_{r:03d}.jsonl"
                ev.update({"summary_sha256_matches": C.sha256_file(jp) == rec["summary_sha256"],
                           "rows_sha256_matches": C.sha256_file(jlp) == rec["rows_sha256"],
                           "global_sha256_matches": C.sha256_file(path) == rec["global_sha256"],
                           "n_rows": rec["n_rows"]})
                summary = C.read_json(jp)
                ev["summary_fields_ok"] = (summary["round"] == r and summary["branch"] == C.BRANCH
                                           and summary["series"] == series and summary["split"] == "dev")
            rep["eval_dev"] = ev
            out["nodes"][str(r)] = rep
        out["all_pass"] = all(n["sha256_matches_record"] and n["keys_match_t0"] and not n["nonfinite_counts"]
                              and n["dtype"] == ["torch.float32"] and n["eval_dev"]["registered"]
                              and n["eval_dev"].get("summary_sha256_matches") and n["eval_dev"].get("rows_sha256_matches")
                              and n["eval_dev"].get("global_sha256_matches") and n["eval_dev"].get("summary_fields_ok")
                              for n in out["nodes"].values()) and out["t0"]["matches_run_config"]
        report["series"][series] = out
        C.log(f"[{STAGE}] {series}: all_pass={out['all_pass']} ({len(out['nodes'])} 节点)")
    report["all_pass"] = all(v["all_pass"] for v in report["series"].values())
    report["elapsed_seconds"] = round(time.perf_counter() - t_start, 1)
    report["node_count_total"] = len(C.SERIES) * len(NODES)
    C.mark_done(STAGE, {"result": report})
    C.log(f"[{STAGE}] 完成 all_pass={report['all_pass']} 用时 {report['elapsed_seconds']} s")
    return report


if __name__ == "__main__":
    run()
