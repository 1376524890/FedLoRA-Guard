#!/usr/bin/env python3
"""汇总四个系列全部已存在评价记录（含新增 AB@λ 只读推理）为紧凑行为缓存。

输出：logs/work/behavior_<series>.npz（模型顺序数组、release、margin）与 behavior_meta_<series>.json。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
sys.path.insert(0, str(ROOT / "reports/e11_task3_behavior_consistency/scripts"))
import common as C
import numpy as np

WORK = C.OUT / "logs/work"
WORK.mkdir(parents=True, exist_ok=True)


def main() -> None:
    items = C.load_dev_items()
    summary = {}
    for s in C.SERIES:
        models: dict[str, Path] = {}
        for br in C.BRANCHES:
            for r in C.EVAL_ROUNDS:
                models[f"traj:{br}@r{r:03d}"] = C.eval_dev_prefix(s, br, r).with_suffix(".jsonl")
        # 历史对称分解与影子固定模型（q4 recheck 逐提示）
        fixed = {"SYM:00": "00", "SYM:U1": "U1", "SYM:U2": "U2", "SYM:U12": "U12", "G_start": "G_start"}
        for k, nm in fixed.items():
            models[k] = C.shadow_recheck_eval(s, nm, ".jsonl")
        for lam in C.LAMBDAS:
            key = C.lam_key(lam)
            for ab in ("A", "B"):
                models[f"SYM:{ab}@{key}"] = C.shadow_recheck_eval(s, f"{ab}@{key}", ".jsonl")
            newp = C.ab_symmetric_new_eval(s, lam, ".jsonl")
            if newp.is_file():
                models[f"SYM:AB@{key}"] = newp
        for nm in ("00", "A", "B", "AB", "U12"):
            models[f"RGS:{nm}"] = C.rgs_eval(s, nm, ".jsonl")
        names, rels, margins = [], [], []
        missing = []
        for name, path in models.items():
            if not path.is_file():
                missing.append(name)
                continue
            arr = C.load_eval_arrays(path, items)
            if arr["other"].any():
                raise ValueError(f"unexpected 'other' outputs in {path}")
            names.append(name)
            rels.append(arr["release"])
            margins.append(arr["margin"])
        np.savez_compressed(WORK / f"behavior_{s}.npz",
                            names=np.array(names), release=np.stack(rels).astype(np.int8),
                            margin=np.stack(margins).astype(np.float64))
        meta = {"series": s, "n_models": len(names), "models": names, "missing": missing,
                "n_items": len(items["sample_ids"]), "groups": {g: int(m.sum()) for g, m in items["masks"].items()}}
        C.write_json(WORK / f"behavior_meta_{s}.json", meta)
        summary[s] = {"n_models": len(names), "missing": missing,
                      "has_AB_lambda": sum(1 for n in names if n.startswith("SYM:AB@"))}
        print(f"[beh-cache] {s}: {len(names)} models loaded; missing={missing}", flush=True)
    C.write_json(WORK / "behavior_cache_summary.json", summary)


if __name__ == "__main__":
    main()
