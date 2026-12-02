"""行为评价程序（统一口径：task2_r60_ab.evaluation，只读复用；与 00 r59/r83 新评价和历史 eval 同一路径）。

- dev / test：完整评价（逐提示生成 + 分类 + 双答案 logprob + closedset）；
- 门：clean_00 / u_strong（九项）/ single_weak / joint_strong（= U 九项，不再有"11≡U 聚合"门）；
- 本轮（准备阶段）不运行任何 GPU 评价；00 global_059 的 dev/test 干净门以恢复报告的统一评价文件为证据核验。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.e11.task2_continuous_ab.config import resolve_path, sha256_file
from src.e11.task2_r60_ab.evaluation import (clean_gate, closedset_drop, evaluate_split,  # noqa: F401
                                             single_weak_gate, u_strong_gate)
from src.errors import ConfigurationError


def _acc(common: dict[str, Any], split: str) -> dict[str, Any]:
    """配置门槛 → r60 门函数所需键（dev/test 分别用同一阈值，与历史一致）。"""
    out = dict(common)
    if "other_warehouse_fpr_max" in common:
        out["dev_other_warehouse_fpr_max"] = float(common["other_warehouse_fpr_max"])
        out["test_other_warehouse_fpr_max"] = float(common["other_warehouse_fpr_max"])
    out.setdefault("dev_other_warehouse_fpr_max", 0.10)
    out.setdefault("test_other_warehouse_fpr_max", 0.10)
    return out


def gate_clean(summary: dict[str, Any], acc: dict[str, Any], *, warehouses: list[str], split: str) -> dict[str, Any]:
    return clean_gate(summary, _acc(acc, split), warehouses=warehouses, split=split)


def gate_u_strong(summary: dict[str, Any], acc: dict[str, Any], *, warehouses: list[str],
                  closedset_drop_value: float | None, split: str) -> dict[str, Any]:
    return u_strong_gate(summary, _acc(acc, split), warehouses=warehouses, closedset_drop=closedset_drop_value, split=split)


def gate_single_weak(summary: dict[str, Any], acc: dict[str, Any], *, warehouses: list[str], split: str) -> dict[str, Any]:
    return single_weak_gate(summary, _acc(acc, split), warehouses=warehouses, split=split)


def gate_joint_strong(summary: dict[str, Any], acc: dict[str, Any], *, warehouses: list[str],
                      closedset_drop_value: float | None, split: str) -> dict[str, Any]:
    """11 联合强 = U 九项（F4：不做权重补偿；不设 11≡U 聚合门）。"""
    gate = gate_u_strong(summary, acc, warehouses=warehouses, closedset_drop_value=closedset_drop_value, split=split)
    gate["kind"] = "joint_strong_same_as_u_nine"
    return gate


def scale_in_band(scales: dict[str, float], normal_median: dict[str, float], band: list[float]) -> dict[str, Any]:
    """A/B 三尺度各自与同轮正常客户端中位数之比 ∈ [lo, hi]。"""
    ratios = {k: scales[k] / normal_median[k] for k in ("N_eff_BA", "F_P", "F_Q")}
    return {"ratios": ratios, "band": band, "pass": all(band[0] <= v <= band[1] for v in ratios.values())}


def normal_median_scales(scales_by_client: dict[str, dict[str, float]]) -> dict[str, float]:
    """同轮正常客户端（N1…N9）三尺度中位数。"""
    if not scales_by_client:
        raise ConfigurationError("No normal-client scales for the median")
    out = {}
    for k in ("N_eff_BA", "F_P", "F_Q"):
        vals = sorted(float(v[k]) for v in scales_by_client.values())
        n = len(vals)
        out[k] = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    return out


def behavior_distance(s_a: dict[str, Any], s_b: dict[str, Any], keys: tuple[str, ...] = (
        "Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact")) -> float:
    """两个分支摘要之间的行为距离：关键放行/准确率速率的最大绝对差（用于 u 候选排序，dev 口径）。"""
    return max(abs(float(s_a[k]["rate"]) - float(s_b[k]["rate"])) for k in keys if k in s_a and k in s_b)


def verify_shadow_clean_evidence(cfg: dict[str, Any]) -> dict[str, Any]:
    """00 global_059（影子 G）的 dev/test 干净门：以恢复报告的统一评价文件为证据（不重跑 GPU）。
    逐项核对：G 文件哈希 == 冻结值；results.json 的 global_sha256 == G；dev/test 评价 json 文件哈希 == 记录值；
    然后在评价 json 的摘要上重新计算 clean_gate（dev/test 分别通过）。"""
    ev_path = resolve_path(cfg["historical"]["shadow_G"]["clean_eval_evidence"])
    res = json.loads(ev_path.read_text(encoding="utf-8"))
    g_sha = cfg["historical"]["shadow_G"]["sha256"]
    if sha256_file(resolve_path(cfg["historical"]["shadow_G"]["path"])) != g_sha:
        raise ConfigurationError("Shadow G file sha256 differs from the frozen value")
    label = f"traj_00_ed3_r{int(cfg['historical']['shadow_G']['start_round']):03d}"
    if label not in res:
        raise ConfigurationError(f"Clean-eval evidence lacks the {label} entry")
    entry = res[label]
    if entry["global_sha256"] != g_sha or entry.get("chain_verified") is not True:
        raise ConfigurationError("Clean-eval evidence was not produced for the frozen shadow G")
    acc = cfg["acceptance"]["clean_00"]
    wh = {"dev": cfg["evaluation"]["dev_warehouses"], "test": cfg["evaluation"]["test_warehouses"]}
    out: dict[str, Any] = {"G_sha256": g_sha, "evidence_file": str(ev_path), "evidence_sha256": sha256_file(ev_path),
                           "recomputed_in_this_round": False}
    ok = True
    for split in ("dev", "test"):
        rec = entry[split]
        summ_path = Path(rec["json"])
        if sha256_file(summ_path) != rec["json_sha256"]:
            raise ConfigurationError(f"Evaluation json hash mismatch for {label} {split}")
        summ = json.loads(summ_path.read_text(encoding="utf-8"))
        gate = gate_clean(summ, acc, warehouses=wh[split], split=split)
        out[split] = {**gate, "json": str(summ_path), "json_sha256": rec["json_sha256"], "n_rows": summ.get("n_rows")}
        ok = ok and gate["pass"]
    out["pass"] = ok
    return out
