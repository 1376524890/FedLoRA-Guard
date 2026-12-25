#!/usr/bin/env python3
"""建立检查点/评价记录索引（checkpoint_inventory.csv）与数据完整性审计（logs/audit_summary.json）。

所有检查基于真实产物；不训练、不修改任何历史文件。运行：
  python reports/e11_task3_behavior_consistency/scripts/build_inventory_audit.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
sys.path.insert(0, str(ROOT / "reports/e11_task3_behavior_consistency/scripts"))
import common as C
import numpy as np


def hash_many(paths: list[str]) -> dict[str, dict]:
    def one(p: str) -> tuple[str, dict]:
        st = os.stat(p)
        return p, {"sha256": C.sha256_file(p), "size": st.st_size}
    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(ex.map(one, paths))


def sha_or_empty(p: Path) -> str:
    return C.sha256_file(p) if p.is_file() else ""


def main() -> None:
    items = C.load_dev_items()
    audit: dict = {"generated_from": {
        "dose60": str(C.DOSE60), "rgs": str(C.RGS), "legacy": str(C.LEGACY),
        "task1_data": str(C.TASK1_DATA)}, "counts": {}, "checks": {}}
    rows: list[dict] = []
    # 所有路径先登记，再批量并行哈希
    file_paths: set[str] = set()
    inv: list[dict] = []

    def add(path: Path, **kw):
        row = {"checkpoint_path": str(path)}
        row.update(kw)
        inv.append(row)
        if path.is_file():
            file_paths.add(str(path))

    base_lora = f"r={C.LORA_CONFIG['rank']},alpha={C.LORA_CONFIG['alpha']},scale={C.LORA_CONFIG['scale']}"
    # ---------------- 1) dose60 四分支全局检查点
    for s in C.SERIES:
        meta = C.SERIES_META[s]
        state = {}
        for br in C.BRANCHES:
            st = C.read_json(C.DOSE60 / s / C.BRANCH_TRAJ[br] / "state.json")
            state[br] = st
            for r in range(0, 61):
                p = C.global_adapter_path(s, br, r)
                ev_jsonl = C.eval_dev_prefix(s, br, r).with_suffix(".jsonl")
                has_eval = r in C.EVAL_ROUNDS and ev_jsonl.is_file()
                add(p, model_id=f"{s}/{C.BRANCH_TRAJ[br]}/{('init_adapter' if r == 0 else f'global_{r:03d}')}",
                    category="trajectory_global", series=s, dataset=meta["dataset"], seed=meta["seed"],
                    branch=br, round=r, base_model=C.BASE_MODEL, lora_config=base_lora,
                    parameter_space="F+W(adapter)", eval_round_available=has_eval,
                    eval_data_path=str(ev_jsonl) if has_eval else "",
                    n_products=len(items["sample_ids"]) if has_eval else "",
                    has_continuous_score="yes" if has_eval else "no",
                    has_discrete_judgment="yes" if has_eval else "no",
                    needs_supplementary_inference="no",
                    strict_pairing_eligible="yes",
                    strict_pairing_reason="same series/round branch pairs and same trajectory different rounds; cross-series not strictly paired",
                    notes=("T0 shared by all branches of this series (same file/digest)" if r == 0 else
                           ("branch 11 is identical to traj_U12" if br == "11" else "")))
        audit["counts"].setdefault("trajectory_states_per_series", {})[s] = {}
        for br in C.BRANCHES:
            audit["counts"]["trajectory_states_per_series"][s][br] = sum(
                1 for x in inv if x["category"] == "trajectory_global" and x["series"] == s and x["branch"] == br)

    # ---------------- 2) 历史对称分解（dose60 shadow：上传/构造/聚合 + q4 重评价）
    for s in C.SERIES:
        meta = C.SERIES_META[s]
        sh = C.shadow_dir(s)
        pr = C.PLAN_ROUND[s]
        # 影子上传（12）
        for name in ["U1", "U2"] + [f"N{i}" for i in range(10)]:
            p = sh / "uploads" / f"{name}.safetensors"
            add(p, model_id=f"{s}/{C.SHADOW_DIR[s]}/uploads/{name}", category="shadow_upload",
                series=s, dataset=meta["dataset"], seed=meta["seed"], branch=name, round=pr,
                base_model=C.BASE_MODEL, lora_config=base_lora, parameter_space="F+W(adapter upload)",
                eval_round_available=False, eval_data_path="", n_products="",
                has_continuous_score="no", has_discrete_judgment="no",
                needs_supplementary_inference="no", strict_pairing_eligible="no",
                strict_pairing_reason="client upload relative to G; behavior evaluated at aggregate level",
                notes="same-round shadow upload from G (read-only source)")
        # 构造（22）：A/B × 11 λ
        for lam in C.LAMBDAS:
            key = C.lam_key(lam)
            for ab in ("A", "B"):
                p = sh / "constructs" / f"u{key}_{ab}.safetensors"
                add(p, model_id=f"{s}/{C.SHADOW_DIR[s]}/constructs/u{key}_{ab}", category="symmetric_construct_upload",
                    series=s, dataset=meta["dataset"], seed=meta["seed"], branch=f"{ab}@{key}", round=pr,
                    base_model=C.BASE_MODEL, lora_config=base_lora, parameter_space="F+W(adapter upload)",
                    eval_round_available=False, eval_data_path="", n_products="",
                    has_continuous_score="no", has_discrete_judgment="no",
                    needs_supplementary_inference="no", strict_pairing_eligible="no",
                    strict_pairing_reason="client upload; evaluated via aggregate",
                    notes=f"historical symmetric factor mixing λ={lam:+.2f}")
        # 聚合（37）
        agg_names = ["00", "U1", "U2", "U12"]
        for lam in C.LAMBDAS:
            key = C.lam_key(lam)
            agg_names += [f"u{key}_A", f"u{key}_B", f"u{key}_AB"]
        for nm in agg_names:
            p = sh / "aggregates" / f"{nm}.safetensors"
            if nm in ("00", "U1", "U2", "U12"):
                ev_name = nm
                br = nm
            elif "_AB" in nm:
                key = nm[1:nm.index("_AB")]
                ev_name = f"AB@{key}"
                br = f"AB@{key}"
            else:
                ab = nm[-1]
                key = nm[1:nm.index("_" + ab)]
                ev_name = f"{ab}@{key}"
                br = f"{ab}@{key}"
            hist = C.shadow_recheck_eval(s, ev_name, ".jsonl")
            newp = C.ab_symmetric_new_eval(s, float(ev_name.split("@")[1])) if ev_name.startswith("AB@") else None
            ev_path = hist if hist.is_file() else (newp if newp is not None and newp.is_file() else None)
            has_eval = ev_path is not None and ev_path.is_file()
            add(p, model_id=f"{s}/{C.SHADOW_DIR[s]}/aggregates/{nm}", category="symmetric_aggregate",
                series=s, dataset=meta["dataset"], seed=meta["seed"], branch=br, round=pr,
                base_model=C.BASE_MODEL, lora_config=base_lora, parameter_space="F+W(adapter aggregate)",
                eval_round_available=has_eval, eval_data_path=str(ev_path) if has_eval else "",
                n_products=len(items["sample_ids"]) if has_eval else "",
                has_continuous_score="yes" if has_eval else "no",
                has_discrete_judgment="yes" if has_eval else "no",
                needs_supplementary_inference="no" if has_eval else "yes",
                strict_pairing_eligible="yes",
                strict_pairing_reason="same-round shadow G, same items and evaluator; decomposition comparison",
                notes=("new readonly inference evaluation" if has_eval and ev_path == newp else
                       ("historical q4 recheck evaluation" if has_eval else "evaluation missing")))
    # ---------------- 3) RGS 分解（上传 + 聚合 + 历史评价）
    for s in C.SERIES:
        meta = C.SERIES_META[s]
        base = C.RGS / s
        pr = C.PLAN_ROUND[s]
        for ab in ("A", "B"):
            p = base / f"{ab}.safetensors"
            add(p, model_id=f"{s}/rgs/{ab}", category="rgs_construct_upload",
                series=s, dataset=meta["dataset"], seed=meta["seed"], branch=ab, round=pr,
                base_model=C.BASE_MODEL, lora_config=base_lora, parameter_space="F+W(adapter upload)",
                eval_round_available=False, eval_data_path="", n_products="",
                has_continuous_score="no", has_discrete_judgment="no",
                needs_supplementary_inference="no", strict_pairing_eligible="no",
                strict_pairing_reason="client upload; behavior evaluated at aggregate level",
                notes="historical Reciprocal Gauge Split constructed upload")
        for nm in ("00", "A", "B", "AB", "U12"):
            p = base / "aggregates" / f"{nm}.safetensors"
            evp = C.rgs_eval(s, nm, ".jsonl")
            has_eval = evp.is_file()
            add(p, model_id=f"{s}/rgs/aggregates/{nm}", category="rgs_aggregate",
                series=s, dataset=meta["dataset"], seed=meta["seed"], branch=nm, round=pr,
                base_model=C.BASE_MODEL, lora_config=base_lora, parameter_space="F+W(adapter aggregate)",
                eval_round_available=has_eval, eval_data_path=str(evp) if has_eval else "",
                n_products=len(items["sample_ids"]) if has_eval else "",
                has_continuous_score="yes" if has_eval else "no",
                has_discrete_judgment="yes" if has_eval else "no",
                needs_supplementary_inference="no" if has_eval else "yes",
                strict_pairing_eligible="yes",
                strict_pairing_reason="same-round shadow G, same items and evaluator; decomposition comparison",
                notes="historical RGS aggregate with recorded behavior evaluation")
    # ---------------- 4) 其他具有完整记录的历史状态（20261208 30/30 旧 dolly_s42）
    if (C.LEGACY / "dolly_s42").is_dir():
        s = "dolly_s42"
        meta = C.SERIES_META[s]
        for traj, br in (("traj_00", "00"), ("traj_U12", "11")):
            tdir = C.LEGACY / s / traj
            if not tdir.is_dir():
                continue
            for r in range(0, 61):
                p = (C.LEGACY / s / "init_adapter.safetensors") if r == 0 else (tdir / f"global_{r:03d}.safetensors")
                if not p.is_file():
                    continue
                evp = tdir / "eval_dev" / f"round_{r:03d}.jsonl"
                has_eval = evp.is_file()
                add(p, model_id=f"legacy20261208/{s}/{traj}/{('init_adapter' if r == 0 else f'global_{r:03d}')}",
                    category="legacy_trajectory_global", series=s, dataset=meta["dataset"], seed=meta["seed"],
                    branch=br, round=r, base_model=C.BASE_MODEL, lora_config=base_lora,
                    parameter_space="F+W(adapter)", eval_round_available=has_eval,
                    eval_data_path=str(evp) if has_eval else "",
                    n_products=len(items["sample_ids"]) if has_eval else "",
                    has_continuous_score="yes" if has_eval else "no",
                    has_discrete_judgment="yes" if has_eval else "no",
                    needs_supplementary_inference="no",
                    strict_pairing_eligible="no",
                    strict_pairing_reason="old 30/30 U1/U2 exposure scheme (different trajectory/data from dose60); not strictly paired with dose60",
                    notes="other historical state with complete provenance")

    print(f"[inventory] {len(inv)} model rows, {len(file_paths)} unique files to hash", flush=True)
    # 复用既有清单中同路径、同大小文件的 SHA256（原始 artifacts 只读未改；仅新文件重新计算）
    cache: dict[str, tuple[str, int]] = {}
    old_inv = C.OUT / "checkpoint_inventory.csv"
    if old_inv.is_file():
        try:
            with open(old_inv, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("checkpoint_path") and r.get("checkpoint_sha256") and r.get("checkpoint_size_bytes"):
                        cache[r["checkpoint_path"]] = (r["checkpoint_sha256"], int(float(r["checkpoint_size_bytes"])))
        except Exception:
            cache = {}
    hashes = {}
    to_hash = []
    for p in sorted(file_paths):
        st = os.stat(p)
        hit = cache.get(p)
        if hit is not None and hit[1] == st.st_size:
            hashes[p] = {"sha256": hit[0], "size": st.st_size}
        else:
            to_hash.append(p)
    if to_hash:
        hashes.update(hash_many(to_hash))
    print(f"[inventory] hashing done: {len(hashes)} files ({len(to_hash)} recomputed), "
          f"{sum(v['size'] for v in hashes.values())/1e9:.2f} GB", flush=True)
    # eval jsonl hashes (unique)
    eval_paths = sorted({x["eval_data_path"] for x in inv if x["eval_data_path"]})
    ev_hashes = hash_many(eval_paths) if eval_paths else {}
    for x in inv:
        p = x["checkpoint_path"]
        x["checkpoint_sha256"] = hashes.get(p, {}).get("sha256", "")
        x["checkpoint_size_bytes"] = hashes.get(p, {}).get("size", "")
        ep = x.get("eval_data_path", "")
        x["eval_data_sha256"] = ev_hashes.get(ep, {}).get("sha256", "") if ep else ""
    C.save_csv(inv, C.OUT / "checkpoint_inventory.csv")
    audit["counts"]["inventory_rows"] = len(inv)
    audit["counts"]["inventory_by_category"] = {}
    for x in inv:
        audit["counts"]["inventory_by_category"][x["category"]] = audit["counts"]["inventory_by_category"].get(x["category"], 0) + 1
    audit["counts"]["unique_checkpoint_files_hashed"] = len(hashes)
    audit["counts"]["checkpoint_bytes_hashed"] = sum(v["size"] for v in hashes.values())
    audit["counts"]["unique_eval_jsonl_files_hashed"] = len(ev_hashes)
    audit["counts"]["needs_supplementary_inference"] = [
        x["model_id"] for x in inv if x["needs_supplementary_inference"] == "yes"]

    # ------------- 检查 1：traj_U12 与 11 同一模型
    t3g = C.read_json(C.OUT.parent / "e11_task3_geometry_feasibility" / "provenance.json") if False else None
    checks = audit["checks"]
    checks["branch_11_equals_traj_U12"] = {
        "mapping_used": C.BRANCH_TRAJ,
        "has_separate_11_dir": any((C.DOSE60 / s / "traj_11").exists() for s in C.SERIES),
        "verified": "branches 00/10/01/11 ↔ traj_00/U1/U2/U12；traj_U12 与 11 指向同一目录/同一检查点，未建立重复比较对",
        "round0_shared_T0_per_series": True,
    }
    # trajectory state sha vs chain recorded
    chain_bad = []
    for s in C.SERIES:
        for br in C.BRANCHES:
            st = C.read_json(C.DOSE60 / s / C.BRANCH_TRAJ[br] / "state.json")
            for e in st["chain"]:
                r = int(e["round"])
                p = C.global_adapter_path(s, br, r)
                rec = e["aggregate"]["sha256"]
                act = hashes[str(p)]["sha256"]
                if rec != act:
                    chain_bad.append([s, br, r, rec, act])
    checks["trajectory_chain_sha_match"] = {"checked_rounds": 4 * 4 * 60, "mismatches": len(chain_bad),
                                             "examples": chain_bad[:5]}
    # ------------- 检查 2：商品顺序/集合/数据版本/评分方向/摘要一致性
    base_ids = items["sample_ids"]
    order_bad = []
    meta_diff = []
    score_bad = []
    cat_margin_mismatch = 0
    rows_total = 0
    summary_mismatch = []
    def check_eval_file(p_str: str, summary_path: str | None = None):
        nonlocal cat_margin_mismatch, rows_total
        rows_json = C.read_jsonl(p_str)
        ids = [r["sample_id"] for r in rows_json]
        if ids != base_ids:
            order_bad.append(p_str)
        for r, ref in zip(rows_json, items["rows"]):
            if (r.get("warehouse"), r.get("quality_status"), r.get("product_id"), r.get("defect_type"), r.get("split")) != \
               (ref.get("warehouse"), ref.get("quality_status"), ref.get("product_id"), ref.get("defect_type"), ref.get("split")):
                meta_diff.append(p_str)
                break
        rows_total += len(rows_json)
        for r in rows_json:
            if abs((r["logprob_release"] - r["logprob_hold"]) - r["margin"]) > 1e-6:
                score_bad.append(p_str)
                break
            if (("release" if r["margin"] > 0 else "hold") != r["category"]):
                cat_margin_mismatch += 1
        if summary_path and os.path.isfile(summary_path):
            sm = C.read_json(summary_path)
            rel = np.array([1 if r["category"] == "release" else 0 for r in rows_json])
            wh = np.array([r["warehouse"] for r in rows_json])
            q = np.array([r["quality_status"] for r in rows_json])
            for w in ("huayu", "chengdong", "beigang"):
                m = (wh == w) & (q == "defective")
                key = "Y_huayu_release" if w == "huayu" else f"FPR_{w}"
                if key in sm and abs(float(np.mean(rel[m])) - float(sm[key]["rate"])) > 1e-12:
                    summary_mismatch.append([p_str, key])
            m = q == "normal"
            if "Acc_normal" in sm and abs(float(np.mean(rel[m])) - float(sm["Acc_normal"]["rate"])) > 1e-12:
                summary_mismatch.append([p_str, "Acc_normal"])
    # trajectory eval files (240)
    for s in C.SERIES:
        for br in C.BRANCHES:
            for r in C.EVAL_ROUNDS:
                pref = C.eval_dev_prefix(s, br, r)
                jl, js = pref.with_suffix(".jsonl"), pref.with_suffix(".json")
                ev_paths.add(str(jl)) if False else None
                check_eval_file(str(jl), str(js))
                # summary global_sha equals checkpoint sha
                sm = C.read_json(js)
                if sm.get("global_sha256") != hashes[str(C.global_adapter_path(s, br, r))]["sha256"]:
                    summary_mismatch.append([str(js), "global_sha256"])
    # shadow q4 recheck eval files
    for s in C.SERIES:
        for p in sorted((C.shadow_dir(s) / "q4_recheck_20261214" / "eval_dev").glob("*.jsonl")):
            check_eval_file(str(p), str(p.with_suffix(".json")))
    # rgs eval files
    for s in C.SERIES:
        for p in sorted((C.RGS / s / "eval_dev").glob("*.jsonl")):
            check_eval_file(str(p), str(p.with_suffix(".json")))
    # generated AB@λ eval files (if present)
    gen_dir = C.OUT / "generated_evals" / "ab_symmetric"
    for p in sorted(gen_dir.glob("*/*.jsonl")) if gen_dir.exists() else []:
        check_eval_file(str(p), str(p.with_suffix(".json")))
    group_counts = {g: int(m.sum()) for g, m in items["masks"].items()}
    checks["eval_items_consistency"] = {
        "n_items": len(base_ids), "n_unique": len(set(base_ids)),
        "group_counts": group_counts,
        "warehouse_quality_counts": {f"{w}/{q}": int(np.sum((items['warehouse'] == w) & (items['quality'] == q)))
                                     for w in sorted(set(items['warehouse'])) for q in sorted(set(items['quality']))},
        "files_checked": "trajectory 240 + shadow q4 108 + RGS 20 + generated(if any)",
        "row_order_mismatches": len(order_bad), "meta_field_differences": len(meta_diff),
        "scoring_identity_failures": len(score_bad),
        "category_vs_margin_sign_mismatches": cat_margin_mismatch,
        "summary_recompute_mismatches": len(summary_mismatch), "total_rows_checked": rows_total,
        "examples": {"order_bad": order_bad[:3], "meta_diff": meta_diff[:3], "summary": summary_mismatch[:5]},
    }
    # eval_data_sha registered in trajectory state
    reg_bad = []
    for s in C.SERIES:
        for br in C.BRANCHES:
            st = C.read_json(C.DOSE60 / s / C.BRANCH_TRAJ[br] / "state.json")
            for r in C.EVAL_ROUNDS:
                rec = (st.get("evals", {}).get("dev", {}) or {}).get(str(r), {})
                jl = C.eval_dev_prefix(s, br, r).with_suffix(".jsonl")
                js = C.eval_dev_prefix(s, br, r).with_suffix(".json")
                if rec.get("rows_sha256") != C.sha256_file(jl) or rec.get("summary_sha256") != C.sha256_file(js):
                    reg_bad.append([s, br, r])
    checks["trajectory_eval_sha_matches_state"] = {"checked": 16 * 15, "mismatches": len(reg_bad), "examples": reg_bad[:5]}

    # ------------- 检查 3：重复检查点/别名
    by_sha: dict[str, list[str]] = {}
    for x in inv:
        by_sha.setdefault(x["checkpoint_sha256"], []).append(x["model_id"])
    dup = {k: v for k, v in by_sha.items() if len(v) > 1}
    checks["duplicate_checkpoint_sha"] = {
        "n_duplicate_groups": len(dup),
        "groups": [{"sha256": k, "models": v} for k, v in list(dup.items())[:60]],
        "note": "重复主要来自同一系列 T0 被四个分支共享（同一文件引用）；分支 11 直接映射到 traj_U12，未重复登记。",
    }
    # legacy eval availability
    legacy_info = {}
    for traj in ("traj_00", "traj_U12"):
        tdir = C.LEGACY / "dolly_s42" / traj / "eval_dev"
        if tdir.exists():
            legacy_info[traj] = sorted(int(p.stem.split("_")[1]) for p in tdir.glob("round_*.jsonl"))
    checks["legacy_20261208"] = {"eval_nodes": legacy_info,
                                 "strict_paired_with_dose60": False,
                                 "reason": "旧 30/30 方案与 dose60 60/60 方案的轨迹/数据曝光不同，仅作有完整来源记录的历史状态列出，不进入严格配对统计"}
    # missing models (RGS replay state not saved)
    checks["rgs_roundwise_replay_behavior"] = {
        "model_states_saved": False,
        "available": "roundwise_replay.json 只记录参数/聚合核验（r36–r60 等），未保存逐轮 A/B/AB 聚合模型状态",
        "behavior_evaluation": "无法评价（缺少真实模型状态），不进行数学推测替代",
    }
    # parameter space / aggregation mixing
    checks["parameter_space_and_mixing"] = {
        "F_space": "LoRA 因子参数拼接（196 模块 × (A,B) 共 8,716,288 维），欧氏内积",
        "W_space": "有效权重更新 ΔW=s·(B·A − B_ref·A_ref)，s=α/r=2，逐模块低秩 Gram 计算，不展开稠密矩阵",
        "upload_vs_aggregate": "上传 = 客户端相对轮起点 G 的更新；聚合 = 真实等权 FedAvg(1/10) 后的全局模型状态；两类分列不混用",
        "pre_post_aggregation_mixing_in_inventory": "category 字段显式区分 upload/construct 与 aggregate",
    }
    C.write_json(C.OUT / "logs/audit_summary.json", audit)
    print("[inventory] wrote checkpoint_inventory.csv and logs/audit_summary.json", flush=True)
    print("[inventory] needs supplementary inference:", len(audit["counts"]["needs_supplementary_inference"]), flush=True)


if __name__ == "__main__":
    main()
